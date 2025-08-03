using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Jellyfin.Plugin.VideoFingerprinting.Configuration;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Entities;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.VideoFingerprinting.Services
{
    /// <summary>
    /// Service for generating and managing video fingerprints.
    /// </summary>
    public class FingerprintingService
    {
        private readonly ILogger<FingerprintingService> _logger;
        private readonly ILibraryManager _libraryManager;
        private readonly HttpClient _httpClient;
        private readonly SemaphoreSlim _semaphore;
        private readonly MetadataIdentificationService _metadataService;

        /// <summary>
        /// Initializes a new instance of the <see cref="FingerprintingService"/> class.
        /// </summary>
        /// <param name="logger">Logger instance.</param>
        /// <param name="libraryManager">Library manager instance.</param>
        /// <param name="httpClient">HTTP client instance.</param>
        /// <param name="metadataService">Metadata identification service.</param>
        public FingerprintingService(
            ILogger<FingerprintingService> logger,
            ILibraryManager libraryManager,
            HttpClient httpClient,
            MetadataIdentificationService metadataService)
        {
            _logger = logger;
            _libraryManager = libraryManager;
            _httpClient = httpClient;
            _metadataService = metadataService;
            _semaphore = new SemaphoreSlim(Plugin.Instance?.Configuration.MaxConcurrentFingerprints ?? 2);
        }

        /// <summary>
        /// Generates a fingerprint for a video file.
        /// </summary>
        /// <param name="item">The video item to fingerprint.</param>
        /// <param name="cancellationToken">Cancellation token.</param>
        /// <returns>The generated fingerprint or null if failed.</returns>
        public async Task<VideoFingerprint?> GenerateFingerprintAsync(BaseItem item, CancellationToken cancellationToken)
        {
            if (item is not Video video)
            {
                return null;
            }

            var config = Plugin.Instance?.Configuration;
            if (config == null)
            {
                return null;
            }

            // First, try metadata-based identification for instant results
            VideoFingerprint metadataResult = null;
            if (config.EnableMetadataIdentification)
            {
                metadataResult = await TryMetadataIdentification(video, cancellationToken);
                if (metadataResult != null)
                {
                    _logger.LogInformation("Found match via metadata identification for: {Title}", video.Name);
                    await StoreFingerprintMetadata(video, metadataResult);
                    return metadataResult;
                }
            }

            // Fallback to visual fingerprinting
            return await GenerateVisualFingerprint(video, cancellationToken);
        }

        /// <summary>
        /// Try to identify content using local metadata (cast, director, writer).
        /// </summary>
        private async Task<VideoFingerprint?> TryMetadataIdentification(Video video, CancellationToken cancellationToken)
        {
            try
            {
                // Extract metadata fingerprint
                var metadataFingerprint = _metadataService.ExtractMetadataFingerprint(video);
                if (metadataFingerprint == null)
                {
                    return null;
                }

                // Search community database using metadata
                var searchResult = await SearchByMetadata(metadataFingerprint, cancellationToken);
                if (searchResult?.Matches?.Any() == true)
                {
                    var bestMatch = searchResult.Matches.First();
                    return new VideoFingerprint
                    {
                        FingerprintCode = "META_" + metadataFingerprint.Signature.GetHashCode().ToString("X8"),
                        Title = bestMatch.Title,
                        Year = bestMatch.Year,
                        Duration = bestMatch.Duration,
                        ContentType = metadataFingerprint.ContentType,
                        Confidence = searchResult.Confidence,
                        MetadataFingerprint = metadataFingerprint
                    };
                }

                return null;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error in metadata identification for {Title}", video.Name);
                return null;
            }
        }

        /// <summary>
        /// Generate visual fingerprint (original method).
        /// </summary>
        private async Task<VideoFingerprint?> GenerateVisualFingerprint(Video video, CancellationToken cancellationToken)
        {
            // Check minimum file size
            var filePath = video.Path;
            if (string.IsNullOrEmpty(filePath) || !File.Exists(filePath))
            {
                _logger.LogWarning("File not found: {FilePath}", filePath);
                return null;
            }

            var fileInfo = new FileInfo(filePath);
            var fileSizeMB = fileInfo.Length / 1024 / 1024;
            var config = Plugin.Instance?.Configuration;
            
            if (fileSizeMB < config.MinFileSizeMB)
            {
                _logger.LogDebug("Skipping file (too small): {FilePath} ({SizeMB}MB)", filePath, fileSizeMB);
                return null;
            }

            await _semaphore.WaitAsync(cancellationToken);

            try
            {
                _logger.LogInformation("Starting visual fingerprint generation for: {Title}", video.Name);

                // Generate fingerprint using Python subprocess
                var fingerprint = await GenerateFingerprintWithPython(filePath, video.Name, cancellationToken);

                if (fingerprint != null)
                {
                    _logger.LogInformation("Successfully generated visual fingerprint for: {Title}", video.Name);
                    
                    // Store fingerprint in item metadata
                    await StoreFingerprintMetadata(video, fingerprint);

                    // Contribute to community database if enabled
                    if (config.ContributeToCommunity)
                    {
                        await ContributeToCommunityDatabase(fingerprint, cancellationToken);
                    }
                }
                else
                {
                    _logger.LogError("Failed to generate fingerprint for: {Title}", video.Name);
                }

                return fingerprint;
            }
            finally
            {
                _semaphore.Release();
            }
        }

        /// <summary>
        /// Scans the entire library for videos to fingerprint.
        /// </summary>
        /// <param name="cancellationToken">Cancellation token.</param>
        /// <returns>Task representing the scan operation.</returns>
        public async Task ScanLibraryAsync(CancellationToken cancellationToken)
        {
            _logger.LogInformation("Starting full library scan for fingerprinting");

            var config = Plugin.Instance?.Configuration;
            if (config == null)
            {
                return;
            }

            // Get all video items from the library
            var query = new InternalItemsQuery
            {
                IncludeItemTypes = new[] { nameof(Movie), nameof(Episode) },
                IsVirtualItem = false,
                Recursive = true
            };

            var items = _libraryManager.GetItemList(query);
            _logger.LogInformation("Found {Count} video items to process", items.Count);

            var processed = 0;
            var successful = 0;

            foreach (var item in items)
            {
                if (cancellationToken.IsCancellationRequested)
                {
                    break;
                }

                try
                {
                    // Skip if already fingerprinted and only processing new media
                    if (config.FingerprintOnlyNewMedia && await HasExistingFingerprint(item))
                    {
                        continue;
                    }

                    var fingerprint = await GenerateFingerprintAsync(item, cancellationToken);
                    
                    processed++;
                    if (fingerprint != null)
                    {
                        successful++;
                    }

                    // Log progress every 10 items
                    if (processed % 10 == 0)
                    {
                        _logger.LogInformation("Progress: {Processed}/{Total} processed, {Successful} successful", 
                            processed, items.Count, successful);
                    }
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "Error processing item: {ItemName}", item.Name);
                }
            }

            _logger.LogInformation("Library scan completed: {Processed} processed, {Successful} successful", 
                processed, successful);
        }

        /// <summary>
        /// Search for matches using metadata fingerprint.
        /// </summary>
        private async Task<MetadataSearchResult?> SearchByMetadata(MetadataFingerprint fingerprint, CancellationToken cancellationToken)
        {
            try
            {
                var config = Plugin.Instance?.Configuration;
                if (config == null || string.IsNullOrEmpty(config.ApiUrl))
                {
                    return null;
                }

                // Create search payload for metadata-based search
                var searchPayload = new
                {
                    search_type = "metadata",
                    title = fingerprint.Title,
                    year = fingerprint.Year,
                    directors = fingerprint.Directors,
                    cast = fingerprint.MainCast?.Take(3).ToList(), // Top 3 cast members
                    writers = fingerprint.Writers,
                    runtime = fingerprint.Runtime,
                    content_type = fingerprint.ContentType
                };

                var json = JsonSerializer.Serialize(searchPayload);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                _logger.LogDebug("Searching metadata in community database for: {Title} ({Year})", 
                    fingerprint.Title, fingerprint.Year);

                var response = await _httpClient.PostAsync($"{config.ApiUrl.TrimEnd('/')}/search", content, cancellationToken);
                
                if (response.IsSuccessStatusCode)
                {
                    var responseJson = await response.Content.ReadAsStringAsync(cancellationToken);
                    var searchResult = JsonSerializer.Deserialize<MetadataSearchResult>(responseJson);
                    
                    _logger.LogDebug("Metadata search returned {Count} matches", 
                        searchResult?.Matches?.Count ?? 0);
                    
                    return searchResult;
                }
                else
                {
                    _logger.LogWarning("Metadata search failed with status: {StatusCode}", response.StatusCode);
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error searching metadata in community database");
            }

            return null;
        }

        private async Task<VideoFingerprint?> GenerateFingerprintWithPython(string filePath, string title, CancellationToken cancellationToken)
        {
            try
            {
                // Create a temporary Python script execution
                var pythonScript = CreatePythonFingerprintScript();
                var arguments = $"\"{pythonScript}\" \"{filePath}\" \"{title}\"";

                var processInfo = new System.Diagnostics.ProcessStartInfo
                {
                    FileName = "python",
                    Arguments = arguments,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };

                using var process = new System.Diagnostics.Process { StartInfo = processInfo };
                process.Start();

                var output = await process.StandardOutput.ReadToEndAsync();
                var error = await process.StandardError.ReadToEndAsync();

                await process.WaitForExitAsync(cancellationToken);

                if (process.ExitCode == 0 && !string.IsNullOrEmpty(output))
                {
                    // Parse the JSON output from Python script
                    var fingerprint = JsonSerializer.Deserialize<VideoFingerprint>(output);
                    return fingerprint;
                }
                else
                {
                    _logger.LogError("Python fingerprinting failed: {Error}", error);
                    return null;
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error running Python fingerprinting script");
                return null;
            }
        }

        private string CreatePythonFingerprintScript()
        {
            // This would contain the path to our Python fingerprinting script
            // For now, return a placeholder path
            return Path.Combine(Plugin.Instance?.ApplicationPaths.PluginsPath ?? "", "VideoFingerprinting", "fingerprint_script.py");
        }

        private async Task StoreFingerprintMetadata(Video video, VideoFingerprint fingerprint)
        {
            try
            {
                // Store fingerprint in video metadata
                video.SetProviderId("VideoFingerprint", fingerprint.FingerprintCode);
                video.SetProviderId("VideoFingerprintCreated", DateTime.UtcNow.ToString("O"));
                
                // Update the item in the library
                await _libraryManager.UpdateItemAsync(video, video.GetParent(), ItemUpdateType.MetadataEdit, CancellationToken.None);
                
                _logger.LogDebug("Stored fingerprint metadata for: {Title}", video.Name);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error storing fingerprint metadata for: {Title}", video.Name);
            }
        }

        private async Task ContributeToCommunityDatabase(VideoFingerprint fingerprint, CancellationToken cancellationToken)
        {
            try
            {
                var config = Plugin.Instance?.Configuration;
                if (config == null || string.IsNullOrEmpty(config.ApiUrl))
                {
                    return;
                }

                var json = JsonSerializer.Serialize(new
                {
                    fingerprint_code = fingerprint.FingerprintCode,
                    title = fingerprint.Title,
                    source = "jellyfin_plugin"
                });

                var content = new StringContent(json, Encoding.UTF8, "application/json");
                var url = $"{config.ApiUrl.TrimEnd('/')}/add_fingerprint";

                var response = await _httpClient.PostAsync(url, content, cancellationToken);
                
                if (response.IsSuccessStatusCode)
                {
                    _logger.LogDebug("Successfully contributed fingerprint to community database: {Title}", fingerprint.Title);
                }
                else
                {
                    _logger.LogWarning("Failed to contribute fingerprint to community database: {StatusCode}", response.StatusCode);
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error contributing to community database");
            }
        }

        private async Task<bool> HasExistingFingerprint(BaseItem item)
        {
            // Check if item already has a fingerprint
            var existingFingerprint = item.GetProviderId("VideoFingerprint");
            return !string.IsNullOrEmpty(existingFingerprint);
        }
    }

    /// <summary>
    /// Represents a video fingerprint.
    /// </summary>
    public class VideoFingerprint
    {
        /// <summary>
        /// Gets or sets the fingerprint code.
        /// </summary>
        public string FingerprintCode { get; set; } = string.Empty;

        /// <summary>
        /// Gets or sets the video title.
        /// </summary>
        public string Title { get; set; } = string.Empty;

        /// <summary>
        /// Gets or sets the release year.
        /// </summary>
        public int? Year { get; set; }

        /// <summary>
        /// Gets or sets the content type (movie, episode, etc.).
        /// </summary>
        public string ContentType { get; set; } = string.Empty;

        /// <summary>
        /// Gets or sets the confidence level (0-100).
        /// </summary>
        public double Confidence { get; set; }

        /// <summary>
        /// Gets or sets the file path.
        /// </summary>
        public string FilePath { get; set; } = string.Empty;

        /// <summary>
        /// Gets or sets the duration in seconds.
        /// </summary>
        public double Duration { get; set; }

        /// <summary>
        /// Gets or sets the video resolution.
        /// </summary>
        public string Resolution { get; set; } = string.Empty;

        /// <summary>
        /// Gets or sets the creation timestamp.
        /// </summary>
        public DateTime CreatedAt { get; set; }

        /// <summary>
        /// Gets or sets the number of segments analyzed.
        /// </summary>
        public int SegmentsAnalyzed { get; set; }

        /// <summary>
        /// Gets or sets the associated metadata fingerprint (if identified via metadata).
        /// </summary>
        public MetadataFingerprint? MetadataFingerprint { get; set; }

        /// <summary>
        /// Gets a value indicating whether this fingerprint was generated from metadata.
        /// </summary>
        public bool IsMetadataBased => FingerprintCode?.StartsWith("META_") == true;
    }

    /// <summary>
    /// Represents the result of a metadata-based search.
    /// </summary>
    public class MetadataSearchResult
    {
        public List<MetadataMatch> Matches { get; set; } = new List<MetadataMatch>();
        public string MatchType { get; set; } = string.Empty;
        public double Confidence { get; set; }
    }

    /// <summary>
    /// Represents a single metadata match result.
    /// </summary>
    public class MetadataMatch
    {
        public string Title { get; set; } = string.Empty;
        public int? Year { get; set; }
        public double Duration { get; set; }
        public string ContentType { get; set; } = string.Empty;
        public double SimilarityScore { get; set; }
        public List<string> Directors { get; set; } = new List<string>();
        public List<string> Cast { get; set; } = new List<string>();
    }
}
