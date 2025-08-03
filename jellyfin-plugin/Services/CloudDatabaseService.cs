using System;
using System.Collections.Generic;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.VideoFingerprinting.Services
{
    /// <summary>
    /// Service for interacting with the cloud-based video fingerprint database.
    /// Handles uploading verified fingerprints and checking for existing matches.
    /// </summary>
    public class CloudDatabaseService
    {
        private readonly ILogger<CloudDatabaseService> _logger;
        private readonly HttpClient _httpClient;
        private readonly string _cloudApiBaseUrl;
        private readonly string _apiKey;

        public CloudDatabaseService(ILogger<CloudDatabaseService> logger, HttpClient httpClient)
        {
            _logger = logger;
            _httpClient = httpClient;
            
            // TODO: Move to configuration
            _cloudApiBaseUrl = "https://your-cloud-api.com/api/v1"; 
            _apiKey = "your-api-key";
            
            _httpClient.DefaultRequestHeaders.Add("X-API-Key", _apiKey);
            _httpClient.DefaultRequestHeaders.Add("User-Agent", "Jellyfin-VideoFingerprinting/1.0");
        }

        /// <summary>
        /// Check if a fingerprint exists in the cloud database
        /// </summary>
        public async Task<CloudFingerprintMatch> CheckFingerprintInCloud(string fingerprint)
        {
            try
            {
                _logger.LogDebug("Checking fingerprint in cloud database: {Fingerprint}", fingerprint);

                var url = $"{_cloudApiBaseUrl}/fingerprints/search";
                var requestBody = new
                {
                    fingerprint = fingerprint,
                    similarity_threshold = 0.95 // Exact matches only
                };

                var json = JsonSerializer.Serialize(requestBody);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                var response = await _httpClient.PostAsync(url, content);

                if (response.IsSuccessStatusCode)
                {
                    var responseJson = await response.Content.ReadAsStringAsync();
                    var searchResult = JsonSerializer.Deserialize<CloudSearchResponse>(responseJson);

                    if (searchResult?.matches?.Any() == true)
                    {
                        var bestMatch = searchResult.matches.First();
                        
                        _logger.LogInformation("Found cloud match for fingerprint: {Title} ({Year}) - {Similarity:F1}% similarity",
                            bestMatch.title, bestMatch.year, bestMatch.similarity * 100);

                        return new CloudFingerprintMatch
                        {
                            Found = true,
                            Title = bestMatch.title,
                            Year = bestMatch.year,
                            TmdbId = bestMatch.tmdb_id,
                            Similarity = bestMatch.similarity,
                            IsVerified = bestMatch.is_verified,
                            UploadedBy = bestMatch.uploaded_by,
                            UploadDate = DateTime.Parse(bestMatch.upload_date)
                        };
                    }
                }
                else
                {
                    _logger.LogWarning("Cloud fingerprint search failed with status: {StatusCode}", response.StatusCode);
                }

                return new CloudFingerprintMatch { Found = false };
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error checking fingerprint in cloud database");
                return new CloudFingerprintMatch { Found = false };
            }
        }

        /// <summary>
        /// Upload a verified fingerprint to the cloud database
        /// </summary>
        public async Task<bool> UploadVerifiedFingerprint(VideoFingerprintRecord fingerprint)
        {
            try
            {
                _logger.LogDebug("Uploading verified fingerprint to cloud: {Title} ({Year})", 
                    fingerprint.MovieTitle, fingerprint.MovieYear);

                var url = $"{_cloudApiBaseUrl}/fingerprints/upload";
                var requestBody = new
                {
                    fingerprint = fingerprint.Fingerprint,
                    title = fingerprint.MovieTitle,
                    year = fingerprint.MovieYear,
                    tmdb_id = fingerprint.TmdbId,
                    confidence = fingerprint.Confidence,
                    verification_status = fingerprint.VerificationStatus,
                    file_size = fingerprint.FileSize,
                    duration = fingerprint.Duration,
                    upload_source = "jellyfin-plugin",
                    upload_version = "1.0"
                };

                var json = JsonSerializer.Serialize(requestBody);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                var response = await _httpClient.PostAsync(url, content);

                if (response.IsSuccessStatusCode)
                {
                    _logger.LogInformation("Successfully uploaded fingerprint: {Title} ({Year})", 
                        fingerprint.MovieTitle, fingerprint.MovieYear);
                    return true;
                }
                else
                {
                    var error = await response.Content.ReadAsStringAsync();
                    _logger.LogWarning("Failed to upload fingerprint. Status: {StatusCode}, Error: {Error}", 
                        response.StatusCode, error);
                    return false;
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error uploading fingerprint to cloud database");
                return false;
            }
        }

        /// <summary>
        /// Upload an unverified fingerprint to the cloud database
        /// </summary>
        public async Task<bool> UploadUnverifiedFingerprint(VideoFingerprintRecord fingerprint)
        {
            try
            {
                _logger.LogDebug("Uploading unverified fingerprint to cloud: {FileName}", fingerprint.FileName);

                var url = $"{_cloudApiBaseUrl}/fingerprints/upload-unverified";
                var requestBody = new
                {
                    fingerprint = fingerprint.Fingerprint,
                    file_name = fingerprint.FileName,
                    file_size = fingerprint.FileSize,
                    duration = fingerprint.Duration,
                    title = fingerprint.MovieTitle,
                    year = fingerprint.MovieYear,
                    tmdb_id = fingerprint.TmdbId,
                    confidence = fingerprint.Confidence,
                    verification_status = "unverified",
                    upload_source = "jellyfin-plugin",
                    upload_version = "1.0"
                };

                var json = JsonSerializer.Serialize(requestBody);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                var response = await _httpClient.PostAsync(url, content);

                if (response.IsSuccessStatusCode)
                {
                    _logger.LogInformation("Successfully uploaded unverified fingerprint: {FileName}", fingerprint.FileName);
                    return true;
                }
                else
                {
                    var error = await response.Content.ReadAsStringAsync();
                    _logger.LogWarning("Failed to upload unverified fingerprint. Status: {StatusCode}, Error: {Error}", 
                        response.StatusCode, error);
                    return false;
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error uploading unverified fingerprint to cloud database");
                return false;
            }
        }

        /// <summary>
        /// Get statistics about the cloud database
        /// </summary>
        public async Task<CloudDatabaseStats> GetCloudDatabaseStats()
        {
            try
            {
                var url = $"{_cloudApiBaseUrl}/stats";
                var response = await _httpClient.GetAsync(url);

                if (response.IsSuccessStatusCode)
                {
                    var json = await response.Content.ReadAsStringAsync();
                    var stats = JsonSerializer.Deserialize<CloudDatabaseStats>(json);
                    
                    _logger.LogDebug("Retrieved cloud database stats: {TotalFingerprints} total, {VerifiedFingerprints} verified",
                        stats.total_fingerprints, stats.verified_fingerprints);
                    
                    return stats;
                }

                return new CloudDatabaseStats();
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error getting cloud database stats");
                return new CloudDatabaseStats();
            }
        }

        /// <summary>
        /// Report a false positive match to improve the cloud database
        /// </summary>
        public async Task<bool> ReportFalsePositive(string fingerprint, string incorrectTitle, int incorrectYear, 
            string correctTitle, int correctYear, string reason)
        {
            try
            {
                _logger.LogInformation("Reporting false positive: {IncorrectTitle} → {CorrectTitle}", 
                    incorrectTitle, correctTitle);

                var url = $"{_cloudApiBaseUrl}/fingerprints/report-false-positive";
                var requestBody = new
                {
                    fingerprint = fingerprint,
                    incorrect_title = incorrectTitle,
                    incorrect_year = incorrectYear,
                    correct_title = correctTitle,
                    correct_year = correctYear,
                    reason = reason,
                    reported_by = "jellyfin-plugin",
                    report_date = DateTime.UtcNow
                };

                var json = JsonSerializer.Serialize(requestBody);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                var response = await _httpClient.PostAsync(url, content);

                if (response.IsSuccessStatusCode)
                {
                    _logger.LogInformation("Successfully reported false positive");
                    return true;
                }

                return false;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error reporting false positive");
                return false;
            }
        }
    }

    #region Response Models

    public class CloudSearchResponse
    {
        public List<CloudFingerprintResult> matches { get; set; } = new List<CloudFingerprintResult>();
        public int total_count { get; set; }
        public double search_time_ms { get; set; }
    }

    public class CloudFingerprintResult
    {
        public string fingerprint { get; set; }
        public string title { get; set; }
        public int year { get; set; }
        public string tmdb_id { get; set; }
        public double similarity { get; set; }
        public bool is_verified { get; set; }
        public string uploaded_by { get; set; }
        public string upload_date { get; set; }
        public long file_size { get; set; }
        public double duration { get; set; }
    }

    public class CloudFingerprintMatch
    {
        public bool Found { get; set; }
        public string Title { get; set; }
        public int Year { get; set; }
        public string TmdbId { get; set; }
        public double Similarity { get; set; }
        public bool IsVerified { get; set; }
        public string UploadedBy { get; set; }
        public DateTime UploadDate { get; set; }
    }

    public class CloudDatabaseStats
    {
        public int total_fingerprints { get; set; }
        public int verified_fingerprints { get; set; }
        public int unverified_fingerprints { get; set; }
        public int unique_movies { get; set; }
        public int unique_tv_shows { get; set; }
        public string last_updated { get; set; }
        public double database_size_mb { get; set; }
    }

    #endregion
}
