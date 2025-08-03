using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Entities.Movies;
using MediaBrowser.Controller.Entities.TV;
using MediaBrowser.Controller.Library;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.VideoFingerprinting.Services
{
    /// <summary>
    /// Main orchestration service for the video fingerprinting and identification workflow.
    /// Handles initial library scanning, verification process, and rename directory monitoring.
    /// </summary>
    public class VideoFingerprintingOrchestrator
    {
        private readonly ILogger<VideoFingerprintingOrchestrator> _logger;
        private readonly VideoFingerprintService _fingerprintService;
        private readonly CloudDatabaseService _cloudService;
        private readonly MetadataIdentificationService _metadataService;
        private readonly ILibraryManager _libraryManager;
        private readonly string _renameDirectoryPath;

        public VideoFingerprintingOrchestrator(
            ILogger<VideoFingerprintingOrchestrator> logger,
            VideoFingerprintService fingerprintService,
            CloudDatabaseService cloudService,
            MetadataIdentificationService metadataService,
            ILibraryManager libraryManager)
        {
            _logger = logger;
            _fingerprintService = fingerprintService;
            _cloudService = cloudService;
            _metadataService = metadataService;
            _libraryManager = libraryManager;
            
            // TODO: Move to configuration
            _renameDirectoryPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonVideos), "JellyfinRename");
            EnsureRenameDirectoryExists();
        }

        /// <summary>
        /// Phase 1: Initial library scan - Create fingerprints for all videos in Jellyfin libraries
        /// </summary>
        public async Task PerformInitialLibraryScan()
        {
            try
            {
                _logger.LogInformation("Starting initial library scan for video fingerprinting");

                var videoItems = _libraryManager.GetItemList(new InternalItemsQuery
                {
                    IncludeItemTypes = new[] { nameof(Movie), nameof(Episode) },
                    Recursive = true
                }).OfType<Video>().ToList();

                _logger.LogInformation("Found {VideoCount} videos in Jellyfin libraries", videoItems.Count);

                var processedCount = 0;
                var errorCount = 0;

                foreach (var video in videoItems)
                {
                    try
                    {
                        await ProcessVideoForInitialScan(video);
                        processedCount++;

                        if (processedCount % 10 == 0)
                        {
                            _logger.LogInformation("Initial scan progress: {Processed}/{Total} videos processed", 
                                processedCount, videoItems.Count);
                        }
                    }
                    catch (Exception ex)
                    {
                        _logger.LogError(ex, "Error processing video during initial scan: {VideoPath}", video.Path);
                        errorCount++;
                    }
                }

                _logger.LogInformation("Initial library scan completed: {Processed} processed, {Errors} errors", 
                    processedCount, errorCount);

                // Phase 2: Check all unverified fingerprints against cloud database
                await CheckUnverifiedFingerprintsAgainstCloud();

                // Phase 3: Start verification process for remaining unverified fingerprints
                await StartVerificationProcess();
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error during initial library scan");
                throw;
            }
        }

        /// <summary>
        /// Process a single video during initial library scan
        /// </summary>
        private async Task ProcessVideoForInitialScan(Video video)
        {
            try
            {
                if (string.IsNullOrEmpty(video.Path) || !File.Exists(video.Path))
                {
                    _logger.LogWarning("Video file not found: {VideoName}", video.Name);
                    return;
                }

                // Generate fingerprint for the video
                var fingerprint = await _fingerprintService.GenerateVideoFingerprint(video.Path);

                // Check if we already have this fingerprint
                var existingFingerprints = await _fingerprintService.FindSimilarFingerprints(fingerprint, 0.95);
                if (existingFingerprints.Any())
                {
                    _logger.LogDebug("Fingerprint already exists for {VideoName}", video.Name);
                    return;
                }

                // Save as unverified fingerprint initially
                await _fingerprintService.SaveFingerprintToDatabase(
                    video.Path, 
                    fingerprint, 
                    verificationStatus: "unverified"
                );

                _logger.LogDebug("Created fingerprint for {VideoName}", video.Name);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error processing video {VideoName} for initial scan", video.Name);
                throw;
            }
        }

        /// <summary>
        /// Phase 2: Check all unverified fingerprints against cloud database
        /// </summary>
        private async Task CheckUnverifiedFingerprintsAgainstCloud()
        {
            try
            {
                _logger.LogInformation("Checking unverified fingerprints against cloud database");

                var unverifiedFingerprints = await _fingerprintService.GetUnverifiedFingerprints();
                
                _logger.LogInformation("Found {Count} unverified fingerprints to check", unverifiedFingerprints.Count);

                var exactMatches = 0;
                var remainingForVerification = 0;

                foreach (var fingerprint in unverifiedFingerprints)
                {
                    try
                    {
                        var cloudMatch = await _cloudService.CheckFingerprintInCloud(fingerprint.Fingerprint);

                        if (cloudMatch.Found && cloudMatch.Similarity >= 0.95) // Exact match threshold
                        {
                            if (cloudMatch.IsVerified)
                            {
                                // Exact match found in cloud - delete from local database
                                await _fingerprintService.DeleteFingerprint(fingerprint.Id);
                                exactMatches++;

                                _logger.LogInformation("Exact verified match found in cloud for {FileName}: {Title} ({Year})", 
                                    fingerprint.FileName, cloudMatch.Title, cloudMatch.Year);
                            }
                            else
                            {
                                // Unverified match - keep for our own verification
                                remainingForVerification++;
                            }
                        }
                        else
                        {
                            // No exact match - needs verification
                            remainingForVerification++;
                        }
                    }
                    catch (Exception ex)
                    {
                        _logger.LogError(ex, "Error checking fingerprint {Id} against cloud", fingerprint.Id);
                        remainingForVerification++;
                    }
                }

                _logger.LogInformation("Cloud check completed: {ExactMatches} exact matches removed, {Remaining} remaining for verification", 
                    exactMatches, remainingForVerification);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error checking fingerprints against cloud database");
                throw;
            }
        }

        /// <summary>
        /// Phase 3: Start verification process for remaining unverified fingerprints
        /// </summary>
        private async Task StartVerificationProcess()
        {
            try
            {
                _logger.LogInformation("Starting verification process for remaining unverified fingerprints");

                var unverifiedFingerprints = await _fingerprintService.GetUnverifiedFingerprints();
                
                _logger.LogInformation("Processing {Count} fingerprints for verification", unverifiedFingerprints.Count);

                var verifiedCount = 0;
                var errorCount = 0;

                foreach (var fingerprint in unverifiedFingerprints)
                {
                    try
                    {
                        await VerifyFingerprintWithPhotofinish(fingerprint);
                        verifiedCount++;

                        if (verifiedCount % 5 == 0)
                        {
                            _logger.LogInformation("Verification progress: {Verified}/{Total} fingerprints processed", 
                                verifiedCount, unverifiedFingerprints.Count);
                        }
                    }
                    catch (Exception ex)
                    {
                        _logger.LogError(ex, "Error verifying fingerprint {Id}", fingerprint.Id);
                        errorCount++;
                    }
                }

                _logger.LogInformation("Verification process completed: {Verified} processed, {Errors} errors", 
                    verifiedCount, errorCount);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error during verification process");
                throw;
            }
        }

        /// <summary>
        /// Verify a fingerprint using the photofinish credits identification process
        /// </summary>
        private async Task VerifyFingerprintWithPhotofinish(VideoFingerprintRecord fingerprint)
        {
            try
            {
                _logger.LogDebug("Verifying fingerprint {Id} using photofinish process: {FileName}", 
                    fingerprint.Id, fingerprint.FileName);

                if (!File.Exists(fingerprint.FilePath))
                {
                    _logger.LogWarning("Video file not found for fingerprint {Id}: {FilePath}", 
                        fingerprint.Id, fingerprint.FilePath);
                    return;
                }

                // Create a temporary BaseItem for the MetadataIdentificationService
                var tempItem = new Movie { Path = fingerprint.FilePath, Name = fingerprint.FileName };

                // Use our photofinish credits identification
                var identificationResult = await _metadataService.TryIdentifyFromCredits(tempItem);

                if (identificationResult != null && identificationResult.Confidence >= 0.9) // 90% threshold
                {
                    // High confidence - mark as verified
                    await _fingerprintService.UpdateFingerprintVerification(
                        fingerprint.Id,
                        identificationResult.Title,
                        identificationResult.Year ?? 0,
                        identificationResult.TmdbId,
                        identificationResult.Confidence,
                        "verified"
                    );

                    // Verify that the fingerprint contains the identified movie info
                    var isConsistent = await VerifyFingerprintConsistency(fingerprint.Fingerprint, 
                        identificationResult.Title, identificationResult.Year ?? 0);

                    if (isConsistent)
                    {
                        // Upload to cloud as verified fingerprint
                        var updatedFingerprint = new VideoFingerprintRecord
                        {
                            Id = fingerprint.Id,
                            FilePath = fingerprint.FilePath,
                            FileName = fingerprint.FileName,
                            FileSize = fingerprint.FileSize,
                            Duration = fingerprint.Duration,
                            Fingerprint = fingerprint.Fingerprint,
                            MovieTitle = identificationResult.Title,
                            MovieYear = identificationResult.Year ?? 0,
                            TmdbId = identificationResult.TmdbId,
                            Confidence = identificationResult.Confidence,
                            VerificationStatus = "verified"
                        };

                        var uploadSuccess = await _cloudService.UploadVerifiedFingerprint(updatedFingerprint);
                        if (uploadSuccess)
                        {
                            await _fingerprintService.MarkFingerprintUploaded(fingerprint.Id);
                        }

                        _logger.LogInformation("Successfully verified and uploaded fingerprint: {Title} ({Year}) - {Confidence:F1}%", 
                            identificationResult.Title, identificationResult.Year, identificationResult.Confidence * 100);
                    }
                    else
                    {
                        _logger.LogWarning("Fingerprint consistency check failed for {Title} ({Year})", 
                            identificationResult.Title, identificationResult.Year);
                    }
                }
                else if (identificationResult != null && identificationResult.Confidence >= 0.6) // 60-90% threshold
                {
                    // Medium confidence - mark as partially verified but don't upload
                    await _fingerprintService.UpdateFingerprintVerification(
                        fingerprint.Id,
                        identificationResult.Title,
                        identificationResult.Year ?? 0,
                        identificationResult.TmdbId,
                        identificationResult.Confidence,
                        "partially_verified"
                    );

                    _logger.LogInformation("Partially verified fingerprint: {Title} ({Year}) - {Confidence:F1}% (below upload threshold)", 
                        identificationResult.Title, identificationResult.Year, identificationResult.Confidence * 100);
                }
                else
                {
                    // Low confidence or no identification - mark as failed verification
                    await _fingerprintService.UpdateFingerprintVerification(
                        fingerprint.Id,
                        "Unknown",
                        0,
                        null,
                        identificationResult?.Confidence ?? 0.0,
                        "verification_failed"
                    );

                    _logger.LogWarning("Failed to verify fingerprint {Id}: {FileName} - Low confidence or no identification", 
                        fingerprint.Id, fingerprint.FileName);
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error verifying fingerprint {Id} with photofinish", fingerprint.Id);
                throw;
            }
        }

        /// <summary>
        /// Verify that the fingerprint is consistent with the identified movie
        /// </summary>
        private async Task<bool> VerifyFingerprintConsistency(string fingerprint, string title, int year)
        {
            try
            {
                // This is a placeholder for more sophisticated consistency checking
                // Could involve checking duration, file size patterns, etc.
                
                // For now, we'll do a simple check that the fingerprint doesn't match 
                // any known fingerprints for different movies
                var similarFingerprints = await _fingerprintService.FindSimilarFingerprints(fingerprint, 0.85);
                
                foreach (var similar in similarFingerprints)
                {
                    if (!string.IsNullOrEmpty(similar.MovieTitle) && 
                        !similar.MovieTitle.Equals(title, StringComparison.OrdinalIgnoreCase) &&
                        similar.MovieYear != year)
                    {
                        _logger.LogWarning("Consistency check failed: fingerprint matches different movie {OtherTitle} ({OtherYear})", 
                            similar.MovieTitle, similar.MovieYear);
                        return false;
                    }
                }

                return true;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error checking fingerprint consistency");
                return false;
            }
        }

        /// <summary>
        /// Monitor rename directory for new videos to process
        /// </summary>
        public async Task ProcessRenameDirectory()
        {
            try
            {
                if (!Directory.Exists(_renameDirectoryPath))
                {
                    _logger.LogInformation("Rename directory does not exist: {Path}", _renameDirectoryPath);
                    return;
                }

                var videoFiles = Directory.GetFiles(_renameDirectoryPath, "*.*", SearchOption.AllDirectories)
                    .Where(f => IsVideoFile(f))
                    .ToList();

                if (!videoFiles.Any())
                {
                    _logger.LogDebug("No video files found in rename directory");
                    return;
                }

                _logger.LogInformation("Processing {Count} videos from rename directory", videoFiles.Count);

                foreach (var videoFile in videoFiles)
                {
                    try
                    {
                        await ProcessRenameDirectoryVideo(videoFile);
                    }
                    catch (Exception ex)
                    {
                        _logger.LogError(ex, "Error processing rename directory video: {VideoFile}", videoFile);
                    }
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error processing rename directory");
                throw;
            }
        }

        /// <summary>
        /// Process a single video from the rename directory
        /// </summary>
        private async Task ProcessRenameDirectoryVideo(string videoPath)
        {
            try
            {
                _logger.LogDebug("Processing rename directory video: {VideoPath}", videoPath);

                // Generate fingerprint
                var fingerprint = await _fingerprintService.GenerateVideoFingerprint(videoPath);

                // Check cloud database first
                var cloudMatch = await _cloudService.CheckFingerprintInCloud(fingerprint);

                if (cloudMatch.Found && cloudMatch.Similarity >= 0.85)
                {
                    // Found in cloud database
                    await HandleCloudMatchForRenameVideo(videoPath, cloudMatch);
                    return;
                }

                // Not in cloud - perform credits identification
                var fileInfo = new FileInfo(videoPath);
                var tempItem = new Movie { Path = videoPath, Name = fileInfo.Name };

                var identificationResult = await _metadataService.TryIdentifyFromCredits(tempItem);

                if (identificationResult != null)
                {
                    if (identificationResult.Confidence >= 0.9) // 90%+ = verified
                    {
                        await HandleHighConfidenceRenameVideo(videoPath, fingerprint, identificationResult);
                    }
                    else if (identificationResult.Confidence >= 0.6) // 60-90% = rename and upload as unverified
                    {
                        await HandleMediumConfidenceRenameVideo(videoPath, fingerprint, identificationResult);
                    }
                    else
                    {
                        _logger.LogWarning("Low confidence identification for rename video {VideoPath}: {Confidence:F1}%", 
                            videoPath, identificationResult.Confidence * 100);
                    }
                }
                else
                {
                    _logger.LogWarning("Could not identify rename video: {VideoPath}", videoPath);
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error processing rename directory video {VideoPath}", videoPath);
                throw;
            }
        }

        /// <summary>
        /// Handle cloud match for rename directory video
        /// </summary>
        private async Task HandleCloudMatchForRenameVideo(string videoPath, CloudFingerprintMatch cloudMatch)
        {
            try
            {
                var newFileName = $"{cloudMatch.Title} ({cloudMatch.Year}).{Path.GetExtension(videoPath)}";
                var targetDirectory = DetermineTargetDirectory(cloudMatch.Title, cloudMatch.Year);
                var newPath = Path.Combine(targetDirectory, newFileName);

                // Ensure target directory exists
                Directory.CreateDirectory(targetDirectory);

                // Move and rename file
                File.Move(videoPath, newPath);

                _logger.LogInformation("Moved and renamed video based on cloud match: {OldPath} → {NewPath}", 
                    videoPath, newPath);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error handling cloud match for rename video {VideoPath}", videoPath);
                throw;
            }
        }

        /// <summary>
        /// Handle high confidence (90%+) identification for rename directory video
        /// </summary>
        private async Task HandleHighConfidenceRenameVideo(string videoPath, string fingerprint, 
            MetadataIdentificationService.CreditsIdentificationResult identificationResult)
        {
            try
            {
                // Save as verified fingerprint
                await _fingerprintService.SaveFingerprintToDatabase(
                    videoPath,
                    fingerprint,
                    identificationResult.Title,
                    identificationResult.Year ?? 0,
                    identificationResult.TmdbId,
                    identificationResult.Confidence,
                    "verified"
                );

                // Upload to cloud as verified
                var fingerprintRecord = new VideoFingerprintRecord
                {
                    FilePath = videoPath,
                    FileName = Path.GetFileName(videoPath),
                    FileSize = new FileInfo(videoPath).Length,
                    Duration = await _fingerprintService.GetVideoDuration(videoPath),
                    Fingerprint = fingerprint,
                    MovieTitle = identificationResult.Title,
                    MovieYear = identificationResult.Year ?? 0,
                    TmdbId = identificationResult.TmdbId,
                    Confidence = identificationResult.Confidence,
                    VerificationStatus = "verified"
                };

                await _cloudService.UploadVerifiedFingerprint(fingerprintRecord);

                // Rename and move file
                var newFileName = $"{identificationResult.Title} ({identificationResult.Year}).{Path.GetExtension(videoPath)}";
                var targetDirectory = DetermineTargetDirectory(identificationResult.Title, identificationResult.Year ?? 0);
                var newPath = Path.Combine(targetDirectory, newFileName);

                Directory.CreateDirectory(targetDirectory);
                File.Move(videoPath, newPath);

                _logger.LogInformation("High confidence rename: {OldPath} → {NewPath} ({Confidence:F1}%)", 
                    videoPath, newPath, identificationResult.Confidence * 100);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error handling high confidence rename video {VideoPath}", videoPath);
                throw;
            }
        }

        /// <summary>
        /// Handle medium confidence (60-90%) identification for rename directory video
        /// </summary>
        private async Task HandleMediumConfidenceRenameVideo(string videoPath, string fingerprint, 
            MetadataIdentificationService.CreditsIdentificationResult identificationResult)
        {
            try
            {
                // Save as unverified fingerprint
                await _fingerprintService.SaveFingerprintToDatabase(
                    videoPath,
                    fingerprint,
                    identificationResult.Title,
                    identificationResult.Year ?? 0,
                    identificationResult.TmdbId,
                    identificationResult.Confidence,
                    "unverified"
                );

                // Upload to cloud as unverified
                var fingerprintRecord = new VideoFingerprintRecord
                {
                    FilePath = videoPath,
                    FileName = Path.GetFileName(videoPath),
                    FileSize = new FileInfo(videoPath).Length,
                    Duration = await _fingerprintService.GetVideoDuration(videoPath),
                    Fingerprint = fingerprint,
                    MovieTitle = identificationResult.Title,
                    MovieYear = identificationResult.Year ?? 0,
                    TmdbId = identificationResult.TmdbId,
                    Confidence = identificationResult.Confidence,
                    VerificationStatus = "unverified"
                };

                await _cloudService.UploadUnverifiedFingerprint(fingerprintRecord);

                // Rename and move file
                var newFileName = $"{identificationResult.Title} ({identificationResult.Year}).{Path.GetExtension(videoPath)}";
                var targetDirectory = DetermineTargetDirectory(identificationResult.Title, identificationResult.Year ?? 0);
                var newPath = Path.Combine(targetDirectory, newFileName);

                Directory.CreateDirectory(targetDirectory);
                File.Move(videoPath, newPath);

                _logger.LogInformation("Medium confidence rename: {OldPath} → {NewPath} ({Confidence:F1}%) - uploaded as unverified", 
                    videoPath, newPath, identificationResult.Confidence * 100);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error handling medium confidence rename video {VideoPath}", videoPath);
                throw;
            }
        }

        /// <summary>
        /// Determine target directory for movies vs TV shows
        /// </summary>
        private string DetermineTargetDirectory(string title, int year)
        {
            // Simple logic - could be enhanced with TMDB type checking
            var moviesDirectory = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonVideos), "Movies");
            var tvDirectory = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonVideos), "TV Shows");

            // For now, assume everything is a movie
            // TODO: Check TMDB to determine if it's a movie or TV show
            return moviesDirectory;
        }

        /// <summary>
        /// Check if a file is a video file based on extension
        /// </summary>
        private bool IsVideoFile(string filePath)
        {
            var videoExtensions = new[] { ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".m4v", ".flv", ".webm", ".ts", ".m2ts" };
            var extension = Path.GetExtension(filePath).ToLowerInvariant();
            return videoExtensions.Contains(extension);
        }

        /// <summary>
        /// Ensure the rename directory exists
        /// </summary>
        private void EnsureRenameDirectoryExists()
        {
            try
            {
                if (!Directory.Exists(_renameDirectoryPath))
                {
                    Directory.CreateDirectory(_renameDirectoryPath);
                    _logger.LogInformation("Created rename directory: {Path}", _renameDirectoryPath);
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to create rename directory: {Path}", _renameDirectoryPath);
            }
        }
    }
}
