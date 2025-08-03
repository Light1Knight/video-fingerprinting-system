using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using System.Data.SQLite;

namespace Jellyfin.Plugin.VideoFingerprinting.Services
{
    /// <summary>
    /// Service for creating and managing video fingerprints using perceptual hashing.
    /// Generates unique fingerprints based on visual content for duplicate detection and identification.
    /// </summary>
    public class VideoFingerprintService
    {
        private readonly ILogger<VideoFingerprintService> _logger;
        private readonly string _databasePath;

        public VideoFingerprintService(ILogger<VideoFingerprintService> logger)
        {
            _logger = logger;
            _databasePath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), 
                "Jellyfin", "VideoFingerprints.db");
            
            InitializeDatabase();
        }

        /// <summary>
        /// Initialize the local SQLite database for fingerprint storage
        /// </summary>
        private void InitializeDatabase()
        {
            try
            {
                var dbDir = Path.GetDirectoryName(_databasePath);
                if (!Directory.Exists(dbDir))
                {
                    Directory.CreateDirectory(dbDir);
                }

                using var connection = new SQLiteConnection($"Data Source={_databasePath}");
                connection.Open();

                var createTableQuery = @"
                    CREATE TABLE IF NOT EXISTS VideoFingerprints (
                        Id INTEGER PRIMARY KEY AUTOINCREMENT,
                        FilePath TEXT NOT NULL,
                        FileName TEXT NOT NULL,
                        FileSize INTEGER NOT NULL,
                        Duration REAL NOT NULL,
                        Fingerprint TEXT NOT NULL,
                        FingerprintType TEXT NOT NULL DEFAULT 'perceptual',
                        VerificationStatus TEXT NOT NULL DEFAULT 'unverified',
                        MovieTitle TEXT,
                        MovieYear INTEGER,
                        TmdbId TEXT,
                        Confidence REAL,
                        CreatedAt DATETIME DEFAULT CURRENT_TIMESTAMP,
                        UploadedToCloud BOOLEAN DEFAULT FALSE,
                        CloudFingerprint BOOLEAN DEFAULT FALSE,
                        UNIQUE(Fingerprint)
                    );

                    CREATE INDEX IF NOT EXISTS idx_fingerprint ON VideoFingerprints(Fingerprint);
                    CREATE INDEX IF NOT EXISTS idx_filepath ON VideoFingerprints(FilePath);
                    CREATE INDEX IF NOT EXISTS idx_verification ON VideoFingerprints(VerificationStatus);
                    CREATE INDEX IF NOT EXISTS idx_cloud ON VideoFingerprints(UploadedToCloud);
                ";

                using var command = new SQLiteCommand(createTableQuery, connection);
                command.ExecuteNonQuery();

                _logger.LogInformation("Video fingerprint database initialized at {DatabasePath}", _databasePath);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to initialize fingerprint database");
                throw;
            }
        }

        /// <summary>
        /// Generate a perceptual hash fingerprint for a video file.
        /// Uses frame sampling and average hash algorithm for content-based identification.
        /// </summary>
        public async Task<string> GenerateVideoFingerprint(string videoPath)
        {
            try
            {
                _logger.LogDebug("Generating fingerprint for video: {VideoPath}", videoPath);

                if (!File.Exists(videoPath))
                {
                    throw new FileNotFoundException($"Video file not found: {videoPath}");
                }

                // Extract key frames for fingerprinting (every 30 seconds, max 20 frames)
                var frameHashes = await ExtractFrameHashes(videoPath);
                
                if (!frameHashes.Any())
                {
                    throw new InvalidOperationException("Could not extract any frames for fingerprinting");
                }

                // Combine frame hashes into a single fingerprint
                var combinedHash = CombineFrameHashes(frameHashes);
                
                _logger.LogDebug("Generated fingerprint for {VideoPath}: {Fingerprint} (from {FrameCount} frames)", 
                    videoPath, combinedHash, frameHashes.Count);

                return combinedHash;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error generating fingerprint for video {VideoPath}", videoPath);
                throw;
            }
        }

        /// <summary>
        /// Extract frame hashes from video at regular intervals
        /// </summary>
        private async Task<List<string>> ExtractFrameHashes(string videoPath)
        {
            var frameHashes = new List<string>();
            var tempDir = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString());
            
            try
            {
                Directory.CreateDirectory(tempDir);

                // Get video duration first
                var duration = await GetVideoDuration(videoPath);
                if (duration <= 0)
                {
                    throw new InvalidOperationException("Could not get video duration");
                }

                // Extract frames every 30 seconds, maximum 20 frames
                var interval = Math.Max(30.0, duration / 20.0);
                var frameCount = Math.Min(20, (int)(duration / 30.0) + 1);

                _logger.LogDebug("Extracting {FrameCount} frames at {Interval:F1}s intervals from {Duration:F1}s video", 
                    frameCount, interval, duration);

                for (int i = 0; i < frameCount; i++)
                {
                    var timestamp = i * interval;
                    if (timestamp >= duration) break;

                    var framePath = Path.Combine(tempDir, $"frame_{i:03d}.png");
                    
                    // Extract frame using FFmpeg
                    var extractArgs = $"-ss {timestamp:F2} -i \"{videoPath}\" -vframes 1 -vf \"scale=32:32\" \"{framePath}\"";
                    
                    var process = new Process
                    {
                        StartInfo = new ProcessStartInfo
                        {
                            FileName = "ffmpeg",
                            Arguments = extractArgs,
                            UseShellExecute = false,
                            RedirectStandardOutput = true,
                            RedirectStandardError = true,
                            CreateNoWindow = true
                        }
                    };

                    process.Start();
                    await process.WaitForExitAsync();

                    if (File.Exists(framePath))
                    {
                        // Generate perceptual hash for this frame
                        var frameHash = await GenerateImageHash(framePath);
                        if (!string.IsNullOrEmpty(frameHash))
                        {
                            frameHashes.Add(frameHash);
                        }
                    }
                }

                return frameHashes;
            }
            finally
            {
                // Cleanup temp directory
                try
                {
                    if (Directory.Exists(tempDir))
                    {
                        Directory.Delete(tempDir, true);
                    }
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "Failed to cleanup temp directory {TempDir}", tempDir);
                }
            }
        }

        /// <summary>
        /// Get video duration using FFprobe
        /// </summary>
        private async Task<double> GetVideoDuration(string videoPath)
        {
            var process = new Process
            {
                StartInfo = new ProcessStartInfo
                {
                    FileName = "ffprobe",
                    Arguments = $"-v quiet -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 \"{videoPath}\"",
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    CreateNoWindow = true
                }
            };

            process.Start();
            var output = await process.StandardOutput.ReadToEndAsync();
            await process.WaitForExitAsync();

            if (double.TryParse(output.Trim(), out double duration))
            {
                return duration;
            }

            return 0;
        }

        /// <summary>
        /// Generate perceptual hash for an image using average hash algorithm
        /// </summary>
        private async Task<string> GenerateImageHash(string imagePath)
        {
            try
            {
                // Use ImageMagick or simple pixel sampling for hash generation
                // For now, we'll use a simple approach with FFmpeg to get pixel data
                var process = new Process
                {
                    StartInfo = new ProcessStartInfo
                    {
                        FileName = "ffmpeg",
                        Arguments = $"-i \"{imagePath}\" -vf \"scale=8:8,format=gray\" -f rawvideo -pix_fmt gray -",
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true
                    }
                };

                process.Start();
                var pixelData = new List<byte>();
                
                // Read pixel data
                var buffer = new byte[4096];
                int bytesRead;
                while ((bytesRead = await process.StandardOutput.BaseStream.ReadAsync(buffer, 0, buffer.Length)) > 0)
                {
                    for (int i = 0; i < bytesRead; i++)
                    {
                        pixelData.Add(buffer[i]);
                    }
                }

                await process.WaitForExitAsync();

                if (pixelData.Count >= 64) // 8x8 = 64 pixels
                {
                    // Calculate average pixel value
                    var average = pixelData.Take(64).Average(b => (double)b);
                    
                    // Generate hash based on pixels above/below average
                    var hashBits = new StringBuilder();
                    for (int i = 0; i < 64; i++)
                    {
                        hashBits.Append(pixelData[i] >= average ? '1' : '0');
                    }

                    // Convert binary to hex
                    var hash = Convert.ToHexString(
                        Enumerable.Range(0, hashBits.Length / 8)
                            .Select(i => Convert.ToByte(hashBits.ToString().Substring(i * 8, 8), 2))
                            .ToArray()
                    );

                    return hash;
                }

                return null;
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Failed to generate hash for image {ImagePath}", imagePath);
                return null;
            }
        }

        /// <summary>
        /// Combine multiple frame hashes into a single video fingerprint
        /// </summary>
        private string CombineFrameHashes(List<string> frameHashes)
        {
            if (!frameHashes.Any())
            {
                throw new ArgumentException("No frame hashes to combine");
            }

            // Create a combined hash by XORing all frame hashes
            var combinedBytes = new byte[frameHashes.First().Length / 2];
            
            foreach (var hash in frameHashes)
            {
                var hashBytes = Convert.FromHexString(hash);
                for (int i = 0; i < Math.Min(combinedBytes.Length, hashBytes.Length); i++)
                {
                    combinedBytes[i] ^= hashBytes[i];
                }
            }

            // Add frame count and duration info to make fingerprint more unique
            var fingerprint = Convert.ToHexString(combinedBytes) + $"_{frameHashes.Count:X2}";
            
            return fingerprint;
        }

        /// <summary>
        /// Save video fingerprint to local database
        /// </summary>
        public async Task SaveFingerprintToDatabase(string filePath, string fingerprint, 
            string title = null, int? year = null, string tmdbId = null, double confidence = 0.0,
            string verificationStatus = "unverified")
        {
            try
            {
                var fileInfo = new FileInfo(filePath);
                var duration = await GetVideoDuration(filePath);

                using var connection = new SQLiteConnection($"Data Source={_databasePath}");
                connection.Open();

                var insertQuery = @"
                    INSERT OR REPLACE INTO VideoFingerprints 
                    (FilePath, FileName, FileSize, Duration, Fingerprint, MovieTitle, MovieYear, 
                     TmdbId, Confidence, VerificationStatus, CreatedAt)
                    VALUES 
                    (@FilePath, @FileName, @FileSize, @Duration, @Fingerprint, @MovieTitle, @MovieYear, 
                     @TmdbId, @Confidence, @VerificationStatus, @CreatedAt)
                ";

                using var command = new SQLiteCommand(insertQuery, connection);
                command.Parameters.AddWithValue("@FilePath", filePath);
                command.Parameters.AddWithValue("@FileName", fileInfo.Name);
                command.Parameters.AddWithValue("@FileSize", fileInfo.Length);
                command.Parameters.AddWithValue("@Duration", duration);
                command.Parameters.AddWithValue("@Fingerprint", fingerprint);
                command.Parameters.AddWithValue("@MovieTitle", title ?? (object)DBNull.Value);
                command.Parameters.AddWithValue("@MovieYear", year ?? (object)DBNull.Value);
                command.Parameters.AddWithValue("@TmdbId", tmdbId ?? (object)DBNull.Value);
                command.Parameters.AddWithValue("@Confidence", confidence);
                command.Parameters.AddWithValue("@VerificationStatus", verificationStatus);
                command.Parameters.AddWithValue("@CreatedAt", DateTime.UtcNow);

                await command.ExecuteNonQueryAsync();

                _logger.LogInformation("Saved fingerprint for {FileName} with status {Status}", 
                    fileInfo.Name, verificationStatus);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to save fingerprint to database for {FilePath}", filePath);
                throw;
            }
        }

        /// <summary>
        /// Search for similar fingerprints in local database
        /// </summary>
        public async Task<List<VideoFingerprintRecord>> FindSimilarFingerprints(string fingerprint, double similarityThreshold = 0.85)
        {
            var results = new List<VideoFingerprintRecord>();

            try
            {
                using var connection = new SQLiteConnection($"Data Source={_databasePath}");
                connection.Open();

                var selectQuery = "SELECT * FROM VideoFingerprints";

                using var command = new SQLiteCommand(selectQuery, connection);
                using var reader = await command.ExecuteReaderAsync();

                while (await reader.ReadAsync())
                {
                    var dbFingerprint = reader.GetString("Fingerprint");
                    var similarity = CalculateFingerprintSimilarity(fingerprint, dbFingerprint);

                    if (similarity >= similarityThreshold)
                    {
                        var record = new VideoFingerprintRecord
                        {
                            Id = reader.GetInt32("Id"),
                            FilePath = reader.GetString("FilePath"),
                            FileName = reader.GetString("FileName"),
                            FileSize = reader.GetInt64("FileSize"),
                            Duration = reader.GetDouble("Duration"),
                            Fingerprint = dbFingerprint,
                            VerificationStatus = reader.GetString("VerificationStatus"),
                            MovieTitle = reader.IsDBNull("MovieTitle") ? null : reader.GetString("MovieTitle"),
                            MovieYear = reader.IsDBNull("MovieYear") ? null : reader.GetInt32("MovieYear"),
                            TmdbId = reader.IsDBNull("TmdbId") ? null : reader.GetString("TmdbId"),
                            Confidence = reader.GetDouble("Confidence"),
                            CreatedAt = reader.GetDateTime("CreatedAt"),
                            UploadedToCloud = reader.GetBoolean("UploadedToCloud"),
                            Similarity = similarity
                        };

                        results.Add(record);
                    }
                }

                return results.OrderByDescending(r => r.Similarity).ToList();
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to search for similar fingerprints");
                return results;
            }
        }

        /// <summary>
        /// Calculate similarity between two fingerprints using Hamming distance
        /// </summary>
        private double CalculateFingerprintSimilarity(string fingerprint1, string fingerprint2)
        {
            if (fingerprint1 == fingerprint2)
                return 1.0;

            // Extract the hash part (before the frame count suffix)
            var hash1 = fingerprint1.Split('_')[0];
            var hash2 = fingerprint2.Split('_')[0];

            if (hash1.Length != hash2.Length)
                return 0.0;

            try
            {
                var bytes1 = Convert.FromHexString(hash1);
                var bytes2 = Convert.FromHexString(hash2);

                int differences = 0;
                int totalBits = bytes1.Length * 8;

                for (int i = 0; i < bytes1.Length; i++)
                {
                    // Count different bits using XOR
                    var xor = bytes1[i] ^ bytes2[i];
                    while (xor != 0)
                    {
                        differences++;
                        xor &= (byte)(xor - 1); // Remove rightmost set bit
                    }
                }

                // Return similarity as percentage of matching bits
                return 1.0 - (double)differences / totalBits;
            }
            catch
            {
                return 0.0;
            }
        }

        /// <summary>
        /// Get all unverified fingerprints for processing
        /// </summary>
        public async Task<List<VideoFingerprintRecord>> GetUnverifiedFingerprints()
        {
            var results = new List<VideoFingerprintRecord>();

            try
            {
                using var connection = new SQLiteConnection($"Data Source={_databasePath}");
                connection.Open();

                var selectQuery = "SELECT * FROM VideoFingerprints WHERE VerificationStatus = 'unverified'";

                using var command = new SQLiteCommand(selectQuery, connection);
                using var reader = await command.ExecuteReaderAsync();

                while (await reader.ReadAsync())
                {
                    var record = new VideoFingerprintRecord
                    {
                        Id = reader.GetInt32("Id"),
                        FilePath = reader.GetString("FilePath"),
                        FileName = reader.GetString("FileName"),
                        FileSize = reader.GetInt64("FileSize"),
                        Duration = reader.GetDouble("Duration"),
                        Fingerprint = reader.GetString("Fingerprint"),
                        VerificationStatus = reader.GetString("VerificationStatus"),
                        MovieTitle = reader.IsDBNull("MovieTitle") ? null : reader.GetString("MovieTitle"),
                        MovieYear = reader.IsDBNull("MovieYear") ? null : reader.GetInt32("MovieYear"),
                        TmdbId = reader.IsDBNull("TmdbId") ? null : reader.GetString("TmdbId"),
                        Confidence = reader.GetDouble("Confidence"),
                        CreatedAt = reader.GetDateTime("CreatedAt"),
                        UploadedToCloud = reader.GetBoolean("UploadedToCloud")
                    };

                    results.Add(record);
                }

                return results;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to get unverified fingerprints");
                return results;
            }
        }

        /// <summary>
        /// Update fingerprint verification status and movie information
        /// </summary>
        public async Task UpdateFingerprintVerification(int fingerprintId, string title, int year, 
            string tmdbId, double confidence, string verificationStatus)
        {
            try
            {
                using var connection = new SQLiteConnection($"Data Source={_databasePath}");
                connection.Open();

                var updateQuery = @"
                    UPDATE VideoFingerprints 
                    SET MovieTitle = @MovieTitle, MovieYear = @MovieYear, TmdbId = @TmdbId, 
                        Confidence = @Confidence, VerificationStatus = @VerificationStatus
                    WHERE Id = @Id
                ";

                using var command = new SQLiteCommand(updateQuery, connection);
                command.Parameters.AddWithValue("@MovieTitle", title);
                command.Parameters.AddWithValue("@MovieYear", year);
                command.Parameters.AddWithValue("@TmdbId", tmdbId);
                command.Parameters.AddWithValue("@Confidence", confidence);
                command.Parameters.AddWithValue("@VerificationStatus", verificationStatus);
                command.Parameters.AddWithValue("@Id", fingerprintId);

                await command.ExecuteNonQueryAsync();

                _logger.LogInformation("Updated fingerprint {Id} verification: {Title} ({Year}) - {Confidence:F1}% - {Status}", 
                    fingerprintId, title, year, confidence * 100, verificationStatus);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to update fingerprint verification for ID {Id}", fingerprintId);
                throw;
            }
        }

        /// <summary>
        /// Mark fingerprint as uploaded to cloud
        /// </summary>
        public async Task MarkFingerprintUploaded(int fingerprintId)
        {
            try
            {
                using var connection = new SQLiteConnection($"Data Source={_databasePath}");
                connection.Open();

                var updateQuery = "UPDATE VideoFingerprints SET UploadedToCloud = 1 WHERE Id = @Id";

                using var command = new SQLiteCommand(updateQuery, connection);
                command.Parameters.AddWithValue("@Id", fingerprintId);

                await command.ExecuteNonQueryAsync();

                _logger.LogDebug("Marked fingerprint {Id} as uploaded to cloud", fingerprintId);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to mark fingerprint {Id} as uploaded", fingerprintId);
                throw;
            }
        }

        /// <summary>
        /// Delete fingerprint from local database (used when exact match found in cloud)
        /// </summary>
        public async Task DeleteFingerprint(int fingerprintId)
        {
            try
            {
                using var connection = new SQLiteConnection($"Data Source={_databasePath}");
                connection.Open();

                var deleteQuery = "DELETE FROM VideoFingerprints WHERE Id = @Id";

                using var command = new SQLiteCommand(deleteQuery, connection);
                command.Parameters.AddWithValue("@Id", fingerprintId);

                await command.ExecuteNonQueryAsync();

                _logger.LogDebug("Deleted fingerprint {Id} from local database", fingerprintId);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Failed to delete fingerprint {Id}", fingerprintId);
                throw;
            }
        }
    }

    /// <summary>
    /// Represents a video fingerprint record from the database
    /// </summary>
    public class VideoFingerprintRecord
    {
        public int Id { get; set; }
        public string FilePath { get; set; }
        public string FileName { get; set; }
        public long FileSize { get; set; }
        public double Duration { get; set; }
        public string Fingerprint { get; set; }
        public string VerificationStatus { get; set; }
        public string MovieTitle { get; set; }
        public int? MovieYear { get; set; }
        public string TmdbId { get; set; }
        public double Confidence { get; set; }
        public DateTime CreatedAt { get; set; }
        public bool UploadedToCloud { get; set; }
        public double Similarity { get; set; } // Used for search results
    }
}
