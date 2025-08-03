using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using MediaBrowser.Controller.Entities;
using MediaBrowser.Controller.Entities.Movies;
using MediaBrowser.Controller.Entities.TV;
using MediaBrowser.Model.Entities;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.VideoFingerprinting.Services
{
    /// <summary>
    /// Service for identifying movies by reading end credits using computer vision/OCR.
    /// Extracts cast/crew names from credits and searches TMDB for correct title and year.
    /// </summary>
    public class MetadataIdentificationService
    {
        private readonly ILogger<MetadataIdentificationService> _logger;
        private readonly HttpClient _httpClient;
        private const string TMDB_API_KEY = "your-tmdb-api-key"; // TODO: Move to config
        private const string TMDB_BASE_URL = "https://api.themoviedb.org/3";

        public MetadataIdentificationService(ILogger<MetadataIdentificationService> logger, HttpClient httpClient)
        {
            _logger = logger;
            _httpClient = httpClient;
        }

        /// <summary>
        /// Identify movie by reading end credits with computer vision.
        /// </summary>
        /// <param name="item">The media item to identify.</param>
        /// <returns>Identified title and year, or null if no match found.</returns>
        public async Task<CreditsIdentificationResult> TryIdentifyFromCredits(BaseItem item)
        {
            try
            {
                _logger.LogInformation("Starting credits identification for {ItemName}", item.Name);

                // Step 1: Create photofinish composite of credits
                var creditsComposite = await CreatePhotofinishCreditsComposite(item.Path);
                if (string.IsNullOrEmpty(creditsComposite))
                {
                    _logger.LogWarning("No credits composite created from {ItemName}", item.Name);
                    return null;
                }

                // Step 2: Use OCR to extract text from composite
                var creditsText = await ExtractTextFromComposite(creditsComposite);
                if (string.IsNullOrEmpty(creditsText))
                {
                    _logger.LogWarning("No text extracted from credits composite of {ItemName}", item.Name);
                    CleanupTempFile(creditsComposite);
                    return null;
                }

                // Step 3: Parse credits to find cast and crew
                var creditsInfo = ParseCreditsText(creditsText);
                if (!creditsInfo.Cast.Any() && !creditsInfo.Directors.Any())
                {
                    _logger.LogWarning("No recognizable cast/crew found in credits of {ItemName}", item.Name);
                    CleanupTempFile(creditsComposite);
                    return null;
                }

                // Step 4: Search TMDB using the extracted information
                var tmdbResult = await SearchTMDBWithCredits(creditsInfo);
                
                // Cleanup temporary files
                CleanupTempFile(creditsComposite);

                return tmdbResult;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error identifying movie from credits: {ItemName}", item.Name);
                return null;
            }
        }

        /// <summary>
        /// Detect credits start time by checking for black corners and overall darkness.
        /// Phase 1: Rush through movie checking every 100th frame for all-black corners.
        /// Phase 2: Fine-tune by backing up frame-by-frame until overall brightness is near-zero.
        /// </summary>
        private async Task<double?> DetectCreditsStartTime(string videoPath)
        {
            try
            {
                _logger.LogDebug("Detecting credits start time using precise corner+brightness analysis for {VideoPath}", videoPath);

                // Get video info
                var infoProcess = new Process
                {
                    StartInfo = new ProcessStartInfo
                    {
                        FileName = "ffprobe",
                        Arguments = $"-v quiet -show_entries stream=duration,r_frame_rate -select_streams v:0 -of csv=p=0 \"{videoPath}\"",
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true
                    }
                };

                infoProcess.Start();
                var infoOutput = await infoProcess.StandardOutput.ReadToEndAsync();
                await infoProcess.WaitForExitAsync();

                var infoParts = infoOutput.Trim().Split(',');
                if (infoParts.Length < 2) return null;

                if (!double.TryParse(infoParts[0], out double duration)) return null;
                
                var fpsStr = infoParts[1].Split('/');
                if (fpsStr.Length != 2 || !double.TryParse(fpsStr[0], out double fpsNum) || !double.TryParse(fpsStr[1], out double fpsDen))
                    return null;

                double fps = fpsNum / fpsDen;
                int totalFrames = (int)(duration * fps);

                _logger.LogDebug("Video: {Duration:F1}min, {Fps:F2}fps, {TotalFrames} frames", duration / 60, fps, totalFrames);

                // Phase 1: Rush through movie checking every 100th frame for all-black corners
                int roughCreditsFrame = -1;
                int startFrame = (int)(totalFrames * 0.70); // Start at 70% to be safe

                _logger.LogDebug("Phase 1: Scanning every 100th frame from {StartTime:F1}min", (startFrame / fps) / 60);

                for (int frameNum = startFrame; frameNum < totalFrames; frameNum += 100)
                {
                    if (await AreAllCornersBlack(videoPath, frameNum))
                    {
                        roughCreditsFrame = frameNum;
                        _logger.LogDebug("Found all-black corners at frame {FrameNum} ({Time:F1}min)", 
                            frameNum, (frameNum / fps) / 60);
                        break;
                    }
                }

                if (roughCreditsFrame == -1)
                {
                    _logger.LogWarning("No all-black corners found, using fallback");
                    return duration * 0.95; // Fallback to 95%
                }

                // Phase 2: Fine-tune by backing up frame-by-frame until overall brightness is near-zero
                _logger.LogDebug("Phase 2: Fine-tuning from frame {RoughFrame}", roughCreditsFrame);

                int preciseCreditsFrame = roughCreditsFrame;
                for (int frameNum = roughCreditsFrame; frameNum >= Math.Max(0, roughCreditsFrame - 500); frameNum--)
                {
                    double overallBrightness = await GetOverallBrightness(videoPath, frameNum);
                    
                    _logger.LogDebug("Frame {FrameNum}: brightness {Brightness:F2}", frameNum, overallBrightness);

                    if (overallBrightness <= 5.0) // Near-zero brightness threshold
                    {
                        preciseCreditsFrame = frameNum;
                        break;
                    }
                }

                double creditsStartTime = preciseCreditsFrame / fps;
                _logger.LogInformation("Precise credits start detected at frame {Frame} ({Time:F1} minutes)", 
                    preciseCreditsFrame, creditsStartTime / 60);

                return creditsStartTime;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error detecting credits start time");
                return null;
            }
        }

        /// <summary>
        /// Check if all 4 corners (100x100 each) are completely black.
        /// </summary>
        private async Task<bool> AreAllCornersBlack(string videoPath, int frameNum)
        {
            try
            {
                var tempDir = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString());
                Directory.CreateDirectory(tempDir);

                try
                {
                    // Extract single frame and analyze corners
                    var frameArgs = $"-i \"{videoPath}\" -vf \"select=eq(n\\,{frameNum})\" " +
                        $"-vframes 1 \"{tempDir}/frame.png\"";

                    var frameProcess = new Process
                    {
                        StartInfo = new ProcessStartInfo
                        {
                            FileName = "ffmpeg",
                            Arguments = frameArgs,
                            UseShellExecute = false,
                            RedirectStandardOutput = true,
                            RedirectStandardError = true,
                            CreateNoWindow = true
                        }
                    };

                    frameProcess.Start();
                    await frameProcess.WaitForExitAsync();

                    var framePath = Path.Combine(tempDir, "frame.png");
                    if (!File.Exists(framePath)) return false;

                    // Analyze 4 corners using FFmpeg filters
                    var cornerArgs = $"-i \"{framePath}\" " +
                        $"-vf \"split=4[tl][tr][bl][br]; " +
                        $"[tl]crop=100:100:0:0,blackdetect=d=0:pic_th=0.01:pix_th=0.1[tl_out]; " +
                        $"[tr]crop=100:100:iw-100:0,blackdetect=d=0:pic_th=0.01:pix_th=0.1[tr_out]; " +
                        $"[bl]crop=100:100:0:ih-100,blackdetect=d=0:pic_th=0.01:pix_th=0.1[bl_out]; " +
                        $"[br]crop=100:100:iw-100:ih-100,blackdetect=d=0:pic_th=0.01:pix_th=0.1[br_out]\" " +
                        $"-f null -";

                    var cornerProcess = new Process
                    {
                        StartInfo = new ProcessStartInfo
                        {
                            FileName = "ffmpeg",
                            Arguments = cornerArgs,
                            UseShellExecute = false,
                            RedirectStandardOutput = true,
                            RedirectStandardError = true,
                            CreateNoWindow = true
                        }
                    };

                    cornerProcess.Start();
                    var errorOutput = await cornerProcess.StandardError.ReadToEndAsync();
                    await cornerProcess.WaitForExitAsync();

                    // Count blackdetect messages (one per black corner)
                    int blackCorners = System.Text.RegularExpressions.Regex.Matches(errorOutput, @"blackdetect.*black_start").Count;
                    
                    return blackCorners >= 4; // All corners are black
                }
                finally
                {
                    if (Directory.Exists(tempDir))
                    {
                        try
                        {
                            Directory.Delete(tempDir, true);
                        }
                        catch { /* Ignore cleanup errors */ }
                    }
                }
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Error checking corners for frame {FrameNum}", frameNum);
                return false;
            }
        }

        /// <summary>
        /// Get overall brightness of a specific frame.
        /// </summary>
        private async Task<double> GetOverallBrightness(string videoPath, int frameNum)
        {
            try
            {
                // Use FFmpeg to get average luminance of the frame
                var brightnessArgs = $"-i \"{videoPath}\" -vf \"select=eq(n\\,{frameNum}),signalstats\" " +
                    $"-vframes 1 -f null -";

                var brightnessProcess = new Process
                {
                    StartInfo = new ProcessStartInfo
                    {
                        FileName = "ffmpeg",
                        Arguments = brightnessArgs,
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true
                    }
                };

                brightnessProcess.Start();
                var errorOutput = await brightnessProcess.StandardError.ReadToEndAsync();
                await brightnessProcess.WaitForExitAsync();

                // Parse signalstats output for YAVG (average luminance)
                var match = System.Text.RegularExpressions.Regex.Match(errorOutput, @"YAVG:(\d+(?:\.\d+)?)");
                if (match.Success && double.TryParse(match.Groups[1].Value, out double brightness))
                {
                    return brightness;
                }

                return 255.0; // Default to bright if can't parse
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Error getting brightness for frame {FrameNum}", frameNum);
                return 255.0; // Default to bright on error
            }
        }

        /// <summary>
        /// Create photofinish-style composite image of credits by extracting horizontal scanlines.
        /// Uses 100th line from bottom and scans from credits start until end of movie.
        /// </summary>
        private async Task<string> CreatePhotofinishCreditsComposite(string videoPath)
        {
            try
            {
                _logger.LogDebug("Creating photofinish credits composite for {VideoPath}", videoPath);

                // Detect precise credits start time
                var creditsStartTime = await DetectCreditsStartTime(videoPath);
                if (creditsStartTime == null)
                {
                    _logger.LogWarning("Could not detect credits start time");
                    return null;
                }

                // Get total video duration
                var infoProcess = new Process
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

                infoProcess.Start();
                var durationStr = await infoProcess.StandardOutput.ReadToEndAsync();
                await infoProcess.WaitForExitAsync();

                if (!double.TryParse(durationStr.Trim(), out double totalDuration))
                {
                    _logger.LogWarning("Could not get video duration");
                    return null;
                }

                var outputPath = Path.Combine(Path.GetTempPath(), $"credits_composite_{Guid.NewGuid()}.jpg");
                var tempVideoPath = Path.Combine(Path.GetTempPath(), $"credits_temp_{Guid.NewGuid()}.mp4");

                // Calculate how long to scan (from credits start to end of movie)
                double creditsDuration = totalDuration - creditsStartTime.Value;
                
                _logger.LogDebug("Scanning credits from {StartTime:F1}min to end ({Duration:F1}min total)", 
                    creditsStartTime.Value / 60, creditsDuration / 60);

                // Use EVERY frame for maximum text coverage - no frame rate reduction
                // Get original video frame rate to maintain all frames
                var fpsProcess = new Process
                {
                    StartInfo = new ProcessStartInfo
                    {
                        FileName = "ffprobe",
                        Arguments = $"-v quiet -show_entries stream=r_frame_rate -select_streams v:0 -of default=noprint_wrappers=1:nokey=1 \"{videoPath}\"",
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        CreateNoWindow = true
                    }
                };

                fpsProcess.Start();
                var fpsOutput = await fpsProcess.StandardOutput.ReadToEndAsync();
                await fpsProcess.WaitForExitAsync();

                // Parse original FPS (e.g., "30000/1001" or "30")
                double originalFps = 30.0; // Default fallback
                var fpsParts = fpsOutput.Trim().Split('/');
                if (fpsParts.Length == 2 && 
                    double.TryParse(fpsParts[0], out double num) && 
                    double.TryParse(fpsParts[1], out double den) && den > 0)
                {
                    originalFps = num / den;
                }
                else if (fpsParts.Length == 1 && double.TryParse(fpsParts[0], out double fps))
                {
                    originalFps = fps;
                }

                var estimatedFrames = (int)(creditsDuration * originalFps);
                _logger.LogDebug("Using EVERY frame sampling: {OriginalFps:F2}fps for {CreditsDuration:F1}min credits = ~{EstimatedFrames:N0} scanlines", 
                    originalFps, creditsDuration / 60, estimatedFrames);

                try
                {
                    // Step 1: Create intermediate video with cropped scanlines (keeping all frames)
                    var videoArgs = $"-ss {creditsStartTime:F2} -i \"{videoPath}\" " +
                        $"-t {creditsDuration:F2} " + // Scan until end of movie
                        $"-vf \"crop=720:5:0:375\" " + // Extract 5-pixel height scanline at y=375 (105px from bottom for 480p video)
                        $"-c:v libx264 -preset fast -crf 18 " + // High quality H.264 encoding
                        $"-an " + // No audio
                        $"-y \"{tempVideoPath}\""; // Overwrite output file

                    var videoProcess = new Process
                    {
                        StartInfo = new ProcessStartInfo
                        {
                            FileName = "ffmpeg",
                            Arguments = videoArgs,
                            UseShellExecute = false,
                            RedirectStandardOutput = true,
                            RedirectStandardError = true,
                            CreateNoWindow = true
                        }
                    };

                    _logger.LogDebug("Creating intermediate video: ffmpeg {Args}", videoArgs);
                    videoProcess.Start();
                    var videoStderr = await videoProcess.StandardError.ReadToEndAsync();
                    await videoProcess.WaitForExitAsync();

                    if (!File.Exists(tempVideoPath))
                    {
                        _logger.LogWarning("Failed to create intermediate video. FFmpeg error: {Error}", videoStderr);
                        return null;
                    }

                    // Step 2: Extract all frames and stack them vertically to create photofinish composite
                    var extractArgs = $"-i \"{tempVideoPath}\" " +
                        $"-vf \"tile=1x{estimatedFrames}:nb_frames={estimatedFrames}:padding=0\" " + // Stack all frames vertically
                        $"-q:v 8 " + // JPEG quality 8 (good quality, lossy compression for text)
                        $"-y \"{outputPath}\""; // Overwrite output file

                    var extractProcess = new Process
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

                    _logger.LogDebug("Creating photofinish composite: ffmpeg {Args}", extractArgs);
                    extractProcess.Start();
                    var extractStderr = await extractProcess.StandardError.ReadToEndAsync();
                    await extractProcess.WaitForExitAsync();

                    // Cleanup intermediate video
                    try { File.Delete(tempVideoPath); } catch { }

                    if (File.Exists(outputPath))
                    {
                        var fileInfo = new FileInfo(outputPath);
                        
                        _logger.LogInformation("Created FULL-FRAME photofinish composite: {OutputPath} ({FileSize:N0} bytes, {Duration:F1}min of credits, ~{EstimatedScanlines:N0} scanlines at {OriginalFps:F2}fps - EVERY FRAME CAPTURED!)", 
                            outputPath, fileInfo.Length, creditsDuration / 60, estimatedFrames, originalFps);
                        return outputPath;
                    }
                    else
                    {
                        _logger.LogWarning("Failed to create photofinish composite. FFmpeg error: {Error}", extractStderr);
                        return null;
                    }
                }
                catch (Exception ex)
                {
                    // Cleanup on error
                    try { if (File.Exists(tempVideoPath)) File.Delete(tempVideoPath); } catch { }
                    throw;
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error creating photofinish credits composite");
                return null;
            }
        }

        /// <summary>
        /// Use OCR (PyTesseract) to extract text from the photofinish credits composite.
        /// Uses Python script for better OCR handling and error correction.
        /// </summary>
        private async Task<string> ExtractTextFromComposite(string compositeFile)
        {
            try
            {
                _logger.LogDebug("Extracting text from credits composite using Python OCR: {CompositeFile}", compositeFile);

                // Use Python script with pytesseract for better OCR results
                var process = new Process
                {
                    StartInfo = new ProcessStartInfo
                    {
                        FileName = "python",
                        Arguments = "-c \"import pytesseract; from PIL import Image; img = Image.open(r'" + compositeFile + "'); print(pytesseract.image_to_string(img, config='--oem 3 --psm 6'))\"",
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true,
                        EnvironmentVariables = { ["PATH"] = Environment.GetEnvironmentVariable("PATH") + ";C:\\Program Files\\Tesseract-OCR" }
                    }
                };

                process.Start();
                var output = await process.StandardOutput.ReadToEndAsync();
                var error = await process.StandardError.ReadToEndAsync();
                await process.WaitForExitAsync();

                if (!string.IsNullOrWhiteSpace(output))
                {
                    _logger.LogInformation("Extracted {TextLength} characters from credits composite using Python OCR", output.Length);
                    return output;
                }
                else
                {
                    _logger.LogWarning("No text extracted from credits composite. Error: {Error}", error);
                    return string.Empty;
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error extracting text from composite {CompositeFile}", compositeFile);
                return string.Empty;
            }
        }

        /// <summary>
        /// Parse credits text to identify cast members, directors, etc.
        /// Enhanced for photofinish composite format.
        /// </summary>
        private CreditsInfo ParseCreditsText(string creditsText)
        {
            var info = new CreditsInfo();
            var lines = creditsText.Split('\n', StringSplitOptions.RemoveEmptyEntries);

            var currentSection = "";
            
            // Enhanced name patterns for better recognition
            var namePatterns = new[]
            {
                @"^[A-Z][A-Z\s]{2,30}$", // ALL CAPS names (common in credits)
                @"^[A-Z][a-z]+\s+[A-Z][a-z]+.*$", // Standard name format
                @"^[A-Z]\.\s*[A-Z][a-z]+.*$", // First initial + last name
            };
            
            foreach (var line in lines)
            {
                var trimmed = line.Trim();
                if (string.IsNullOrEmpty(trimmed) || trimmed.Length < 3) continue;

                // Clean up OCR artifacts
                trimmed = Regex.Replace(trimmed, @"[^\w\s\.]", " "); // Remove special chars except dots
                trimmed = Regex.Replace(trimmed, @"\s+", " "); // Normalize whitespace
                trimmed = trimmed.Trim();

                if (string.IsNullOrEmpty(trimmed)) continue;

                // Identify sections (case insensitive)
                var upperLine = trimmed.ToUpper();
                if (upperLine.Contains("DIRECT") && (upperLine.Contains("BY") || upperLine.Contains("ED")))
                {
                    currentSection = "director";
                    // Try to extract name from same line
                    var nameMatch = Regex.Match(trimmed, @"(?:DIRECTED?\s+BY\s+)?([A-Z][A-Z\s]{3,25})", RegexOptions.IgnoreCase);
                    if (nameMatch.Success)
                    {
                        var name = nameMatch.Groups[1].Value.Trim();
                        if (IsValidName(name))
                            info.Directors.Add(name);
                    }
                    continue;
                }
                else if (upperLine.Contains("STARRING") || upperLine.Contains("CAST"))
                {
                    currentSection = "cast";
                    continue;
                }
                else if (upperLine.Contains("PRODUCED") || upperLine.Contains("PRODUCER"))
                {
                    currentSection = "producer";
                    // Try to extract name from same line
                    var nameMatch = Regex.Match(trimmed, @"(?:PRODUCED?\s+BY\s+)?([A-Z][A-Z\s]{3,25})", RegexOptions.IgnoreCase);
                    if (nameMatch.Success)
                    {
                        var name = nameMatch.Groups[1].Value.Trim();
                        if (IsValidName(name))
                            info.Producers.Add(name);
                    }
                    continue;
                }
                else if (upperLine.Contains("WRITTEN") || upperLine.Contains("SCREENPLAY") || upperLine.Contains("WRITER"))
                {
                    currentSection = "writer";
                    continue;
                }

                // Extract names based on current section and patterns
                foreach (var pattern in namePatterns)
                {
                    if (Regex.IsMatch(trimmed, pattern) && IsValidName(trimmed))
                    {
                        switch (currentSection)
                        {
                            case "director":
                                if (!info.Directors.Contains(trimmed))
                                    info.Directors.Add(trimmed);
                                break;
                            case "cast":
                                if (!info.Cast.Contains(trimmed))
                                    info.Cast.Add(trimmed);
                                break;
                            case "producer":
                                if (!info.Producers.Contains(trimmed))
                                    info.Producers.Add(trimmed);
                                break;
                            case "writer":
                                if (!info.Writers.Contains(trimmed))
                                    info.Writers.Add(trimmed);
                                break;
                        }
                        break; // Only match first pattern
                    }
                }
            }

            // Limit results to most likely candidates
            info.Directors = info.Directors.Take(3).ToList();
            info.Cast = info.Cast.Take(10).ToList();
            info.Producers = info.Producers.Take(5).ToList();
            info.Writers = info.Writers.Take(3).ToList();

            _logger.LogDebug("Parsed credits: {DirectorCount} directors, {CastCount} cast, {ProducerCount} producers", 
                info.Directors.Count, info.Cast.Count, info.Producers.Count);

            return info;
        }

        /// <summary>
        /// Validate if a string looks like a real person's name.
        /// </summary>
        private bool IsValidName(string name)
        {
            if (string.IsNullOrWhiteSpace(name) || name.Length < 3 || name.Length > 30)
                return false;

            // Filter out common non-name patterns
            var invalidPatterns = new[]
            {
                @"^\d+$", // Only numbers
                @"^[^A-Za-z]*$", // No letters
                @"\b(THE|AND|FOR|WITH|BY)\b", // Common prepositions
                @"\b(MUSIC|SOUND|EDITING|EFFECTS|DESIGN)\b", // Technical terms
            };

            foreach (var pattern in invalidPatterns)
            {
                if (Regex.IsMatch(name, pattern, RegexOptions.IgnoreCase))
                    return false;
            }

            // Must contain at least one letter
            if (!Regex.IsMatch(name, @"[A-Za-z]"))
                return false;

            // Prefer names with multiple words (first + last name)
            var words = name.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            return words.Length >= 1 && words.Length <= 4; // 1-4 words is reasonable for a name
        }

        /// <summary>
        /// Search TMDB using extracted credits information.
        /// </summary>
        private async Task<CreditsIdentificationResult> SearchTMDBWithCredits(CreditsInfo creditsInfo)
        {
            try
            {
                // Try searching with different combinations of cast/crew
                var searchQueries = new List<string>();

                // Search with director + main cast
                if (creditsInfo.Directors.Any() && creditsInfo.Cast.Any())
                {
                    var director = creditsInfo.Directors.First();
                    var mainActor = creditsInfo.Cast.First();
                    searchQueries.Add($"{director} {mainActor}");
                }

                // Search with top cast members
                if (creditsInfo.Cast.Count >= 2)
                {
                    searchQueries.Add($"{creditsInfo.Cast[0]} {creditsInfo.Cast[1]}");
                }

                // Search with director only
                if (creditsInfo.Directors.Any())
                {
                    searchQueries.Add(creditsInfo.Directors.First());
                }

                foreach (var query in searchQueries)
                {
                    var url = $"{TMDB_BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={Uri.EscapeDataString(query)}";
                    var response = await _httpClient.GetStringAsync(url);
                    var searchResult = JsonSerializer.Deserialize<TMDBSearchResponse>(response);

                    if (searchResult?.results?.Any() == true)
                    {
                        // Find the best match by comparing credits
                        foreach (var movie in searchResult.results.Take(5)) // Check top 5 results
                        {
                            var movieCredits = await GetMovieCredits(movie.id);
                            var similarity = CalculateCreditssimilarity(creditsInfo, movieCredits);

                            if (similarity > 0.6) // 60% similarity threshold
                            {
                                _logger.LogInformation("Found match: {Title} ({Year}) - {Similarity}% similarity", 
                                    movie.title, movie.release_date?.Substring(0, 4), similarity * 100);

                                return new CreditsIdentificationResult
                                {
                                    Title = movie.title,
                                    Year = int.TryParse(movie.release_date?.Substring(0, 4), out int year) ? year : null,
                                    TmdbId = movie.id.ToString(),
                                    Confidence = similarity,
                                    MatchedCredits = creditsInfo
                                };
                            }
                        }
                    }
                }

                return null;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error searching TMDB with credits");
                return null;
            }
        }

        /// <summary>
        /// Get detailed credits for a specific movie from TMDB.
        /// </summary>
        private async Task<CreditsInfo> GetMovieCredits(int movieId)
        {
            try
            {
                var url = $"{TMDB_BASE_URL}/movie/{movieId}/credits?api_key={TMDB_API_KEY}";
                var response = await _httpClient.GetStringAsync(url);
                var credits = JsonSerializer.Deserialize<TMDBCreditsResponse>(response);

                var creditsInfo = new CreditsInfo();

                // Extract cast
                if (credits.cast != null)
                {
                    creditsInfo.Cast.AddRange(credits.cast.Take(10).Select(c => c.name));
                }

                // Extract crew
                if (credits.crew != null)
                {
                    creditsInfo.Directors.AddRange(
                        credits.crew.Where(c => c.job == "Director").Select(c => c.name));
                    creditsInfo.Producers.AddRange(
                        credits.crew.Where(c => c.job == "Producer").Select(c => c.name));
                    creditsInfo.Writers.AddRange(
                        credits.crew.Where(c => c.job == "Writer" || c.job == "Screenplay").Select(c => c.name));
                }

                return creditsInfo;
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error getting movie credits from TMDB");
                return new CreditsInfo();
            }
        }

        /// <summary>
        /// Calculate similarity between extracted credits and TMDB credits.
        /// </summary>
        private double CalculateCreditsimilarity(CreditsInfo extracted, CreditsInfo tmdb)
        {
            double totalSimilarity = 0;
            int comparisons = 0;

            // Compare directors (high weight)
            if (extracted.Directors.Any() && tmdb.Directors.Any())
            {
                var directorMatch = extracted.Directors.Any(d => 
                    tmdb.Directors.Any(td => string.Equals(d, td, StringComparison.OrdinalIgnoreCase)));
                totalSimilarity += directorMatch ? 0.4 : 0;
                comparisons++;
            }

            // Compare cast (medium weight)
            if (extracted.Cast.Any() && tmdb.Cast.Any())
            {
                var matchingCast = extracted.Cast.Count(c => 
                    tmdb.Cast.Any(tc => string.Equals(c, tc, StringComparison.OrdinalIgnoreCase)));
                var castSimilarity = (double)matchingCast / Math.Max(extracted.Cast.Count, tmdb.Cast.Count);
                totalSimilarity += castSimilarity * 0.5;
                comparisons++;
            }

            // Compare producers (low weight)
            if (extracted.Producers.Any() && tmdb.Producers.Any())
            {
                var producerMatch = extracted.Producers.Any(p => 
                    tmdb.Producers.Any(tp => string.Equals(p, tp, StringComparison.OrdinalIgnoreCase)));
                totalSimilarity += producerMatch ? 0.1 : 0;
                comparisons++;
            }

            return comparisons > 0 ? totalSimilarity / comparisons : 0;
        }

        private void CleanupTempFiles(List<string> files)
        {
            foreach (var file in files)
            {
                CleanupTempFile(file);
            }
        }

        private void CleanupTempFile(string file)
        {
            try
            {
                if (File.Exists(file))
                {
                    File.Delete(file);
                    _logger.LogDebug("Deleted temp file: {File}", file);
                }
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "Error deleting temp file {File}", file);
            }
        }

        #region Helper Classes

        public class CreditsInfo
        {
            public List<string> Directors { get; set; } = new List<string>();
            public List<string> Cast { get; set; } = new List<string>();
            public List<string> Producers { get; set; } = new List<string>();
            public List<string> Writers { get; set; } = new List<string>();
        }

        public class CreditsIdentificationResult
        {
            public string Title { get; set; }
            public int? Year { get; set; }
            public string TmdbId { get; set; }
            public double Confidence { get; set; }
            public CreditsInfo MatchedCredits { get; set; }
        }

        // TMDB API Response classes
        public class TMDBSearchResponse
        {
            public List<TMDBMovie> results { get; set; }
        }

        public class TMDBMovie
        {
            public int id { get; set; }
            public string title { get; set; }
            public string release_date { get; set; }
        }

        public class TMDBCreditsResponse
        {
            public List<TMDBCastMember> cast { get; set; }
            public List<TMDBCrewMember> crew { get; set; }
        }

        public class TMDBCastMember
        {
            public string name { get; set; }
        }

        public class TMDBCrewMember
        {
            public string name { get; set; }
            public string job { get; set; }
        }

        #endregion
    }
}
