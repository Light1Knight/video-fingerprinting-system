using System;
using System.ComponentModel.DataAnnotations;
using System.Net.Mime;
using System.Threading;
using System.Threading.Tasks;
using Jellyfin.Plugin.VideoFingerprinting.Services;
using MediaBrowser.Controller.Library;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.VideoFingerprinting.Api
{
    /// <summary>
    /// Video fingerprinting API controller.
    /// </summary>
    [ApiController]
    [Route("VideoFingerprinting")]
    [Produces(MediaTypeNames.Application.Json)]
    public class VideoFingerprintingController : ControllerBase
    {
        private readonly ILogger<VideoFingerprintingController> _logger;
        private readonly FingerprintingService _fingerprintingService;
        private readonly ILibraryManager _libraryManager;

        /// <summary>
        /// Initializes a new instance of the <see cref="VideoFingerprintingController"/> class.
        /// </summary>
        /// <param name="logger">Logger instance.</param>
        /// <param name="fingerprintingService">Fingerprinting service instance.</param>
        /// <param name="libraryManager">Library manager instance.</param>
        public VideoFingerprintingController(
            ILogger<VideoFingerprintingController> logger,
            FingerprintingService fingerprintingService,
            ILibraryManager libraryManager)
        {
            _logger = logger;
            _fingerprintingService = fingerprintingService;
            _libraryManager = libraryManager;
        }

        /// <summary>
        /// Starts a full library scan for fingerprinting.
        /// </summary>
        /// <returns>Task result.</returns>
        [HttpPost("StartFullScan")]
        [Authorize(Policy = "RequiresElevation")]
        [ProducesResponseType(StatusCodes.Status200OK)]
        [ProducesResponseType(StatusCodes.Status500InternalServerError)]
        public async Task<ActionResult> StartFullScan()
        {
            try
            {
                _logger.LogInformation("Full library scan requested via API");
                
                // Start the scan in the background
                _ = Task.Run(async () =>
                {
                    try
                    {
                        await _fingerprintingService.ScanLibraryAsync(CancellationToken.None);
                    }
                    catch (Exception ex)
                    {
                        _logger.LogError(ex, "Error during background library scan");
                    }
                });

                return Ok(new { message = "Full library scan started" });
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error starting full library scan");
                return StatusCode(500, new { error = "Failed to start library scan" });
            }
        }

        /// <summary>
        /// Gets fingerprinting statistics.
        /// </summary>
        /// <returns>Fingerprinting statistics.</returns>
        [HttpGet("Stats")]
        [Authorize]
        [ProducesResponseType(StatusCodes.Status200OK)]
        public ActionResult GetStats()
        {
            try
            {
                // Get library statistics
                var movieQuery = new InternalItemsQuery
                {
                    IncludeItemTypes = new[] { "Movie" },
                    IsVirtualItem = false,
                    Recursive = true
                };

                var episodeQuery = new InternalItemsQuery
                {
                    IncludeItemTypes = new[] { "Episode" },
                    IsVirtualItem = false,
                    Recursive = true
                };

                var movies = _libraryManager.GetItemList(movieQuery);
                var episodes = _libraryManager.GetItemList(episodeQuery);

                // Count fingerprinted items
                var fingerprintedMovies = movies.Count(m => !string.IsNullOrEmpty(m.GetProviderId("VideoFingerprint")));
                var fingerprintedEpisodes = episodes.Count(e => !string.IsNullOrEmpty(e.GetProviderId("VideoFingerprint")));

                var stats = new
                {
                    totalMovies = movies.Count,
                    totalEpisodes = episodes.Count,
                    fingerprintedMovies = fingerprintedMovies,
                    fingerprintedEpisodes = fingerprintedEpisodes,
                    totalFingerprinted = fingerprintedMovies + fingerprintedEpisodes,
                    completionPercentage = movies.Count + episodes.Count > 0 
                        ? Math.Round((double)(fingerprintedMovies + fingerprintedEpisodes) / (movies.Count + episodes.Count) * 100, 1)
                        : 0
                };

                return Ok(stats);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error getting fingerprinting statistics");
                return StatusCode(500, new { error = "Failed to get statistics" });
            }
        }

        /// <summary>
        /// Fingerprints a specific item by ID.
        /// </summary>
        /// <param name="itemId">The item ID to fingerprint.</param>
        /// <returns>Task result.</returns>
        [HttpPost("FingerprintItem/{itemId}")]
        [Authorize(Policy = "RequiresElevation")]
        [ProducesResponseType(StatusCodes.Status200OK)]
        [ProducesResponseType(StatusCodes.Status404NotFound)]
        [ProducesResponseType(StatusCodes.Status500InternalServerError)]
        public async Task<ActionResult> FingerprintItem([FromRoute, Required] Guid itemId)
        {
            try
            {
                var item = _libraryManager.GetItemById(itemId);
                if (item == null)
                {
                    return NotFound(new { error = "Item not found" });
                }

                _logger.LogInformation("Fingerprinting specific item requested: {ItemName}", item.Name);

                var fingerprint = await _fingerprintingService.GenerateFingerprintAsync(item, CancellationToken.None);
                
                if (fingerprint != null)
                {
                    return Ok(new 
                    { 
                        message = "Item fingerprinted successfully",
                        fingerprint = fingerprint.FingerprintCode,
                        title = fingerprint.Title
                    });
                }
                else
                {
                    return StatusCode(500, new { error = "Failed to generate fingerprint" });
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error fingerprinting item {ItemId}", itemId);
                return StatusCode(500, new { error = "Failed to fingerprint item" });
            }
        }

        /// <summary>
        /// Tests connection to the fingerprinting API.
        /// </summary>
        /// <returns>Connection test result.</returns>
        [HttpGet("TestConnection")]
        [Authorize]
        [ProducesResponseType(StatusCodes.Status200OK)]
        [ProducesResponseType(StatusCodes.Status500InternalServerError)]
        public async Task<ActionResult> TestConnection()
        {
            try
            {
                var config = Plugin.Instance?.Configuration;
                if (config == null || string.IsNullOrEmpty(config.ApiUrl))
                {
                    return Ok(new { connected = false, message = "API URL not configured" });
                }

                using var httpClient = new HttpClient();
                httpClient.Timeout = TimeSpan.FromSeconds(10);

                var response = await httpClient.GetAsync($"{config.ApiUrl.TrimEnd('/')}/health");
                
                if (response.IsSuccessStatusCode)
                {
                    return Ok(new { connected = true, message = "API connection successful" });
                }
                else
                {
                    return Ok(new { connected = false, message = $"API returned status: {response.StatusCode}" });
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error testing API connection");
                return Ok(new { connected = false, message = $"Connection failed: {ex.Message}" });
            }
        }
    }
}
