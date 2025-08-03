using System;
using System.Threading;
using System.Threading.Tasks;
using Jellyfin.Plugin.VideoFingerprinting.Services;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Tasks;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.VideoFingerprinting.ScheduledTasks
{
    /// <summary>
    /// Scheduled task for automatic video fingerprinting.
    /// </summary>
    public class FingerprintingTask : IScheduledTask
    {
        private readonly ILogger<FingerprintingTask> _logger;
        private readonly FingerprintingService _fingerprintingService;
        private readonly ILibraryManager _libraryManager;

        /// <summary>
        /// Initializes a new instance of the <see cref="FingerprintingTask"/> class.
        /// </summary>
        /// <param name="logger">Logger instance.</param>
        /// <param name="fingerprintingService">Fingerprinting service instance.</param>
        /// <param name="libraryManager">Library manager instance.</param>
        public FingerprintingTask(
            ILogger<FingerprintingTask> logger,
            FingerprintingService fingerprintingService,
            ILibraryManager libraryManager)
        {
            _logger = logger;
            _fingerprintingService = fingerprintingService;
            _libraryManager = libraryManager;
        }

        /// <inheritdoc />
        public string Name => "Video Fingerprinting";

        /// <inheritdoc />
        public string Description => "Automatically generates fingerprints for video files in your library";

        /// <inheritdoc />
        public string Category => "Media Library";

        /// <inheritdoc />
        public string Key => "VideoFingerprinting";

        /// <inheritdoc />
        public async Task ExecuteAsync(IProgress<double> progress, CancellationToken cancellationToken)
        {
            var config = Plugin.Instance?.Configuration;
            if (config == null || !config.EnableAutoFingerprinting)
            {
                _logger.LogInformation("Automatic fingerprinting is disabled");
                return;
            }

            _logger.LogInformation("Starting automatic video fingerprinting task");

            try
            {
                await _fingerprintingService.ScanLibraryAsync(cancellationToken);
                _logger.LogInformation("Automatic video fingerprinting task completed successfully");
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error during automatic video fingerprinting task");
                throw;
            }
        }

        /// <inheritdoc />
        public IEnumerable<TaskTriggerInfo> GetDefaultTriggers()
        {
            var config = Plugin.Instance?.Configuration;
            var intervalHours = config?.FingerprintingIntervalHours ?? 24;

            return new[]
            {
                new TaskTriggerInfo
                {
                    Type = TaskTriggerInfo.TriggerInterval,
                    IntervalTicks = TimeSpan.FromHours(intervalHours).Ticks
                }
            };
        }
    }
}
