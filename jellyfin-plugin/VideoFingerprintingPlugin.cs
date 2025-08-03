using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using Jellyfin.Plugin.VideoFingerprinting.Services;
using MediaBrowser.Common.Configuration;
using MediaBrowser.Common.Plugins;
using MediaBrowser.Controller.Library;
using MediaBrowser.Model.Plugins;
using MediaBrowser.Model.Serialization;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace Jellyfin.Plugin.VideoFingerprinting
{
    /// <summary>
    /// Main plugin class for Video Fingerprinting and Identification System.
    /// Provides computer vision-based movie identification using end credits analysis.
    /// </summary>
    public class VideoFingerprintingPlugin : BasePlugin<PluginConfiguration>, IHasWebPages
    {
        private readonly ILogger<VideoFingerprintingPlugin> _logger;
        
        /// <summary>
        /// Initializes a new instance of the <see cref="VideoFingerprintingPlugin"/> class.
        /// </summary>
        /// <param name="applicationPaths">Instance of the <see cref="IApplicationPaths"/> interface.</param>
        /// <param name="xmlSerializer">Instance of the <see cref="IXmlSerializer"/> interface.</param>
        /// <param name="logger">Instance of the <see cref="ILogger{VideoFingerprintingPlugin}"/> interface.</param>
        public VideoFingerprintingPlugin(
            IApplicationPaths applicationPaths,
            IXmlSerializer xmlSerializer,
            ILogger<VideoFingerprintingPlugin> logger)
            : base(applicationPaths, xmlSerializer)
        {
            _logger = logger;
            Instance = this;
        }

        /// <inheritdoc />
        public override string Name => "Video Fingerprinting & Identification";

        /// <inheritdoc />
        public override Guid Id => Guid.Parse("a4db6c7e-8b5a-4f2d-9c3e-1a7b8d9e2f5c");

        /// <inheritdoc />
        public override string Description => "Advanced video identification system using computer vision and credits analysis. " +
            "Automatically identifies movies by reading end credits, creates perceptual fingerprints, " +
            "and maintains a cloud database for duplicate detection and metadata correction.";

        /// <summary>
        /// Gets the current plugin instance.
        /// </summary>
        public static VideoFingerprintingPlugin Instance { get; private set; }

        /// <inheritdoc />
        public IEnumerable<PluginPageInfo> GetPages()
        {
            return new[]
            {
                new PluginPageInfo
                {
                    Name = this.Name,
                    EmbeddedResourcePath = GetType().Namespace + ".Configuration.configPage.html"
                },
                new PluginPageInfo
                {
                    Name = "Fingerprint Database",
                    EmbeddedResourcePath = GetType().Namespace + ".Configuration.databasePage.html"
                },
                new PluginPageInfo
                {
                    Name = "Cloud Sync Status",
                    EmbeddedResourcePath = GetType().Namespace + ".Configuration.cloudPage.html"
                }
            };
        }
    }

    /// <summary>
    /// Plugin configuration class.
    /// </summary>
    public class PluginConfiguration : BasePluginConfiguration
    {
        /// <summary>
        /// Gets or sets a value indicating whether the plugin is enabled.
        /// </summary>
        public bool IsEnabled { get; set; } = true;

        /// <summary>
        /// Gets or sets the cloud API base URL.
        /// </summary>
        public string CloudApiBaseUrl { get; set; } = "https://video-fingerprint-api.example.com/api/v1";

        /// <summary>
        /// Gets or sets the cloud API key.
        /// </summary>
        public string CloudApiKey { get; set; } = "";

        /// <summary>
        /// Gets or sets the rename directory path.
        /// </summary>
        public string RenameDirectoryPath { get; set; } = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.CommonVideos), "JellyfinRename");

        /// <summary>
        /// Gets or sets the verification confidence threshold (0.0 to 1.0).
        /// </summary>
        public double VerificationThreshold { get; set; } = 0.9;

        /// <summary>
        /// Gets or sets the upload confidence threshold (0.0 to 1.0).
        /// </summary>
        public double UploadThreshold { get; set; } = 0.9;

        /// <summary>
        /// Gets or sets a value indicating whether to perform initial library scan on startup.
        /// </summary>
        public bool PerformInitialScan { get; set; } = true;

        /// <summary>
        /// Gets or sets the scan interval in hours for rename directory monitoring.
        /// </summary>
        public int RenameDirectoryScanInterval { get; set; } = 1;

        /// <summary>
        /// Gets or sets a value indicating whether to enable automatic cloud sync.
        /// </summary>
        public bool EnableCloudSync { get; set; } = true;

        /// <summary>
        /// Gets or sets a value indicating whether to enable photofinish credits analysis.
        /// </summary>
        public bool EnableCreditsAnalysis { get; set; } = true;

        /// <summary>
        /// Gets or sets the maximum number of concurrent fingerprint operations.
        /// </summary>
        public int MaxConcurrentOperations { get; set; } = 2;

        /// <summary>
        /// Gets or sets a value indicating whether to log detailed debug information.
        /// </summary>
        public bool EnableDebugLogging { get; set; } = false;
    }

    /// <summary>
    /// Background service for handling video fingerprinting operations.
    /// </summary>
    public class VideoFingerprintingBackgroundService : BackgroundService
    {
        private readonly ILogger<VideoFingerprintingBackgroundService> _logger;
        private readonly VideoFingerprintingOrchestrator _orchestrator;
        private readonly PluginConfiguration _config;
        private readonly Timer _renameDirectoryTimer;

        public VideoFingerprintingBackgroundService(
            ILogger<VideoFingerprintingBackgroundService> logger,
            VideoFingerprintingOrchestrator orchestrator)
        {
            _logger = logger;
            _orchestrator = orchestrator;
            _config = VideoFingerprintingPlugin.Instance?.Configuration ?? new PluginConfiguration();

            // Set up timer for rename directory monitoring
            _renameDirectoryTimer = new Timer(
                ProcessRenameDirectory,
                null,
                TimeSpan.FromMinutes(5), // Initial delay
                TimeSpan.FromHours(_config.RenameDirectoryScanInterval)
            );
        }

        protected override async Task ExecuteAsync(CancellationToken stoppingToken)
        {
            try
            {
                _logger.LogInformation("Video Fingerprinting Background Service started");

                if (!_config.IsEnabled)
                {
                    _logger.LogInformation("Video Fingerprinting is disabled in configuration");
                    return;
                }

                // Wait a bit for Jellyfin to fully start up
                await Task.Delay(TimeSpan.FromMinutes(2), stoppingToken);

                if (_config.PerformInitialScan)
                {
                    _logger.LogInformation("Starting initial library scan for video fingerprinting");
                    await _orchestrator.PerformInitialLibraryScan();
                    _logger.LogInformation("Initial library scan completed");
                }

                // Keep the service running
                while (!stoppingToken.IsCancellationRequested)
                {
                    await Task.Delay(TimeSpan.FromHours(1), stoppingToken);
                    
                    // Periodic maintenance tasks can go here
                    if (_config.EnableCloudSync)
                    {
                        // Could add periodic cloud sync checks
                    }
                }
            }
            catch (OperationCanceledException)
            {
                _logger.LogInformation("Video Fingerprinting Background Service is stopping");
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error in Video Fingerprinting Background Service");
            }
        }

        private async void ProcessRenameDirectory(object state)
        {
            try
            {
                if (_config.IsEnabled)
                {
                    _logger.LogDebug("Processing rename directory");
                    await _orchestrator.ProcessRenameDirectory();
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error processing rename directory");
            }
        }

        public override void Dispose()
        {
            _renameDirectoryTimer?.Dispose();
            base.Dispose();
        }
    }

    /// <summary>
    /// Dependency injection configuration for the plugin services.
    /// </summary>
    public static class ServiceCollectionExtensions
    {
        public static IServiceCollection AddVideoFingerprintingServices(this IServiceCollection services)
        {
            services.AddSingleton<VideoFingerprintService>();
            services.AddSingleton<CloudDatabaseService>();
            services.AddSingleton<MetadataIdentificationService>();
            services.AddSingleton<VideoFingerprintingOrchestrator>();
            services.AddHostedService<VideoFingerprintingBackgroundService>();

            return services;
        }
    }
}
