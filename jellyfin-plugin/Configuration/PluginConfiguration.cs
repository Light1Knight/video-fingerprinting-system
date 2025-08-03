using MediaBrowser.Model.Plugins;

namespace Jellyfin.Plugin.VideoFingerprinting.Configuration
{
    /// <summary>
    /// Plugin configuration class for Video Fingerprinting.
    /// </summary>
    public class PluginConfiguration : BasePluginConfiguration
    {
        /// <summary>
        /// Gets or sets the fingerprint API URL.
        /// </summary>
        public string ApiUrl { get; set; } = "https://api.videofingerprinting.com";

        /// <summary>
        /// Gets or sets a value indicating whether to enable automatic fingerprinting.
        /// </summary>
        public bool EnableAutoFingerprinting { get; set; } = true;

        /// <summary>
        /// Gets or sets a value indicating whether to contribute to community database.
        /// </summary>
        public bool ContributeToCommunity { get; set; } = true;

        /// <summary>
        /// Gets or sets the maximum number of concurrent fingerprinting operations.
        /// </summary>
        public int MaxConcurrentFingerprints { get; set; } = 2;

        /// <summary>
        /// Gets or sets the fingerprinting interval in hours.
        /// </summary>
        public int FingerprintingIntervalHours { get; set; } = 24;

        /// <summary>
        /// Gets or sets a value indicating whether to fingerprint only new media.
        /// </summary>
        public bool FingerprintOnlyNewMedia { get; set; } = false;

        /// <summary>
        /// Gets or sets the API key for the fingerprinting service.
        /// </summary>
        public string ApiKey { get; set; } = string.Empty;

        /// <summary>
        /// Gets or sets a value indicating whether to enable detailed logging.
        /// </summary>
        public bool EnableDetailedLogging { get; set; } = false;

        /// <summary>
        /// Gets or sets the minimum file size in MB for fingerprinting.
        /// </summary>
        public int MinFileSizeMB { get; set; } = 100;

        /// <summary>
        /// Gets or sets a value indicating whether to enable metadata-based identification.
        /// </summary>
        public bool EnableMetadataIdentification { get; set; } = true;

        /// <summary>
        /// Gets or sets the minimum similarity threshold for metadata matches (0-100).
        /// </summary>
        public double MetadataSimilarityThreshold { get; set; } = 75.0;

        /// <summary>
        /// Gets or sets a value indicating whether to prefer metadata identification over visual fingerprinting when available.
        /// </summary>
        public bool PreferMetadataIdentification { get; set; } = true;
    }
}
