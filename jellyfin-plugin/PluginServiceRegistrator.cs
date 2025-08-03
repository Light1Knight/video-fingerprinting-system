using Jellyfin.Plugin.VideoFingerprinting.Services;
using Jellyfin.Plugin.VideoFingerprinting.ScheduledTasks;
using MediaBrowser.Controller;
using MediaBrowser.Controller.Plugins;
using Microsoft.Extensions.DependencyInjection;

namespace Jellyfin.Plugin.VideoFingerprinting
{
    /// <summary>
    /// Plugin service registrator.
    /// </summary>
    public class PluginServiceRegistrator : IPluginServiceRegistrator
    {
        /// <inheritdoc />
        public void RegisterServices(IServiceCollection serviceCollection, IServerApplicationHost applicationHost)
        {
            serviceCollection.AddScoped<FingerprintingService>();
            serviceCollection.AddScoped<MetadataIdentificationService>();
            serviceCollection.AddScoped<FingerprintingTask>();
            serviceCollection.AddHttpClient();
        }
    }
}
