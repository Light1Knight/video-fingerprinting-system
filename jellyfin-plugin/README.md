# 🎬 Jellyfin Video Fingerprinting Plugin

A Jellyfin plugin that automatically generates visual fingerprints for your entire media library and contributes to a community database for better video identification.

## 🌟 Features

- **🔍 Automatic Fingerprinting**: Scans your entire Jellyfin library automatically
- **🤝 Community Database**: Contributes fingerprints to help all users
- **⚡ Background Processing**: Non-intrusive operation that doesn't affect playback
- **🎯 Smart Identification**: Identifies videos by visual content, not filenames
- **📊 Progress Tracking**: Monitor fingerprinting progress and statistics
- **⚙️ Configurable**: Customize scan intervals, concurrency, and preferences

## 🚀 Installation

### Method 1: From Jellyfin Plugin Repository (Recommended)

1. Open Jellyfin Admin Dashboard
2. Go to **Plugins** → **Catalog**
3. Search for "Video Fingerprinting"
4. Click **Install**
5. Restart Jellyfin server

### Method 2: Manual Installation

1. Download the latest release from [GitHub Releases](https://github.com/Light1Knight/video-fingerprinting-system/releases)
2. Extract the `Jellyfin.Plugin.VideoFingerprinting.dll` file
3. Copy to your Jellyfin plugins directory:
   - **Windows**: `%ProgramData%\Jellyfin\Server\plugins\VideoFingerprinting\`
   - **Linux**: `/var/lib/jellyfin/plugins/VideoFingerprinting/`
   - **Docker**: `/config/plugins/VideoFingerprinting/`
4. Restart Jellyfin server

### Method 3: Build from Source

```bash
# Clone the repository
git clone https://github.com/Light1Knight/video-fingerprinting-system.git
cd video-fingerprinting-system/jellyfin-plugin

# Build the plugin
dotnet build -c Release

# Copy to Jellyfin plugins directory
cp bin/Release/net6.0/Jellyfin.Plugin.VideoFingerprinting.dll /path/to/jellyfin/plugins/VideoFingerprinting/
```

## ⚙️ Configuration

1. Go to **Jellyfin Admin Dashboard** → **Plugins** → **Video Fingerprinting**
2. Configure the following settings:

### 🔗 API Configuration
- **Fingerprint API URL**: `https://api.videofingerprinting.com` (default community service)
- **API Key**: Optional for premium features

### ⚙️ Fingerprinting Settings
- **Enable Automatic Fingerprinting**: ✅ Recommended
- **Scan Interval**: How often to check for new media (default: 24 hours)
- **Only Fingerprint New Media**: Skip already processed files
- **Minimum File Size**: Skip small files (trailers/clips)

### 🚀 Performance Settings
- **Max Concurrent Operations**: Balance between speed and system load
- **Enable Detailed Logging**: For troubleshooting

### 🤝 Community Contribution
- **Contribute to Community Database**: ✅ Help build the shared database
- Only fingerprint data is shared (no personal information)

## 🎯 Usage

### Automatic Operation
Once configured, the plugin works automatically:
1. **Scans** for new media files periodically
2. **Generates** fingerprints in the background
3. **Contributes** to community database (if enabled)
4. **Stores** fingerprint metadata with your media

### Manual Actions
- **Test API Connection**: Verify your API settings
- **Start Full Library Scan**: Process entire library immediately
- **View Statistics**: Monitor progress and completion rates

### Scheduled Task
The plugin creates a scheduled task "Video Fingerprinting" that you can:
- View in **Dashboard** → **Scheduled Tasks**
- Run manually or modify the schedule
- Monitor execution logs

## 📊 How It Works

### Fingerprint Generation
1. **Video Analysis**: Divides videos into 10-minute segments
2. **Grid Processing**: Analyzes 4x6 grid (24 segments) per time segment
3. **Brightness Mapping**: Converts visual data to alphanumeric codes
4. **Unique ID**: Creates distinctive fingerprint for each video

### Community Database
1. **Local Processing**: Fingerprints generated on your server
2. **Anonymous Sharing**: Only fingerprint codes shared (no file paths/personal data)
3. **Collective Benefit**: Everyone benefits from the growing database
4. **Privacy First**: No copyrighted content uploaded, just identification data

### Integration with Jellyfin
- **Metadata Storage**: Fingerprints stored as provider IDs
- **Background Operation**: Doesn't interfere with normal Jellyfin use
- **Library Aware**: Integrates with Jellyfin's library management
- **User-Friendly**: Simple configuration through Jellyfin's admin interface

## 🔧 Requirements

### System Requirements
- **Jellyfin**: Version 10.8.0 or later
- **Python**: 3.7+ with OpenCV and NumPy
- **Storage**: Minimal (fingerprints are ~4KB each)
- **CPU**: Background processing, configurable intensity

### Python Dependencies
```bash
pip install opencv-python numpy
```

The plugin will attempt to install dependencies automatically, but manual installation may be required on some systems.

## 📈 Benefits

### For Individual Users
- **🎯 Better Organization**: Identify videos with poor filenames
- **🔍 Duplicate Detection**: Find duplicate files across your library
- **📚 Library Management**: Organize massive collections efficiently
- **🤖 Automation**: Set-and-forget operation

### For the Community
- **📊 Shared Knowledge**: Contribute to collective video database
- **🌍 Global Benefit**: Help users worldwide organize their libraries
- **🔄 Improved Accuracy**: More data = better identification
- **🚀 Innovation**: Enable new video management applications

## 🛡️ Privacy & Legal

### What's Shared
- ✅ Video fingerprint codes (anonymous identifiers)
- ✅ Video titles (for matching purposes)
- ✅ Basic metadata (duration, resolution)

### What's NOT Shared
- ❌ File paths or directory structures
- ❌ Personal information
- ❌ Copyrighted video content
- ❌ Your server details or IP address

### Legal Compliance
- **Fair Use**: Fingerprinting for personal organization
- **Privacy**: No personal data collection
- **DMCA**: Compliant takedown procedures
- **GDPR**: Privacy-by-design architecture

## 🐛 Troubleshooting

### Common Issues

#### Plugin Not Loading
- Ensure Jellyfin is restarted after installation
- Check logs in **Dashboard** → **Logs** for errors
- Verify .NET 6.0 compatibility

#### Python Errors
```bash
# Install Python dependencies manually
pip install opencv-python numpy

# Verify Python installation
python --version
python -c "import cv2, numpy; print('Dependencies OK')"
```

#### API Connection Issues
- Test connection in plugin configuration
- Check firewall settings
- Verify API URL is correct

#### Performance Issues
- Reduce concurrent operations in settings
- Increase scan interval
- Enable "Only New Media" option

### Debug Mode
Enable detailed logging in plugin settings to get more information about:
- Fingerprint generation process
- API communication
- Error details and stack traces

## 📞 Support

### Community Support
- **GitHub Issues**: [Report bugs and feature requests](https://github.com/Light1Knight/video-fingerprinting-system/issues)
- **Discord**: Join our community server for help and discussion
- **Reddit**: r/jellyfin and r/selfhosted communities

### Documentation
- **API Documentation**: Available at your API endpoint `/docs`
- **Plugin Logs**: Check Jellyfin's log files for detailed information
- **FAQ**: Common questions answered in GitHub wiki

## 🤝 Contributing

We welcome contributions to improve the plugin:

1. **Fork** the repository
2. **Create** a feature branch
3. **Make** your changes
4. **Test** thoroughly
5. **Submit** a pull request

### Development Setup
```bash
git clone https://github.com/Light1Knight/video-fingerprinting-system.git
cd video-fingerprinting-system/jellyfin-plugin
dotnet build
```

## 📜 License

This plugin is licensed under the MIT License. See [LICENSE](../LICENSE) for details.

## 🙏 Acknowledgments

- **Jellyfin Team**: For the amazing media server platform
- **OpenCV Community**: For computer vision tools
- **Contributors**: Everyone who helps build the community database

---

**🎬 Start organizing your media library intelligently today!**
