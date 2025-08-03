# 🎬 Video Fingerprinting System - Jellyfin Plugin

A comprehensive video fingerprinting system for Jellyfin that automatically identifies unknown videos using advanced computer vision and community database integration.

## 🌟 Features

### 🔍 4-Phase Automated Workflow
1. **Initial Library Scan** - Automatically scans all Jellyfin media libraries and creates fingerprints
2. **Cloud Database Verification** - Checks fingerprints against community database for instant matches
3. **Photofinish Verification** - Uses advanced credits analysis with 94.1% accuracy for unknown videos
4. **Rename Directory Processing** - Monitors designated folder for new videos requiring identification

### � Advanced Technology
- **Perceptual Video Fingerprinting** - Frame extraction every 30 seconds using FFmpeg
- **Photofinish Credits Analysis** - Revolutionary scanning technique capturing every frame of credits
- **AI-Powered OCR** - Python pytesseract integration for superior text extraction
- **TMDB Integration** - Automatic metadata retrieval and verification
- **Community Database** - Share and benefit from collective fingerprint database

### 🔧 Smart Features
- **90% Confidence Threshold** - Ensures accurate identifications
- **Automatic File Organization** - Moves correctly identified videos to proper Jellyfin folders
- **Background Processing** - Non-blocking operation that doesn't interfere with Jellyfin
- **Comprehensive Logging** - Detailed operation logs for troubleshooting
- **Web Configuration** - Easy setup through Jellyfin admin interface

## � Installation

### Prerequisites
- Jellyfin 10.8+ server
- .NET 6.0 Runtime
- FFmpeg (for video processing)
- Python 3.8+ with pytesseract and PIL (for OCR)
- Tesseract OCR engine

### Quick Install

1. **Download the Plugin**
   ```bash
   # Download the latest release
   wget https://github.com/Light1Knight/video-fingerprinting-system/releases/latest/download/Jellyfin.Plugin.VideoFingerprinting.dll
   ```

2. **Install in Jellyfin**
   ```bash
   # Copy to Jellyfin plugins directory
   # Windows:
   copy Jellyfin.Plugin.VideoFingerprinting.dll "%ProgramData%\Jellyfin\Server\plugins\VideoFingerprinting\"
   
   # Linux:
   cp Jellyfin.Plugin.VideoFingerprinting.dll /var/lib/jellyfin/plugins/VideoFingerprinting/
   
   # Docker:
   cp Jellyfin.Plugin.VideoFingerprinting.dll /config/plugins/VideoFingerprinting/
   ```

3. **Restart Jellyfin Server**

4. **Configure Plugin**
   - Go to Jellyfin Admin Dashboard → Plugins → Video Fingerprinting
   - Set your TMDB API key
   - Configure rename directory path
   - Set confidence thresholds
   - Enable desired workflow phases

## 🔧 Configuration

### Required Settings
- **TMDB API Key** - Get free key from https://www.themoviedb.org/settings/api
- **Rename Directory** - Path where new videos are placed for identification
- **Cloud Database URL** - Community fingerprint database endpoint

### Optional Settings
- **Confidence Threshold** - Minimum confidence for automatic identification (default: 90%)
- **Scan Interval** - How often to check for new videos (default: 1 hour)
- **Enable Cloud Upload** - Share verified fingerprints with community (recommended)

## 🚀 Usage

### Automatic Mode
1. Plugin automatically scans existing library on first install
2. Creates fingerprints for all videos
3. Checks community database for matches
4. Processes unknown videos through photofinish verification
5. Monitors rename directory for new videos

### Manual Processing
1. Place video files in configured rename directory
2. Plugin detects new files automatically
3. Generates fingerprint and attempts identification
4. Moves correctly identified videos to appropriate Jellyfin folders
5. Updates metadata with accurate information

## 📊 Performance

- **Photofinish Accuracy**: 94.1% confidence rate
- **Processing Speed**: ~30 seconds per video (depending on length)
- **Database Efficiency**: SQLite with indexed fingerprint storage
- **Memory Usage**: Minimal background impact on Jellyfin

## 🔬 How It Works

### Photofinish Technology
Revolutionary credits scanning that extracts horizontal scanlines from every frame during credits sequence, creating a composite image that captures all text with maximum coverage.

### Perceptual Fingerprinting
Uses 8x8 grayscale average hash of frames extracted every 30 seconds, combined with XOR operations to create unique video signatures resistant to compression and quality changes.

### Community Database
Shared database of verified fingerprints allows instant identification of popular content while contributing back verified matches.

## 🐛 Troubleshooting

### Common Issues

**Plugin Not Loading**
- Ensure .NET 6.0 runtime is installed
- Check Jellyfin logs for dependency errors
- Verify plugin DLL is in correct directory

**OCR Not Working**
- Install Python with pytesseract and PIL packages
- Ensure Tesseract OCR is in system PATH
- Check Python path in plugin logs

**No Matches Found**
- Verify TMDB API key is valid
- Check internet connectivity
- Review confidence threshold settings

**Performance Issues**
- Adjust scan interval in configuration
- Monitor system resources during processing
- Consider dedicated processing times

## 📝 Development

### Building from Source
```bash
git clone https://github.com/Light1Knight/video-fingerprinting-system.git
cd video-fingerprinting-system
git checkout jellyfin-plugin-release
cd jellyfin-plugin
dotnet build -c Release
```

### Contributing
1. Fork the repository
2. Create feature branch
3. Make changes
4. Test thoroughly
5. Submit pull request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## � Acknowledgments

- Jellyfin team for the excellent media server platform
- TMDB for comprehensive movie database API
- Community contributors for fingerprint database
- FFmpeg project for video processing capabilities

## 📞 Support

- **Issues**: https://github.com/Light1Knight/video-fingerprinting-system/issues
- **Discussions**: https://github.com/Light1Knight/video-fingerprinting-system/discussions
- **Documentation**: See docs/ folder for detailed guides

---

**⭐ Star this repository if you find it useful!**

Made with ❤️ for the Jellyfin community

# Batch process directory
python smart_integration.py "videos/" --batch --no-store
```

## 🔍 Duplicate Detection Types

- **Sequential Match**: Episodes found in correct order within compilation
- **Fragmented Match**: Episodes found out of order within compilation  
- **Exact Match**: Identical fingerprints (100% confidence)
- **Name Match**: High filename similarity with verified metadata
- **Visual Match**: Similar segments but different names (unknown videos)

This system provides a complete solution for video fingerprinting, duplicate detection, and content management with both local processing and online database capabilities.
