#!/bin/bash

# Build script for Jellyfin Video Fingerprinting Plugin

echo "🎬 Building Jellyfin Video Fingerprinting Plugin..."

# Check if dotnet is installed
if ! command -v dotnet &> /dev/null; then
    echo "❌ .NET SDK not found. Please install .NET 6.0 SDK or later."
    exit 1
fi

# Clean previous builds
echo "🧹 Cleaning previous builds..."
rm -rf bin/ obj/

# Restore dependencies
echo "📦 Restoring dependencies..."
dotnet restore

# Build the plugin
echo "🔨 Building plugin..."
dotnet build -c Release

if [ $? -eq 0 ]; then
    echo "✅ Plugin built successfully!"
    echo "📍 Plugin DLL location: bin/Release/net6.0/Jellyfin.Plugin.VideoFingerprinting.dll"
    echo ""
    echo "📋 Installation Instructions:"
    echo "1. Copy the DLL to your Jellyfin plugins directory:"
    echo "   Windows: %ProgramData%\\Jellyfin\\Server\\plugins\\VideoFingerprinting\\"
    echo "   Linux: /var/lib/jellyfin/plugins/VideoFingerprinting/"
    echo "   Docker: /config/plugins/VideoFingerprinting/"
    echo ""
    echo "2. Copy the Python script to the same directory:"
    echo "   cp Scripts/fingerprint_script.py [jellyfin-plugins]/VideoFingerprinting/"
    echo ""
    echo "3. Restart Jellyfin server"
    echo ""
    echo "4. Configure the plugin in Jellyfin Admin Dashboard → Plugins → Video Fingerprinting"
else
    echo "❌ Build failed. Check the error messages above."
    exit 1
fi
