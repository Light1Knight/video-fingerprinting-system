@echo off
REM Build script for Jellyfin Video Fingerprinting Plugin

echo 🎬 Building Jellyfin Video Fingerprinting Plugin...

REM Check if dotnet is installed
dotnet --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ .NET SDK not found. Please install .NET 6.0 SDK or later.
    echo Download from: https://dotnet.microsoft.com/download
    pause
    exit /b 1
)

REM Clean previous builds
echo 🧹 Cleaning previous builds...
if exist bin rmdir /s /q bin
if exist obj rmdir /s /q obj

REM Restore dependencies
echo 📦 Restoring dependencies...
dotnet restore
if %errorlevel% neq 0 (
    echo ❌ Failed to restore dependencies
    pause
    exit /b 1
)

REM Build the plugin
echo 🔨 Building plugin...
dotnet build -c Release
if %errorlevel% neq 0 (
    echo ❌ Build failed. Check the error messages above.
    pause
    exit /b 1
)

echo ✅ Plugin built successfully!
echo 📍 Plugin DLL location: bin\Release\net6.0\Jellyfin.Plugin.VideoFingerprinting.dll
echo.
echo 📋 Installation Instructions:
echo 1. Copy the DLL to your Jellyfin plugins directory:
echo    Windows: %%ProgramData%%\Jellyfin\Server\plugins\VideoFingerprinting\
echo    Linux: /var/lib/jellyfin/plugins/VideoFingerprinting/
echo    Docker: /config/plugins/VideoFingerprinting/
echo.
echo 2. Copy the Python script to the same directory:
echo    copy Scripts\fingerprint_script.py [jellyfin-plugins]\VideoFingerprinting\
echo.
echo 3. Restart Jellyfin server
echo.
echo 4. Configure the plugin in Jellyfin Admin Dashboard → Plugins → Video Fingerprinting
echo.
pause
