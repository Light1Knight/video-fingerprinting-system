#!/bin/bash

echo "🚀 Video Fingerprinting System - Cloudflare Deployment"
echo "====================================================="
echo

echo "Checking prerequisites..."
if ! command -v node &> /dev/null; then
    echo "❌ Node.js not found. Please install from https://nodejs.org/"
    echo
    echo "After installing Node.js, run this script again."
    exit 1
fi

echo "✅ Node.js found"
node --version

echo
echo "Installing Wrangler CLI..."
npm install -g wrangler
if [ $? -ne 0 ]; then
    echo "❌ Failed to install Wrangler"
    exit 1
fi

echo
echo "✅ Wrangler installed successfully"
echo
echo "Next steps:"
echo "1. Run: wrangler login"
echo "2. Run: wrangler d1 create video-fingerprints"
echo "3. Update the database ID in wrangler.toml"
echo "4. Run: wrangler d1 execute video-fingerprints --file=schema.sql"
echo "5. Run: wrangler deploy"
echo
echo "See DEPLOYMENT_GUIDE.md for detailed instructions"
echo
