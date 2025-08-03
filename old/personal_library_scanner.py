#!/usr/bin/env python3
"""
Personal Library Fingerprint Builder
Helps users build fingerprint database from their own legal content
"""
import argparse
import json
import os
from pathlib import Path
from video_fingerprinter import VideoFingerprinter
from smart_api_client import SmartFingerprintAPIClient

def scan_media_library(library_path, api_url="http://localhost:5000", recursive=True):
    """
    Scan user's personal media library and create fingerprints.
    
    Args:
        library_path (str): Path to user's media library
        api_url (str): API server URL
        recursive (bool): Scan subdirectories
    """
    print("📚 PERSONAL MEDIA LIBRARY SCANNER")
    print("=" * 50)
    print(f"📁 Scanning: {library_path}")
    print(f"🔗 API Server: {api_url}")
    print()
    
    fingerprinter = VideoFingerprinter()
    api_client = SmartFingerprintAPIClient(api_url)
    
    # Supported video formats
    supported_formats = {'.mp4', '.mkv', '.avi', '.mov', '.wmv', '.m4v', '.flv', '.webm'}
    
    # Find all video files
    video_files = []
    if recursive:
        for root, dirs, files in os.walk(library_path):
            for file in files:
                if Path(file).suffix.lower() in supported_formats:
                    video_files.append(os.path.join(root, file))
    else:
        for file in os.listdir(library_path):
            if Path(file).suffix.lower() in supported_formats:
                video_files.append(os.path.join(library_path, file))
    
    print(f"🎬 Found {len(video_files)} video files")
    print()
    
    # Process each video
    successful_fingerprints = 0
    failed_fingerprints = 0
    
    for i, video_path in enumerate(video_files, 1):
        filename = os.path.basename(video_path)
        print(f"[{i}/{len(video_files)}] Processing: {filename}")
        
        try:
            # Create fingerprint
            fingerprint = fingerprinter.extract_fingerprint(video_path)
            
            if fingerprint:
                # Add to database
                title = fingerprint['title_info']['current_title']
                result = api_client.add_fingerprint(
                    fingerprint['fingerprint_code'],
                    title
                )
                
                if result and result.get('success'):
                    print(f"✅ Success: {title}")
                    successful_fingerprints += 1
                else:
                    print(f"⚠️ Database error: {filename}")
                    failed_fingerprints += 1
            else:
                print(f"❌ Fingerprint failed: {filename}")
                failed_fingerprints += 1
        
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")
            failed_fingerprints += 1
        
        print()
    
    # Summary
    print("📊 SCANNING COMPLETE")
    print("=" * 30)
    print(f"✅ Successful: {successful_fingerprints}")
    print(f"❌ Failed: {failed_fingerprints}")
    print(f"📈 Success Rate: {successful_fingerprints/(successful_fingerprints+failed_fingerprints)*100:.1f}%")
    
    return successful_fingerprints

def main():
    parser = argparse.ArgumentParser(description='Build fingerprint database from personal media library')
    parser.add_argument('library_path', help='Path to your media library')
    parser.add_argument('--api-url', default='http://localhost:5000', help='API server URL')
    parser.add_argument('--no-recursive', action='store_true', help='Don\'t scan subdirectories')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be processed')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.library_path):
        print(f"❌ Error: Path does not exist: {args.library_path}")
        return
    
    if args.dry_run:
        print("🔍 DRY RUN - Showing files that would be processed:")
        supported_formats = {'.mp4', '.mkv', '.avi', '.mov', '.wmv', '.m4v', '.flv', '.webm'}
        
        count = 0
        for root, dirs, files in os.walk(args.library_path):
            for file in files:
                if Path(file).suffix.lower() in supported_formats:
                    relative_path = os.path.relpath(os.path.join(root, file), args.library_path)
                    print(f"  📹 {relative_path}")
                    count += 1
        
        print(f"\nTotal files found: {count}")
        print("Run without --dry-run to process these files.")
    else:
        recursive = not args.no_recursive
        scan_media_library(args.library_path, args.api_url, recursive)

if __name__ == "__main__":
    main()
