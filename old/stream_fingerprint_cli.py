#!/usr/bin/env python3
"""
Command-line interface for streaming video fingerprint collection
"""
import argparse
import json
import sys
from streaming_fingerprint_collector import StreamingFingerprintCollector
from smart_api_client import SmartFingerprintAPIClient

def main():
    parser = argparse.ArgumentParser(description='Collect fingerprints by streaming videos (no download)')
    parser.add_argument('--url', type=str, help='Single video URL to fingerprint')
    parser.add_argument('--playlist', type=str, help='YouTube playlist URL')
    parser.add_argument('--url-file', type=str, help='File with video URLs (one per line)')
    parser.add_argument('--title', type=str, help='Title for single video (optional)')
    parser.add_argument('--max-videos', type=int, default=50, help='Max videos from playlist')
    parser.add_argument('--max-segments', type=int, default=6, help='Max segments per video (for speed)')
    parser.add_argument('--api-url', default='http://localhost:5000', help='API server URL')
    parser.add_argument('--output', type=str, help='Save fingerprints to JSON file')
    parser.add_argument('--no-database', action='store_true', help='Don\'t add to database')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be processed')
    
    args = parser.parse_args()
    
    if not any([args.url, args.playlist, args.url_file]):
        print("❌ Error: Must specify --url, --playlist, or --url-file")
        parser.print_help()
        return
    
    print("🎬 STREAMING VIDEO FINGERPRINT COLLECTOR")
    print("=" * 50)
    print(f"🔗 API Server: {args.api_url}")
    print(f"📊 Max segments per video: {args.max_segments}")
    
    if args.dry_run:
        print("🔍 DRY RUN MODE - No actual processing")
    
    print()
    
    # Initialize collector
    api_client = None if args.no_database or args.dry_run else SmartFingerprintAPIClient(args.api_url)
    collector = StreamingFingerprintCollector(api_client)
    
    fingerprints = []
    
    try:
        if args.url:
            # Single video
            print(f"🎥 Processing single video: {args.url}")
            if not args.dry_run:
                fingerprint = collector.fingerprint_from_url(
                    args.url, 
                    args.title, 
                    max_segments=args.max_segments
                )
                if fingerprint:
                    fingerprints.append(fingerprint)
            else:
                print(f"Would process: {args.url}")
                if args.title:
                    print(f"With title: {args.title}")
        
        elif args.playlist:
            # YouTube playlist
            print(f"📋 Processing playlist: {args.playlist}")
            print(f"📊 Max videos: {args.max_videos}")
            if not args.dry_run:
                fingerprints = collector.collect_from_youtube_playlist(
                    args.playlist, 
                    max_videos=args.max_videos
                )
            else:
                print(f"Would process up to {args.max_videos} videos from playlist")
        
        elif args.url_file:
            # File with URLs
            print(f"📄 Processing URLs from file: {args.url_file}")
            
            try:
                with open(args.url_file, 'r') as f:
                    urls = [line.strip() for line in f if line.strip()]
                
                print(f"📊 Found {len(urls)} URLs")
                
                if args.dry_run:
                    print("Would process:")
                    for i, url in enumerate(urls[:10], 1):
                        print(f"   {i}. {url}")
                    if len(urls) > 10:
                        print(f"   ... and {len(urls) - 10} more")
                else:
                    fingerprints = collector.collect_from_url_list(urls)
            
            except FileNotFoundError:
                print(f"❌ Error: File not found: {args.url_file}")
                return
        
        # Save results
        if fingerprints and args.output:
            print(f"\n💾 Saving {len(fingerprints)} fingerprints to {args.output}")
            with open(args.output, 'w') as f:
                json.dump(fingerprints, f, indent=2)
        
        # Summary
        if not args.dry_run and fingerprints:
            print(f"\n✅ COLLECTION COMPLETE")
            print(f"📊 Total fingerprints: {len(fingerprints)}")
            
            total_segments = sum(fp.get('segments_analyzed', 0) for fp in fingerprints)
            print(f"🔍 Total segments analyzed: {total_segments}")
            
            if api_client:
                print(f"💾 Added to database: {len(fingerprints)} entries")
            
            if args.output:
                print(f"📄 Saved to: {args.output}")
        
        elif args.dry_run:
            print(f"\n🔍 DRY RUN COMPLETE")
            print("Run without --dry-run to actually process videos")
    
    except KeyboardInterrupt:
        print(f"\n⏹️ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()
