#!/usr/bin/env python3
"""
Batch Online Video Collection Script
Mass fingerprint collection from various online sources
"""
import argparse
import json
import time
from pathlib import Path
from online_video_collector import OnlineVideoCollector
from smart_api_client import SmartFingerprintAPIClient

def main():
    parser = argparse.ArgumentParser(description='Collect video fingerprints from online sources')
    parser.add_argument('--api-url', default='http://localhost:5000', 
                       help='API server URL')
    parser.add_argument('--source', choices=['imdb-top', 'tmdb-popular', 'custom-list', 'tv-shows'],
                       default='custom-list', help='Source to collect from')
    parser.add_argument('--count', type=int, default=50,
                       help='Number of items to collect')
    parser.add_argument('--input-file', type=str,
                       help='File with list of movies/shows (one per line)')
    parser.add_argument('--output-file', type=str, default='collected_fingerprints.json',
                       help='Output file for collected fingerprints')
    parser.add_argument('--delay', type=float, default=2.0,
                       help='Delay between requests (seconds)')
    parser.add_argument('--dry-run', action='store_true',
                       help='Show what would be collected without actually doing it')
    
    args = parser.parse_args()
    
    print("🎬 ONLINE VIDEO FINGERPRINT COLLECTOR")
    print("=" * 50)
    
    if args.dry_run:
        print("🔍 DRY RUN MODE - No actual downloads")
    
    # Initialize API client
    api_client = SmartFingerprintAPIClient(args.api_url) if not args.dry_run else None
    collector = OnlineVideoCollector(api_client)
    
    try:
        fingerprints = []
        
        if args.source == 'imdb-top':
            print(f"📊 Collecting from IMDb Top {args.count} movies...")
            if not args.dry_run:
                fingerprints = collector.collect_from_imdb_top(args.count)
            else:
                print(f"Would collect {args.count} movies from IMDb Top list")
        
        elif args.source == 'tmdb-popular':
            pages = max(1, args.count // 20)  # ~20 movies per page
            print(f"🎭 Collecting from TMDB popular movies ({pages} pages)...")
            if not args.dry_run:
                fingerprints = collector.collect_from_tmdb_popular(pages)
            else:
                print(f"Would collect ~{pages * 20} movies from TMDB popular")
        
        elif args.source == 'custom-list':
            if args.input_file:
                print(f"📝 Collecting from custom list: {args.input_file}")
                with open(args.input_file, 'r') as f:
                    movie_list = [line.strip() for line in f if line.strip()]
                
                movie_list = movie_list[:args.count] if args.count else movie_list
                
                if not args.dry_run:
                    fingerprints = collector.collect_movie_trailers(movie_list)
                else:
                    print(f"Would collect {len(movie_list)} items:")
                    for i, item in enumerate(movie_list[:10], 1):
                        print(f"   {i}. {item}")
                    if len(movie_list) > 10:
                        print(f"   ... and {len(movie_list) - 10} more")
            else:
                # Default sample list
                sample_movies = [
                    "The Matrix", "Inception", "Interstellar", "Pulp Fiction",
                    "The Dark Knight", "Fight Club", "Forrest Gump", "The Shawshank Redemption",
                    "Goodfellas", "The Silence of the Lambs", "Saving Private Ryan",
                    "Schindler's List", "The Godfather", "Casablanca", "Citizen Kane"
                ]
                
                movie_list = sample_movies[:args.count]
                print(f"🎬 Collecting from default movie list ({len(movie_list)} movies)...")
                
                if not args.dry_run:
                    fingerprints = collector.collect_movie_trailers(movie_list)
                else:
                    print("Would collect from default list:")
                    for i, movie in enumerate(movie_list, 1):
                        print(f"   {i}. {movie}")
        
        elif args.source == 'tv-shows':
            if args.input_file:
                with open(args.input_file, 'r') as f:
                    show_list = [line.strip() for line in f if line.strip()]
            else:
                # Default TV shows
                show_list = [
                    "Breaking Bad", "Game of Thrones", "The Sopranos", "The Wire",
                    "Mad Men", "Lost", "The Office", "Friends", "Seinfeld",
                    "Stranger Things", "The Crown", "House of Cards", "Westworld",
                    "True Detective", "Fargo", "Better Call Saul", "The Walking Dead",
                    "Dexter", "24", "Prison Break"
                ]
            
            show_list = show_list[:args.count] if args.count else show_list
            print(f"📺 Collecting from TV shows ({len(show_list)} shows)...")
            
            if not args.dry_run:
                fingerprints = collector.collect_tv_show_intros(show_list)
            else:
                print("Would collect TV show intros:")
                for i, show in enumerate(show_list[:10], 1):
                    print(f"   {i}. {show}")
                if len(show_list) > 10:
                    print(f"   ... and {len(show_list) - 10} more")
        
        # Save results
        if fingerprints and not args.dry_run:
            print(f"\n💾 Saving {len(fingerprints)} fingerprints to {args.output_file}")
            with open(args.output_file, 'w') as f:
                json.dump(fingerprints, f, indent=2)
            
            print(f"✅ Collection complete!")
            print(f"📊 Statistics:")
            print(f"   • Total fingerprints: {len(fingerprints)}")
            print(f"   • Average segments per video: {sum(len(fp.get('segment_fingerprints', [])) for fp in fingerprints) / len(fingerprints):.1f}")
            print(f"   • Database size estimate: {len(json.dumps(fingerprints)) / 1024:.1f} KB")
        
        elif args.dry_run:
            print(f"\n🔍 DRY RUN SUMMARY:")
            print(f"   • Source: {args.source}")
            print(f"   • Items to collect: {args.count}")
            print(f"   • API URL: {args.api_url}")
            print(f"   • Output file: {args.output_file}")
            print(f"   • Delay between requests: {args.delay}s")
    
    finally:
        collector.cleanup()

if __name__ == "__main__":
    main()
