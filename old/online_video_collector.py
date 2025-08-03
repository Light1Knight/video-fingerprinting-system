#!/usr/bin/env python3
"""
Online Video Fingerprint Database Builder
Collects fingerprints from online video sources
"""
import yt_dlp
import requests
import json
import os
import tempfile
import time
from pathlib import Path
from video_fingerprinter import VideoFingerprinter
from smart_api_client import SmartFingerprintAPIClient

class OnlineVideoCollector:
    def __init__(self, api_client=None):
        """Initialize online video collector."""
        self.fingerprinter = VideoFingerprinter()
        self.api_client = api_client
        self.temp_dir = tempfile.mkdtemp(prefix="video_collector_")
        
        # YouTube-DL options for quality/size optimization
        self.ydl_opts = {
            'format': 'best[height<=720][ext=mp4]/best[ext=mp4]/best',  # Prefer 720p MP4
            'outtmpl': os.path.join(self.temp_dir, '%(title)s.%(ext)s'),
            'quiet': True,
            'no_warnings': True,
            'extractaudio': False,
            'writesubtitles': False,
            'writeautomaticsub': False,
        }
    
    def collect_movie_trailers(self, movie_list, max_duration=300):
        """
        Collect fingerprints from movie trailers.
        
        Args:
            movie_list (list): List of movie titles to search for
            max_duration (int): Maximum trailer duration in seconds
            
        Returns:
            list: Collected fingerprints
        """
        fingerprints = []
        
        for movie_title in movie_list:
            print(f"🎬 Searching for trailer: {movie_title}")
            
            try:
                # Search for official trailer
                search_query = f"{movie_title} official trailer"
                trailer_url = self._search_youtube_trailer(search_query, max_duration)
                
                if trailer_url:
                    fingerprint = self._download_and_fingerprint(trailer_url, movie_title)
                    if fingerprint:
                        fingerprints.append(fingerprint)
                        
                        # Add to API database if client provided
                        if self.api_client:
                            self._add_to_database(fingerprint, movie_title, verified=True)
                
                # Rate limiting
                time.sleep(2)
                
            except Exception as e:
                print(f"❌ Error processing {movie_title}: {e}")
                continue
        
        return fingerprints
    
    def collect_from_imdb_top(self, count=250):
        """
        Collect fingerprints from IMDb Top movies list.
        
        Args:
            count (int): Number of top movies to process
            
        Returns:
            list: Collected fingerprints
        """
        print(f"📊 Collecting from IMDb Top {count} movies...")
        
        # Get IMDb top movies list (simplified - in real implementation, 
        # you'd scrape or use IMDb API)
        top_movies = self._get_imdb_top_movies(count)
        
        return self.collect_movie_trailers(top_movies)
    
    def collect_from_tmdb_popular(self, pages=5):
        """
        Collect fingerprints from TMDB popular movies.
        
        Args:
            pages (int): Number of pages to fetch from TMDB
            
        Returns:
            list: Collected fingerprints
        """
        print(f"🎭 Collecting from TMDB popular movies ({pages} pages)...")
        
        # Note: You'd need TMDB API key for this
        # tmdb_api_key = "your_api_key_here"
        
        movies = []
        for page in range(1, pages + 1):
            try:
                # TMDB API call (example - requires API key)
                # url = f"https://api.themoviedb.org/3/movie/popular?api_key={tmdb_api_key}&page={page}"
                # response = requests.get(url)
                # data = response.json()
                # movies.extend([movie['title'] for movie in data['results']])
                
                # Placeholder for now
                pass
                
            except Exception as e:
                print(f"❌ Error fetching TMDB page {page}: {e}")
        
        return self.collect_movie_trailers(movies)
    
    def collect_tv_show_intros(self, show_list):
        """
        Collect fingerprints from TV show opening sequences.
        
        Args:
            show_list (list): List of TV show names
            
        Returns:
            list: Collected fingerprints
        """
        fingerprints = []
        
        for show_name in show_list:
            print(f"📺 Searching for intro: {show_name}")
            
            try:
                # Search for show intro/opening
                search_query = f"{show_name} opening intro theme"
                intro_url = self._search_youtube_trailer(search_query, max_duration=180)
                
                if intro_url:
                    fingerprint = self._download_and_fingerprint(intro_url, show_name)
                    if fingerprint:
                        fingerprints.append(fingerprint)
                        
                        if self.api_client:
                            self._add_to_database(fingerprint, show_name, verified=True)
                
                time.sleep(2)
                
            except Exception as e:
                print(f"❌ Error processing {show_name}: {e}")
        
        return fingerprints
    
    def _search_youtube_trailer(self, query, max_duration):
        """Search YouTube for trailer and return best match URL."""
        try:
            with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
                # Search YouTube
                search_results = ydl.extract_info(
                    f"ytsearch5:{query}",  # Get top 5 results
                    download=False
                )
                
                if search_results and 'entries' in search_results:
                    for entry in search_results['entries']:
                        duration = entry.get('duration', 0)
                        
                        # Filter by duration and prefer official channels
                        if duration and duration <= max_duration:
                            channel = entry.get('uploader', '').lower()
                            
                            # Prefer official channels
                            if any(official in channel for official in 
                                  ['official', 'entertainment', 'pictures', 'studios']):
                                return entry['webpage_url']
                    
                    # If no official channel found, return first valid result
                    for entry in search_results['entries']:
                        duration = entry.get('duration', 0)
                        if duration and duration <= max_duration:
                            return entry['webpage_url']
        
        except Exception as e:
            print(f"❌ Search error: {e}")
        
        return None
    
    def _download_and_fingerprint(self, url, title):
        """Download video and create fingerprint."""
        try:
            with yt_dlp.YoutubeDL(self.ydl_opts) as ydl:
                # Download video
                info = ydl.extract_info(url, download=True)
                video_path = ydl.prepare_filename(info)
                
                if os.path.exists(video_path):
                    print(f"📥 Downloaded: {os.path.basename(video_path)}")
                    
                    # Create fingerprint
                    fingerprint = self.fingerprinter.extract_fingerprint(video_path)
                    
                    if fingerprint:
                        # Update with verified title
                        fingerprint = self.fingerprinter.update_title_verification(
                            fingerprint, title, "online_trailer", verified=True, confidence=0.9
                        )
                    
                    # Clean up downloaded file
                    os.remove(video_path)
                    
                    return fingerprint
        
        except Exception as e:
            print(f"❌ Download/fingerprint error: {e}")
        
        return None
    
    def _add_to_database(self, fingerprint, title, verified=True):
        """Add fingerprint to API database."""
        try:
            if verified:
                result = self.api_client.add_verified_fingerprint(
                    fingerprint['fingerprint_code'],
                    title,
                    source="online_trailer_collection"
                )
            else:
                result = self.api_client.add_fingerprint(
                    fingerprint['fingerprint_code'],
                    title
                )
            
            if result and result.get('success'):
                print(f"✅ Added to database: {title}")
            else:
                print(f"⚠️ Database add failed: {title}")
        
        except Exception as e:
            print(f"❌ Database error: {e}")
    
    def _get_imdb_top_movies(self, count):
        """Get IMDb top movies list (placeholder implementation)."""
        # This is a simplified list - in real implementation,
        # you'd scrape IMDb or use their API
        sample_movies = [
            "The Shawshank Redemption",
            "The Godfather",
            "The Dark Knight",
            "The Godfather Part II",
            "12 Angry Men",
            "Schindler's List",
            "The Lord of the Rings: The Return of the King",
            "Pulp Fiction",
            "The Lord of the Rings: The Fellowship of the Ring",
            "The Good, the Bad and the Ugly"
            # ... add more movies
        ]
        
        return sample_movies[:min(count, len(sample_movies))]
    
    def cleanup(self):
        """Clean up temporary directory."""
        try:
            import shutil
            shutil.rmtree(self.temp_dir)
        except:
            pass


# Example usage
if __name__ == "__main__":
    # Initialize collector with API client
    from smart_api_client import SmartFingerprintAPIClient
    
    api_client = SmartFingerprintAPIClient("http://localhost:5000")
    collector = OnlineVideoCollector(api_client)
    
    try:
        # Collect from popular movies
        sample_movies = [
            "Avengers Endgame",
            "The Batman 2022",
            "Top Gun Maverick",
            "Spider-Man No Way Home",
            "Dune 2021"
        ]
        
        print("🚀 Starting online fingerprint collection...")
        fingerprints = collector.collect_movie_trailers(sample_movies)
        
        print(f"\n✅ Collection complete!")
        print(f"📊 Collected {len(fingerprints)} fingerprints")
        
        # Collect TV show intros
        tv_shows = [
            "Breaking Bad",
            "Game of Thrones", 
            "The Office",
            "Friends",
            "Stranger Things"
        ]
        
        tv_fingerprints = collector.collect_tv_show_intros(tv_shows)
        print(f"📺 Collected {len(tv_fingerprints)} TV show fingerprints")
        
    finally:
        collector.cleanup()
