#!/usr/bin/env python3
"""
Legal Full Content Fingerprint Collector
Focuses on legally available full-length content
"""
import os
import requests
from pathlib import Path
from video_fingerprinter import VideoFingerprinter
from smart_api_client import SmartFingerprintAPIClient

class LegalContentCollector:
    def __init__(self, api_client=None):
        self.fingerprinter = VideoFingerprinter()
        self.api_client = api_client
    
    def collect_public_domain_movies(self):
        """
        Collect from Internet Archive's public domain movies.
        These are legally free to download and analyze.
        """
        public_domain_sources = {
            "Internet Archive": {
                "base_url": "https://archive.org/download/",
                "movies": [
                    # Classic public domain films
                    "night_of_the_living_dead_1968",
                    "plan_9_from_outer_space", 
                    "the_cabinet_of_dr_caligari",
                    "metropolis_1927",
                    "nosferatu_1922",
                    "birth_of_a_nation_1915",
                    "intolerance_1916",
                    "the_great_train_robbery_1903",
                    # Documentaries
                    "atomic_cafe_1982",
                    "reefer_madness_1936",
                ]
            },
            "YouTube Free Movies": {
                # YouTube has official free movie channels
                "channels": [
                    "Crackle",
                    "Tubi", 
                    "Pluto TV Movies",
                    "IMDb TV",
                    "Xumo Free Movies"
                ]
            }
        }
        
        print("📽️ Collecting from public domain sources...")
        return self._collect_from_sources(public_domain_sources)
    
    def collect_creative_commons_content(self):
        """
        Collect Creative Commons licensed content.
        """
        cc_sources = [
            "Blender Foundation movies (Big Buck Bunny, Sintel, etc.)",
            "Creative Commons documentaries",
            "Independent filmmaker releases",
            "Educational content"
        ]
        
        print("🎬 Collecting Creative Commons content...")
        # Implementation would depend on specific CC sources
        
    def collect_user_library_fingerprints(self, library_path):
        """
        Fingerprint user's existing legal media library.
        This is the most practical approach!
        """
        print(f"📚 Scanning user library: {library_path}")
        
        fingerprints = []
        supported_formats = ['.mp4', '.mkv', '.avi', '.mov', '.wmv', '.m4v']
        
        for root, dirs, files in os.walk(library_path):
            for file in files:
                if any(file.lower().endswith(fmt) for fmt in supported_formats):
                    file_path = os.path.join(root, file)
                    
                    print(f"🎞️ Processing: {file}")
                    fingerprint = self.fingerprinter.extract_fingerprint(file_path)
                    
                    if fingerprint:
                        fingerprints.append(fingerprint)
                        
                        # Add to database
                        if self.api_client:
                            self._add_to_database(fingerprint)
        
        return fingerprints
    
    def collect_streaming_samples(self):
        """
        Collect from legitimate streaming preview content.
        Many services offer preview clips legally.
        """
        streaming_sources = {
            "Netflix": "Preview clips and 'first 5 minutes' content",
            "Amazon Prime": "X-Ray preview segments", 
            "Hulu": "Preview content",
            "Disney+": "Preview reels",
            "HBO Max": "First look content"
        }
        
        # Note: This would require API access from streaming services
        print("📺 Streaming preview collection not yet implemented")
        print("Requires partnerships with streaming services")
    
    def _add_to_database(self, fingerprint):
        """Add fingerprint to database."""
        if self.api_client:
            title = fingerprint['title_info']['current_title']
            result = self.api_client.add_fingerprint(
                fingerprint['fingerprint_code'], 
                title
            )
            if result and result.get('success'):
                print(f"✅ Added to database: {title}")


# Example usage
if __name__ == "__main__":
    print("🎬 LEGAL FULL CONTENT COLLECTOR")
    print("=" * 40)
    
    collector = LegalContentCollector()
    
    # Most practical: Scan user's existing library
    print("\n📚 OPTION 1: Scan Your Existing Media Library")
    print("This is the most practical and legal approach!")
    print("Example: collector.collect_user_library_fingerprints('/path/to/your/movies')")
    
    print("\n📽️ OPTION 2: Public Domain Content")
    print("Free, legal, classic movies from Internet Archive")
    # collector.collect_public_domain_movies()
    
    print("\n🎞️ OPTION 3: Creative Commons Content") 
    print("Independent films and documentaries with open licenses")
    # collector.collect_creative_commons_content()
