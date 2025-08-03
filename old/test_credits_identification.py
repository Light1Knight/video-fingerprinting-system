#!/usr/bin/env python3
"""
Test script for credits-based movie identification using computer vision.
This demonstrates extracting cast/crew from end credits and using TMDB for identification.
"""

import cv2
import numpy as np
import pytesseract
import requests
import re
import os
from pathlib import Path

class CreditsIdentifier:
    def __init__(self, tmdb_api_key):
        self.tmdb_api_key = tmdb_api_key
        self.tmdb_base_url = "https://api.themoviedb.org/3"
    
    def identify_movie_from_credits(self, video_path):
        """
        Identify a movie by reading its end credits.
        
        Args:
            video_path (str): Path to the video file
            
        Returns:
            dict: Movie identification result or None
        """
        print(f"🎬 Analyzing credits from: {os.path.basename(video_path)}")
        
        # Step 1: Extract frames from end credits
        print("📸 Extracting frames from end credits...")
        credits_frames = self.extract_credits_frames(video_path)
        
        if not credits_frames:
            print("❌ No credits frames extracted")
            return None
        
        print(f"✅ Extracted {len(credits_frames)} frames")
        
        # Step 2: Use OCR to extract text
        print("📝 Extracting text using OCR...")
        credits_text = self.extract_text_from_frames(credits_frames)
        
        if not credits_text.strip():
            print("❌ No text extracted from credits")
            return None
        
        print(f"✅ Extracted {len(credits_text)} characters of text")
        
        # Step 3: Parse credits to find cast and crew
        print("🔍 Parsing credits for cast and crew...")
        credits_info = self.parse_credits_text(credits_text)
        
        if not credits_info['cast'] and not credits_info['directors']:
            print("❌ No recognizable cast/crew found")
            return None
        
        print(f"✅ Found {len(credits_info['directors'])} directors, {len(credits_info['cast'])} cast members")
        
        # Step 4: Search TMDB
        print("🔎 Searching TMDB for matches...")
        movie_result = self.search_tmdb_with_credits(credits_info)
        
        return movie_result
    
    def extract_credits_frames(self, video_path):
        """Extract frames from the last portion of the video where credits typically appear."""
        frames = []
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Could not open video: {video_path}")
            return frames
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Start from 85% of the video (where credits usually begin)
        start_frame = int(total_frames * 0.85)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        # Extract frames every 5 seconds
        frame_interval = int(fps * 5)  # 5 seconds
        current_frame = start_frame
        
        while current_frame < total_frames and len(frames) < 20:  # Max 20 frames
            ret, frame = cap.read()
            if not ret:
                break
            
            frames.append(frame)
            current_frame += frame_interval
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        
        cap.release()
        return frames
    
    def extract_text_from_frames(self, frames):
        """Use OCR to extract text from frame images."""
        all_text = []
        
        for i, frame in enumerate(frames):
            try:
                # Convert to grayscale for better OCR
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Apply threshold to get better contrast
                _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                
                # Use Tesseract OCR
                text = pytesseract.image_to_string(thresh, config='--psm 6')
                
                if text.strip():
                    all_text.append(text)
                    
            except Exception as e:
                print(f"⚠️ Error processing frame {i}: {e}")
        
        return '\n'.join(all_text)
    
    def parse_credits_text(self, credits_text):
        """Parse credits text to identify cast members, directors, etc."""
        credits_info = {
            'directors': [],
            'cast': [],
            'producers': [],
            'writers': []
        }
        
        lines = credits_text.split('\n')
        current_section = None
        
        # Name pattern: First Last or First Middle Last
        name_pattern = r'^[A-Z][a-z]+ (?:[A-Z][a-z]+ )*[A-Z][a-z]+$'
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for section headers
            line_upper = line.upper()
            if any(keyword in line_upper for keyword in ['DIRECTED BY', 'DIRECTOR']):
                current_section = 'directors'
                continue
            elif any(keyword in line_upper for keyword in ['STARRING', 'CAST']):
                current_section = 'cast'
                continue
            elif any(keyword in line_upper for keyword in ['PRODUCED BY', 'PRODUCER']):
                current_section = 'producers'
                continue
            elif any(keyword in line_upper for keyword in ['WRITTEN BY', 'SCREENPLAY', 'WRITER']):
                current_section = 'writers'
                continue
            
            # Extract names that match the pattern
            if re.match(name_pattern, line) and current_section:
                credits_info[current_section].append(line)
        
        # Remove duplicates
        for key in credits_info:
            credits_info[key] = list(set(credits_info[key]))
        
        return credits_info
    
    def search_tmdb_with_credits(self, credits_info):
        """Search TMDB using extracted credits information."""
        
        # Try different search strategies
        search_queries = []
        
        # Strategy 1: Director + main actor
        if credits_info['directors'] and credits_info['cast']:
            director = credits_info['directors'][0]
            actor = credits_info['cast'][0]
            search_queries.append(f"{director} {actor}")
        
        # Strategy 2: Top two actors
        if len(credits_info['cast']) >= 2:
            search_queries.append(f"{credits_info['cast'][0]} {credits_info['cast'][1]}")
        
        # Strategy 3: Just the director
        if credits_info['directors']:
            search_queries.append(credits_info['directors'][0])
        
        # Strategy 4: Just the main actor
        if credits_info['cast']:
            search_queries.append(credits_info['cast'][0])
        
        for query in search_queries:
            print(f"   🔍 Searching: '{query}'")
            
            # Search TMDB
            search_url = f"{self.tmdb_base_url}/search/movie"
            params = {
                'api_key': self.tmdb_api_key,
                'query': query
            }
            
            try:
                response = requests.get(search_url, params=params)
                if response.status_code == 200:
                    results = response.json().get('results', [])
                    
                    # Check each result
                    for movie in results[:5]:  # Check top 5 results
                        similarity = self.calculate_credits_similarity(credits_info, movie['id'])
                        
                        if similarity > 0.5:  # 50% similarity threshold
                            print(f"   ✅ Found match: {movie['title']} ({movie.get('release_date', 'Unknown')[:4]}) - {similarity:.1%} similarity")
                            
                            return {
                                'title': movie['title'],
                                'year': movie.get('release_date', '')[:4] if movie.get('release_date') else None,
                                'tmdb_id': movie['id'],
                                'confidence': similarity,
                                'matched_credits': credits_info
                            }
                            
            except Exception as e:
                print(f"   ❌ Error searching TMDB: {e}")
        
        print("   📭 No confident matches found")
        return None
    
    def calculate_credits_similarity(self, extracted_credits, tmdb_movie_id):
        """Calculate similarity between extracted credits and TMDB movie credits."""
        
        # Get TMDB credits
        credits_url = f"{self.tmdb_base_url}/movie/{tmdb_movie_id}/credits"
        params = {'api_key': self.tmdb_api_key}
        
        try:
            response = requests.get(credits_url, params=params)
            if response.status_code != 200:
                return 0
            
            tmdb_credits = response.json()
            
            # Extract TMDB cast and crew
            tmdb_cast = [person['name'] for person in tmdb_credits.get('cast', [])[:10]]
            tmdb_directors = [person['name'] for person in tmdb_credits.get('crew', []) 
                             if person['job'] == 'Director']
            
            total_similarity = 0
            comparisons = 0
            
            # Compare directors (high weight)
            if extracted_credits['directors'] and tmdb_directors:
                director_matches = sum(1 for director in extracted_credits['directors'] 
                                     if any(director.lower() == tmdb_dir.lower() 
                                           for tmdb_dir in tmdb_directors))
                director_similarity = director_matches / len(extracted_credits['directors'])
                total_similarity += director_similarity * 0.6  # 60% weight for directors
                comparisons += 1
            
            # Compare cast (medium weight)
            if extracted_credits['cast'] and tmdb_cast:
                cast_matches = sum(1 for actor in extracted_credits['cast'] 
                                 if any(actor.lower() == tmdb_actor.lower() 
                                       for tmdb_actor in tmdb_cast))
                cast_similarity = cast_matches / len(extracted_credits['cast'])
                total_similarity += cast_similarity * 0.4  # 40% weight for cast
                comparisons += 1
            
            return total_similarity / comparisons if comparisons > 0 else 0
            
        except Exception as e:
            print(f"   ⚠️ Error getting TMDB credits: {e}")
            return 0

def main():
    """Test the credits identification system."""
    print("🎭 Credits-Based Movie Identification Test")
    print("=" * 50)
    
    # TMDB API key (you need to get this from themoviedb.org)
    tmdb_api_key = "your-tmdb-api-key-here"  # Replace with actual key
    
    if tmdb_api_key == "your-tmdb-api-key-here":
        print("❌ Please set your TMDB API key in the script")
        print("   Get one from: https://www.themoviedb.org/settings/api")
        return
    
    # Initialize identifier
    identifier = CreditsIdentifier(tmdb_api_key)
    
    # Test with a sample video file
    # Replace with path to an actual movie file
    test_video = "sample_movie.mp4"
    
    if not os.path.exists(test_video):
        print(f"❌ Test video not found: {test_video}")
        print("   Please provide a path to a movie file to test")
        return
    
    # Identify the movie
    result = identifier.identify_movie_from_credits(test_video)
    
    if result:
        print(f"\n🎉 Successfully identified:")
        print(f"   📽️ Title: {result['title']}")
        print(f"   📅 Year: {result['year']}")
        print(f"   🎯 Confidence: {result['confidence']:.1%}")
        print(f"   🔍 TMDB ID: {result['tmdb_id']}")
        
        # Show matched credits
        credits = result['matched_credits']
        if credits['directors']:
            print(f"   🎬 Directors: {', '.join(credits['directors'])}")
        if credits['cast']:
            print(f"   🎭 Cast: {', '.join(credits['cast'][:5])}")
    else:
        print("\n❌ Could not identify the movie from credits")
    
    print(f"\n💡 This approach works by:")
    print(f"   1. Extracting frames from the last 15% of the video")
    print(f"   2. Using OCR (Tesseract) to read text from credits")
    print(f"   3. Parsing cast and crew names from the text")
    print(f"   4. Searching TMDB with those names")
    print(f"   5. Comparing extracted credits with TMDB data")

if __name__ == "__main__":
    # Check dependencies
    try:
        import cv2
        import pytesseract
        import requests
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Install with: pip install opencv-python pytesseract requests")
        exit(1)
    
    main()
