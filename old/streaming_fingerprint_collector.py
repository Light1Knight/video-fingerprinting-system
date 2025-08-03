#!/usr/bin/env python3
"""
Streaming Video Fingerprint Collector
Reads videos directly from URLs without downloading to generate fingerprints
"""
import cv2
import numpy as np
import requests
import yt_dlp
import tempfile
import os
import time
from datetime import datetime
from video_fingerprinter import VideoFingerprinter
from smart_api_client import SmartFingerprintAPIClient

class StreamingFingerprintCollector:
    def __init__(self, api_client=None):
        """Initialize streaming collector."""
        self.api_client = api_client
        
        # YouTube-DL options for streaming (no download)
        self.ydl_opts = {
            'format': 'best[height<=720]/best',  # Get stream URL for 720p or best
            'quiet': True,
            'no_warnings': True,
            'extract_flat': False,
            'get_url': True,  # Just get the direct video URL
        }
    
    def fingerprint_from_url(self, video_url, title=None, max_segments=6):
        """
        Generate fingerprint by streaming video directly from URL.
        
        Args:
            video_url (str): Direct video URL or YouTube URL
            title (str): Video title for database
            max_segments (int): Maximum segments to analyze (for efficiency)
            
        Returns:
            dict: Fingerprint data or None if failed
        """
        print(f"🎬 Streaming fingerprint: {title or video_url}")
        
        try:
            # Get direct stream URL if it's a YouTube/platform URL
            stream_url = self._get_stream_url(video_url)
            if not stream_url:
                print(f"❌ Could not get stream URL")
                return None
            
            # Open video stream with OpenCV
            cap = cv2.VideoCapture(stream_url)
            if not cap.isOpened():
                print(f"❌ Could not open video stream")
                return None
            
            # Get video properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            print(f"📊 Stream info: {width}x{height}, {duration:.1f}s, {fps:.1f} fps")
            
            # Calculate segments (limit for efficiency)
            segment_duration = 600  # 10 minutes
            total_segments = max(1, int(duration // segment_duration))
            segments_to_analyze = min(max_segments, total_segments)
            
            print(f"🔍 Analyzing {segments_to_analyze} of {total_segments} segments")
            
            # Extract fingerprints for selected segments
            segment_fingerprints = []
            
            for segment_idx in range(segments_to_analyze):
                start_time = segment_idx * segment_duration
                
                # Skip segments for efficiency (analyze every nth segment if many)
                if total_segments > max_segments:
                    segment_step = total_segments // max_segments
                    actual_segment = segment_idx * segment_step
                    start_time = actual_segment * segment_duration
                
                segment_fp = self._extract_streaming_segment(
                    cap, start_time, segment_duration, fps, width, height
                )
                
                if segment_fp:
                    segment_fingerprints.append(segment_fp)
                    print(f"✅ Segment {segment_idx + 1}: {segment_fp['segment_code']}")
                else:
                    print(f"⚠️ Failed segment {segment_idx + 1}")
            
            cap.release()
            
            if not segment_fingerprints:
                print(f"❌ No segments successfully processed")
                return None
            
            # Generate overall fingerprint code
            fingerprint_code = self._generate_fingerprint_code(segment_fingerprints)
            
            # Create fingerprint structure
            fingerprint = {
                'source_url': video_url,
                'stream_url': stream_url,
                'title': title or self._extract_title_from_url(video_url),
                'duration': duration,
                'resolution': f"{width}x{height}",
                'fps': fps,
                'segments_analyzed': len(segment_fingerprints),
                'segment_fingerprints': segment_fingerprints,
                'fingerprint_code': fingerprint_code,
                'created_at': datetime.now().isoformat(),
                'collection_method': 'streaming',
                'fingerprint_version': '1.0'
            }
            
            print(f"✅ Streaming fingerprint created: {fingerprint_code}")
            return fingerprint
            
        except Exception as e:
            print(f"❌ Error creating streaming fingerprint: {e}")
            return None
    
    def collect_from_youtube_playlist(self, playlist_url, max_videos=50):
        """
        Collect fingerprints from entire YouTube playlist by streaming.
        
        Args:
            playlist_url (str): YouTube playlist URL
            max_videos (int): Maximum videos to process
            
        Returns:
            list: List of collected fingerprints
        """
        print(f"📋 Processing YouTube playlist: {playlist_url}")
        
        try:
            with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
                # Extract playlist info
                playlist_info = ydl.extract_info(playlist_url, download=False)
                
                if 'entries' not in playlist_info:
                    print("❌ No videos found in playlist")
                    return []
                
                videos = playlist_info['entries'][:max_videos]
                print(f"🎬 Found {len(videos)} videos to process")
                
                fingerprints = []
                
                for i, video in enumerate(videos, 1):
                    if not video:  # Skip unavailable videos
                        continue
                    
                    video_url = video['webpage_url']
                    title = video.get('title', 'Unknown Title')
                    
                    print(f"\n[{i}/{len(videos)}] Processing: {title}")
                    
                    # Create streaming fingerprint
                    fingerprint = self.fingerprint_from_url(video_url, title, max_segments=3)
                    
                    if fingerprint:
                        fingerprints.append(fingerprint)
                        
                        # Add to database if client provided
                        if self.api_client:
                            self._add_to_database(fingerprint)
                    
                    # Rate limiting
                    time.sleep(1)
                
                return fingerprints
                
        except Exception as e:
            print(f"❌ Playlist processing error: {e}")
            return []
    
    def collect_from_url_list(self, url_list):
        """
        Collect fingerprints from list of video URLs.
        
        Args:
            url_list (list): List of video URLs
            
        Returns:
            list: List of collected fingerprints
        """
        fingerprints = []
        
        for i, url in enumerate(url_list, 1):
            print(f"\n[{i}/{len(url_list)}] Processing URL: {url}")
            
            fingerprint = self.fingerprint_from_url(url, max_segments=4)
            
            if fingerprint:
                fingerprints.append(fingerprint)
                
                if self.api_client:
                    self._add_to_database(fingerprint)
            
            time.sleep(2)  # Rate limiting
        
        return fingerprints
    
    def _get_stream_url(self, video_url):
        """Get direct stream URL from video platform URL."""
        try:
            with yt_dlp.YoutubeDL(self.ydl_opts) as ydl:
                info = ydl.extract_info(video_url, download=False)
                
                # Get the best quality stream URL
                if 'url' in info:
                    return info['url']
                elif 'formats' in info and info['formats']:
                    # Find best quality format
                    best_format = None
                    for fmt in info['formats']:
                        if fmt.get('url') and fmt.get('vcodec') != 'none':
                            if not best_format or (fmt.get('height', 0) > best_format.get('height', 0)):
                                best_format = fmt
                    
                    if best_format:
                        return best_format['url']
        
        except Exception as e:
            print(f"⚠️ Stream URL extraction failed: {e}")
        
        # If platform extraction fails, try direct URL
        return video_url
    
    def _extract_streaming_segment(self, cap, start_time, duration, fps, width, height):
        """Extract fingerprint from streaming video segment."""
        try:
            # Seek to start time
            start_frame = max(0, int(start_time * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            # Calculate frames to analyze (sample every 10th frame for efficiency)
            frames_in_segment = min(int(duration * fps), int(fps * 60))  # Max 1 minute for streaming
            frame_step = max(1, frames_in_segment // 100)  # Sample ~100 frames max
            
            # Grid setup
            grid_rows, grid_cols = 4, 6
            grid_accumulators = np.zeros((grid_rows, grid_cols))
            frames_processed = 0
            
            # Process frames
            for frame_idx in range(0, frames_in_segment, frame_step):
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Convert to grayscale
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Analyze grid segments
                for row in range(grid_rows):
                    for col in range(grid_cols):
                        y_start = row * height // grid_rows
                        y_end = (row + 1) * height // grid_rows
                        x_start = col * width // grid_cols  
                        x_end = (col + 1) * width // grid_cols
                        
                        segment = gray_frame[y_start:y_end, x_start:x_end]
                        avg_brightness = np.mean(segment)
                        grid_accumulators[row, col] += avg_brightness
                
                frames_processed += 1
            
            if frames_processed == 0:
                return None
            
            # Calculate averages and generate code
            grid_averages = grid_accumulators / frames_processed
            segment_code = self._grid_to_code(grid_averages)
            
            return {
                'start_time': start_time,
                'duration': duration,
                'frames_analyzed': frames_processed,
                'segment_code': segment_code
            }
            
        except Exception as e:
            print(f"⚠️ Segment extraction error: {e}")
            return None
    
    def _grid_to_code(self, grid_averages):
        """Convert grid averages to alphanumeric code."""
        import string
        charset = string.digits + string.ascii_uppercase
        
        code_chars = []
        for row in range(4):
            for col in range(6):
                brightness = grid_averages[row, col]
                char_index = min(35, int(brightness * 36 / 256))
                code_chars.append(charset[char_index])
        
        return ''.join(code_chars)
    
    def _generate_fingerprint_code(self, segment_fingerprints):
        """Generate overall fingerprint code from segments."""
        if len(segment_fingerprints) == 1:
            return segment_fingerprints[0]['segment_code']
        
        # Use first segment as base
        base_code = segment_fingerprints[0]['segment_code']
        
        # Add segment count and checksum
        segment_count = len(segment_fingerprints)
        checksum = sum(ord(c) for fp in segment_fingerprints for c in fp['segment_code']) % 1000
        
        return f"{base_code}_{segment_count:02d}_{checksum:03d}"
    
    def _extract_title_from_url(self, url):
        """Extract title from URL."""
        try:
            with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
                info = ydl.extract_info(url, download=False)
                return info.get('title', 'Unknown Title')
        except:
            return 'Unknown Title'
    
    def _add_to_database(self, fingerprint):
        """Add fingerprint to database."""
        try:
            result = self.api_client.add_fingerprint(
                fingerprint['fingerprint_code'],
                fingerprint['title']
            )
            
            if result and result.get('success'):
                print(f"✅ Added to database: {fingerprint['title']}")
            else:
                print(f"⚠️ Database add failed: {fingerprint['title']}")
        
        except Exception as e:
            print(f"❌ Database error: {e}")


# Example usage
if __name__ == "__main__":
    print("🎬 STREAMING VIDEO FINGERPRINT COLLECTOR")
    print("=" * 50)
    
    # Initialize collector
    from smart_api_client import SmartFingerprintAPIClient
    api_client = SmartFingerprintAPIClient("http://localhost:5000")
    collector = StreamingFingerprintCollector(api_client)
    
    # Example: Single video
    print("\n📹 Example: Single YouTube video")
    video_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"  # Example URL
    # fingerprint = collector.fingerprint_from_url(video_url, "Rick Astley - Never Gonna Give You Up")
    
    # Example: YouTube playlist
    print("\n📋 Example: YouTube playlist")
    playlist_url = "https://www.youtube.com/playlist?list=PLrAXtmRdnEQy6nuLMHjMdpd1D5M_PVqvP"
    # fingerprints = collector.collect_from_youtube_playlist(playlist_url, max_videos=10)
    
    # Example: List of URLs
    print("\n🔗 Example: Multiple URLs")
    url_list = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=oHg5SJYRHA0",
        # Add more URLs...
    ]
    # fingerprints = collector.collect_from_url_list(url_list)
    
    print("\nUncomment examples above to start collecting!")
    print("This method streams videos without downloading - much more efficient! 🚀")
