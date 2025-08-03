#!/usr/bin/env python3
"""
Jellyfin Plugin Video Fingerprinting Script
Embedded Python script for generating video fingerprints
"""
import sys
import json
import os
import cv2
import numpy as np
import string
from datetime import datetime
from pathlib import Path

class JellyfinVideoFingerprinter:
    def __init__(self):
        """Initialize the fingerprinter for Jellyfin plugin."""
        self.segment_duration = 600  # 10 minutes
        self.grid_rows = 4
        self.grid_cols = 6
        self.max_segments = 6  # Limit for plugin efficiency
        
    def extract_fingerprint(self, video_path, title):
        """
        Extract fingerprint optimized for Jellyfin plugin.
        
        Args:
            video_path (str): Path to video file
            title (str): Video title from Jellyfin
            
        Returns:
            dict: Fingerprint data for JSON output
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None
            
            # Get video properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Limit segments for plugin efficiency
            total_segments = max(1, int(duration // self.segment_duration))
            segments_to_analyze = min(self.max_segments, total_segments)
            
            # Extract segment fingerprints
            segment_fingerprints = []
            
            for segment_idx in range(segments_to_analyze):
                # Distribute segments evenly if skipping some
                if total_segments > self.max_segments:
                    segment_step = total_segments // self.max_segments
                    actual_segment = segment_idx * segment_step
                    start_time = actual_segment * self.segment_duration
                else:
                    start_time = segment_idx * self.segment_duration
                
                segment_fp = self._extract_segment_fingerprint(
                    cap, start_time, self.segment_duration, fps, width, height
                )
                
                if segment_fp:
                    segment_fingerprints.append(segment_fp)
            
            cap.release()
            
            if not segment_fingerprints:
                return None
            
            # Generate fingerprint code
            fingerprint_code = self._generate_fingerprint_code(segment_fingerprints)
            
            # Return simplified fingerprint for Jellyfin
            return {
                'FingerprintCode': fingerprint_code,
                'Title': title,
                'FilePath': video_path,
                'Duration': duration,
                'Resolution': f"{width}x{height}",
                'CreatedAt': datetime.now().isoformat(),
                'SegmentsAnalyzed': len(segment_fingerprints)
            }
            
        except Exception as e:
            # Return error info for logging
            return {'error': str(e)}
    
    def _extract_segment_fingerprint(self, cap, start_time, duration, fps, width, height):
        """Extract fingerprint from video segment (optimized for plugin)."""
        try:
            # Seek to start time
            start_frame = max(0, int(start_time * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            # Limit frames analyzed for performance
            max_frames = min(int(duration * fps), int(fps * 30))  # Max 30 seconds per segment
            frame_step = max(1, max_frames // 50)  # Sample ~50 frames max
            
            grid_accumulators = np.zeros((self.grid_rows, self.grid_cols))
            frames_processed = 0
            
            for frame_idx in range(0, max_frames, frame_step):
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Convert to grayscale and resize if too large (for performance)
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if width > 1920 or height > 1080:
                    # Resize large frames for faster processing
                    scale = min(1920/width, 1080/height)
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    gray_frame = cv2.resize(gray_frame, (new_width, new_height))
                    width, height = new_width, new_height
                
                # Analyze grid segments
                for row in range(self.grid_rows):
                    for col in range(self.grid_cols):
                        y_start = row * height // self.grid_rows
                        y_end = (row + 1) * height // self.grid_rows
                        x_start = col * width // self.grid_cols
                        x_end = (col + 1) * width // self.grid_cols
                        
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
                'segment_code': segment_code
            }
            
        except Exception:
            return None
    
    def _grid_to_code(self, grid_averages):
        """Convert grid averages to alphanumeric code."""
        charset = string.digits + string.ascii_uppercase
        code_chars = []
        
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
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
        
        # Add segment count and simple checksum
        segment_count = len(segment_fingerprints)
        checksum = sum(ord(c) for fp in segment_fingerprints for c in fp['segment_code']) % 1000
        
        return f"{base_code}_{segment_count:02d}_{checksum:03d}"

def main():
    """Main function for command-line usage from Jellyfin plugin."""
    if len(sys.argv) != 3:
        print(json.dumps({'error': 'Usage: python script.py <video_path> <title>'}))
        sys.exit(1)
    
    video_path = sys.argv[1]
    title = sys.argv[2]
    
    # Validate file exists
    if not os.path.exists(video_path):
        print(json.dumps({'error': f'Video file not found: {video_path}'}))
        sys.exit(1)
    
    # Generate fingerprint
    fingerprinter = JellyfinVideoFingerprinter()
    result = fingerprinter.extract_fingerprint(video_path, title)
    
    # Output JSON result
    if result:
        print(json.dumps(result))
        sys.exit(0 if 'error' not in result else 1)
    else:
        print(json.dumps({'error': 'Failed to generate fingerprint'}))
        sys.exit(1)

if __name__ == "__main__":
    main()
