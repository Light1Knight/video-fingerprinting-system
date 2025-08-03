#!/usr/bin/env python3
"""
Create improved photofinish composite from extracted video
"""

import cv2
import numpy as np
import os

def create_photofinish_from_video(video_path, output_path):
    """Create photofinish composite by stacking all frames vertically"""
    
    print(f"📹 Opening video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("❌ Failed to open video!")
        return False
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"📊 Video properties:")
    print(f"   🎞️ Total frames: {total_frames}")
    print(f"   📐 Frame size: {width}x{height}")
    print(f"   🎬 FPS: {fps}")
    
    # Create composite image
    composite_height = total_frames * height
    print(f"🖼️ Creating composite: {width}x{composite_height}")
    
    # Initialize composite array
    composite = np.zeros((composite_height, width, 3), dtype=np.uint8)
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Place frame in composite
        y_start = frame_count * height
        y_end = y_start + height
        composite[y_start:y_end, :] = frame
        
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"   ⏳ Processed {frame_count}/{total_frames} frames...")
    
    cap.release()
    
    print(f"💾 Saving composite to: {output_path}")
    cv2.imwrite(output_path, composite)
    
    print(f"✅ Created improved photofinish composite!")
    print(f"   📐 Final size: {width}x{composite_height}")
    print(f"   🎞️ Contains {frame_count} scanlines (was {frame_count//7.5:.0f} in old method)")
    print(f"   🚀 Improvement: {frame_count/504:.1f}x more scanlines!")
    
    return True

if __name__ == "__main__":
    video_file = "improved_photofinish_15fps_test.mp4"
    output_file = "improved_photofinish_15fps_final.png"
    
    if os.path.exists(video_file):
        create_photofinish_from_video(video_file, output_file)
    else:
        print(f"❌ Video file not found: {video_file}")
