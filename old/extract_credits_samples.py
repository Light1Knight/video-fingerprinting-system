#!/usr/bin/env python3
"""
Extract just a few frames from the credits for manual inspection.
"""

import cv2
import os

def extract_credits_samples(video_path):
    """Extract just a few frames from credits for visual inspection."""
    print(f"🎬 Extracting sample frames from actual credits section")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video file")
        return False
    
    # Get video info
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Extract 3 samples from the credits area (98-99%)
    sample_points = [0.98, 0.985, 0.99]  # 98%, 98.5%, 99%
    
    for i, point in enumerate(sample_points):
        frame_num = int(total_frames * point)
        time_min = frame_num / fps / 60
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if ret:
            filename = f"credits_sample_{i+1}_{point*100:.1f}pct_{time_min:.1f}min.png"
            cv2.imwrite(filename, frame)
            print(f"   💾 {filename}")
    
    cap.release()
    print(f"✅ Sample frames extracted - please check if they contain readable credits")

def main():
    video_path = "F:\\diskripperOutput\\Back to the future (1985).mkv"
    
    if not os.path.exists(video_path):
        print(f"❌ Test video not found: {video_path}")
        return
    
    extract_credits_samples(video_path)

if __name__ == "__main__":
    main()
