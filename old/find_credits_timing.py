#!/usr/bin/env python3
"""
Manual credits finder - extracts frames at different time points to find the actual credits.
"""

import cv2
import os

def find_credits_timing(video_path):
    """Find when the actual credits appear in the video."""
    print(f"🔍 Finding credits timing in: {os.path.basename(video_path)}")
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video file")
        return
    
    # Get video info
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration_minutes = (total_frames / fps) / 60 if fps > 0 else 0
    
    print(f"📊 Video: {duration_minutes:.1f} minutes, {total_frames:,} frames, {fps:.2f} FPS")
    
    # Try different percentages to find credits
    test_points = [
        (80, "80% - Movie ending"),
        (85, "85% - Credits might start"),
        (90, "90% - Definitely credits"),  
        (95, "95% - End credits"),
        (98, "98% - Final credits"),
        (99, "99% - Very end")
    ]
    
    for percentage, description in test_points:
        frame_num = int(total_frames * (percentage / 100))
        timestamp_min = frame_num / fps / 60
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if ret:
            filename = f"timing_test_{percentage:02d}pct_{timestamp_min:.1f}min.png"
            cv2.imwrite(filename, frame)
            print(f"   💾 {description}: {filename} (at {timestamp_min:.1f} min)")
        else:
            print(f"   ❌ Failed to extract frame at {percentage}%")
    
    cap.release()
    
    print(f"\n✅ Extracted timing test frames")
    print(f"📁 Check these files manually to see which ones show credits:")
    print(f"   - Look for scrolling text with cast/crew names")
    print(f"   - Credits usually show white text on black background")
    print(f"   - May have movie title, director, cast list, etc.")
    
    return True

def main():
    print("🎬 Credits Timing Finder")
    print("This extracts frames at different points to find where credits actually appear")
    print("=" * 80)
    
    video_path = "F:\\diskripperOutput\\Back to the future (1985).mkv"
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    find_credits_timing(video_path)
    
    print(f"\n📋 Next steps:")
    print(f"   1. Open the generated PNG files")
    print(f"   2. Find which percentage actually shows credits")
    print(f"   3. Note the time when credits start")
    print(f"   4. We'll adjust our extraction timing accordingly")
    
    input(f"\nPress Enter to continue...")

if __name__ == "__main__":
    main()
