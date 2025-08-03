#!/usr/bin/env python3
"""
Basic test to see if we can extract frames from video end credits.
This test only requires OpenCV and doesn't need OCR libraries.
"""

import cv2
import os
import sys

def basic_credits_test(video_path):
    """Basic test to extract frames from video credits section."""
    print(f"🎬 Basic Credits Test: {os.path.basename(video_path)}")
    print("=" * 50)
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return False
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video file")
        return False
    
    # Get video info
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration_minutes = (total_frames / fps) / 60 if fps > 0 else 0
    
    print(f"📊 Video Info:")
    print(f"   🎞️ Total frames: {total_frames:,}")
    print(f"   ⏱️ FPS: {fps:.2f}")
    print(f"   🕐 Duration: {duration_minutes:.1f} minutes")
    
    # Extract frames from last 15% (where credits usually are)
    credits_start = int(total_frames * 0.85)
    print(f"\n📸 Extracting frames from credits section:")
    print(f"   🎯 Starting at frame {credits_start:,} ({(credits_start/fps/60):.1f} minutes in)")
    
    # Extract a few sample frames
    sample_count = 5
    frame_step = max(1, (total_frames - credits_start) // sample_count)
    
    frames_saved = []
    for i in range(sample_count):
        frame_num = credits_start + (i * frame_step)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if ret:
            timestamp_min = frame_num / fps / 60
            filename = f"credits_sample_{i+1}_{timestamp_min:.1f}min.png"
            cv2.imwrite(filename, frame)
            frames_saved.append(filename)
            print(f"   💾 Saved: {filename}")
        else:
            print(f"   ❌ Failed to extract frame at {frame_num}")
    
    cap.release()
    
    print(f"\n✅ Extracted {len(frames_saved)} sample frames from credits")
    print(f"📁 Check these files manually to see if they contain readable credits")
    
    # Basic analysis of the frames
    print(f"\n🔍 Basic Frame Analysis:")
    for filename in frames_saved:
        if os.path.exists(filename):
            frame = cv2.imread(filename)
            height, width = frame.shape[:2]
            
            # Convert to grayscale and analyze
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Check if frame has text-like characteristics
            # (high contrast areas that might be text)
            _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            white_pixels = cv2.countNonZero(binary)
            white_percentage = (white_pixels / (height * width)) * 100
            
            print(f"   📄 {filename}:")
            print(f"      📐 Size: {width}x{height}")
            print(f"      ⚪ White pixels: {white_percentage:.1f}%")
            
            # A good credits frame typically has 10-30% white pixels (text on dark background)
            if 5 < white_percentage < 50:
                print(f"      ✅ Looks like it might contain text!")
            else:
                print(f"      ❓ May not contain readable text")
    
    return len(frames_saved) > 0

def main():
    print("🧪 Basic Credits Extraction Test")
    print("This test checks if we can extract frames from the credits section")
    print("=" * 60)
    
    if len(sys.argv) < 2:
        # List available sample videos
        sample_dir = "sample_videos"
        if os.path.exists(sample_dir):
            videos = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.mp4', '.mkv', '.avi'))]
            if videos:
                print(f"📁 Found sample videos in {sample_dir}:")
                for video in videos:
                    print(f"   🎬 {video}")
                print(f"\nUsage: python test_basic_credits.py sample_videos/{videos[0]}")
            else:
                print(f"❌ No video files found in {sample_dir}")
        else:
            print("Usage: python test_basic_credits.py <video_file>")
        return
    
    video_path = sys.argv[1]
    
    try:
        success = basic_credits_test(video_path)
        
        print(f"\n" + "=" * 60)
        if success:
            print("🎉 SUCCESS: Frame extraction works!")
            print("📋 Next steps:")
            print("   1. Check the saved frames manually")
            print("   2. If they show credits, install OCR: pip install pytesseract")
            print("   3. Run the full OCR test: python test_credits_feasibility.py")
        else:
            print("❌ FAILED: Could not extract frames")
            print("💡 Try with a different video file")
        
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Clean up frames after showing them
    try:
        input(f"\nPress Enter to clean up test frames...")
        for i in range(1, 6):
            filename = f"credits_sample_{i}_*.png"
            import glob
            for file in glob.glob(f"credits_sample_{i}_*.png"):
                os.remove(file)
                print(f"🗑️ Removed {file}")
    except:
        pass

if __name__ == "__main__":
    main()
