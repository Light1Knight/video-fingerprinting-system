#!/usr/bin/env python3
"""
Run the improved photofinish method directly on Back to the Future.
Uses the new 15fps sampling rate for readable credits.
"""

import subprocess
import os
import time

def run_improved_photofinish():
    """
    Run the improved photofinish method with 15fps sampling.
    """
    print("🎬 Running Improved Photofinish on Back to the Future")
    print("=" * 55)
    
    # Video file path (try different locations)
    video_paths = [
        "F:/diskripperOutput/Back to the future (1985).mkv",
        "sample_videos/Back to the future (1985).mkv",
        "Back to the future (1985).mkv",
        "../Back to the future (1985).mkv",
        "C:/Users/Jeesss/Desktop/Back to the future (1985).mkv"
    ]
    
    video_path = None
    for path in video_paths:
        if os.path.exists(path):
            video_path = path
            break
    
    if not video_path:
        print("❌ Back to the Future video file not found!")
        print("💡 Please place the video file in one of these locations:")
        for path in video_paths:
            print(f"   • {path}")
        return None
    
    print(f"✅ Found video: {video_path}")
    
    # Use known precise credits start time (from previous testing)
    credits_start_time = 6712.2  # seconds (111.87 minutes)
    credits_duration = 252.0     # seconds (4.2 minutes)
    
    print(f"🎯 Credits start: {credits_start_time/60:.1f} minutes")
    print(f"📏 Credits duration: {credits_duration/60:.1f} minutes")
    
    # Output file
    output_file = "improved_photofinish_15fps.png"
    
    # NEW IMPROVED FFmpeg command with 15fps
    # Note: Video is 720x480, so we extract scanline from y=380 (100px from bottom)
    ffmpeg_cmd = [
        "ffmpeg", "-y",  # Overwrite output
        "-ss", f"{credits_start_time:.2f}",  # Start at precise credits time
        "-i", video_path,
        "-t", f"{credits_duration:.2f}",     # Duration of credits
        "-vf", "crop=720:1:0:380,fps=15",    # Extract scanline at y=380 with 15fps
        output_file
    ]
    
    print(f"\n🔨 Running NEW FFmpeg command (15fps sampling):")
    print(f"   {' '.join(ffmpeg_cmd)}")
    print(f"\n⏳ Processing... (this will take a moment)")
    
    # Run the command
    start_time = time.time()
    try:
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, timeout=300)  # 5 min timeout
        elapsed_time = time.time() - start_time
        
        if result.returncode == 0 and os.path.exists(output_file):
            # Success! Analyze the result
            file_size = os.path.getsize(output_file)
            
            print(f"\n✅ SUCCESS! Created improved photofinish composite")
            print(f"📂 File: {output_file}")
            print(f"📊 Size: {file_size:,} bytes ({file_size/1024/1024:.1f} MB)")
            print(f"⏱️ Processing time: {elapsed_time:.1f} seconds")
            
            # Calculate improvement
            estimated_scanlines = int(credits_duration * 15)  # 15 fps
            old_scanlines = int(credits_duration * 2)         # old 2 fps
            improvement = estimated_scanlines / old_scanlines
            
            print(f"\n📈 IMPROVEMENT ANALYSIS:")
            print(f"   🔴 Old method (2fps): ~{old_scanlines:,} scanlines")
            print(f"   🟢 New method (15fps): ~{estimated_scanlines:,} scanlines")
            print(f"   🚀 Improvement: {improvement:.1f}x more text coverage!")
            
            # Show file details
            try:
                import cv2
                img = cv2.imread(output_file)
                if img is not None:
                    height, width = img.shape[:2]
                    print(f"   📐 Actual dimensions: {width}x{height} pixels")
                    print(f"   🎞️ Actual scanlines: {height:,}")
                    actual_fps = height / credits_duration
                    print(f"   📊 Effective sampling rate: {actual_fps:.1f} fps")
            except ImportError:
                print("   (Install cv2 to see image dimensions)")
            
            return output_file
            
        else:
            print(f"\n❌ FAILED!")
            print(f"Return code: {result.returncode}")
            if result.stdout:
                print(f"STDOUT: {result.stdout}")
            if result.stderr:
                print(f"STDERR: {result.stderr}")
            return None
            
    except subprocess.TimeoutExpired:
        print(f"\n⏱️ TIMEOUT after 5 minutes")
        print("💡 The video file might be too large or corrupted")
        return None
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return None

def compare_with_old_method():
    """
    Show comparison with the old method.
    """
    print(f"\n📊 COMPARISON: Old vs New Method")
    print("=" * 40)
    
    credits_duration = 252.0  # 4.2 minutes
    
    methods = [
        {"name": "🔴 OLD METHOD", "fps": 2, "description": "Original sparse sampling"},
        {"name": "🟢 NEW METHOD", "fps": 15, "description": "Improved readable sampling"}
    ]
    
    for method in methods:
        scanlines = int(credits_duration * method["fps"])
        coverage = (method["fps"] / 24.0) * 100  # % coverage of 24fps source
        
        print(f"\n{method['name']}:")
        print(f"   📝 {method['description']}")
        print(f"   🎞️ Frame rate: {method['fps']} fps")
        print(f"   📐 Scanlines: {scanlines:,}")
        print(f"   📊 Coverage: {coverage:.1f}% of original frames")
        
        if method["fps"] == 15:
            old_scanlines = int(credits_duration * 2)
            improvement = scanlines / old_scanlines
            print(f"   🚀 Improvement: {improvement:.1f}x more text for OCR!")

def main():
    """
    Main function to run the improved photofinish test.
    """
    print("🧪 IMPROVED PHOTOFINISH TEST")
    print("============================")
    
    # Run the improved photofinish
    output_file = run_improved_photofinish()
    
    # Show comparison
    compare_with_old_method()
    
    if output_file:
        print(f"\n✅ TEST COMPLETE!")
        print(f"📁 Generated: {output_file}")
        print(f"💡 This composite should have much more readable text!")
        print(f"🔍 Open the file to see the dramatic improvement in text density.")
    else:
        print(f"\n❌ TEST FAILED!")
        print("💡 Make sure Back to the Future video file is available and FFmpeg is installed.")

if __name__ == "__main__":
    main()
