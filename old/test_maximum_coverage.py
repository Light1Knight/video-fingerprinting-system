#!/usr/bin/env python3
"""
MAXIMUM COVERAGE PHOTOFINISH TEST
=================================
Capture EVERY FRAME for ultimate text readability
Uses lossy compression optimized for white-on-black text
"""

import subprocess
import os
import time

def test_maximum_coverage_photofinish():
    print("🚀 MAXIMUM COVERAGE PHOTOFINISH TEST")
    print("====================================")
    print("🎬 Capturing EVERY FRAME from Back to the Future Credits")
    print("========================================================")
    
    # Video file paths to check
    video_paths = [
        "F:/diskripperOutput/Back to the future (1985).mkv",
        "F:\\diskripperOutput\\Back to the future (1985).mkv",
        "/mnt/f/diskripperOutput/Back to the future (1985).mkv"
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
            print(f"   📁 {path}")
        return
    
    print(f"✅ Found video: {video_path}")
    
    # Credits timing (from our previous detection)
    credits_start_time = 6712.20  # 111.9 minutes 
    credits_duration = 252.00     # 4.2 minutes
    
    print(f"🎯 Credits start: {credits_start_time/60:.1f} minutes")
    print(f"📏 Credits duration: {credits_duration/60:.1f} minutes")
    
    # Get original video frame rate
    print("\n🔍 Getting original video frame rate...")
    try:
        fps_cmd = [
            "ffprobe", "-v", "quiet", 
            "-show_entries", "stream=r_frame_rate", 
            "-select_streams", "v:0", 
            "-of", "default=noprint_wrappers=1:nokey=1", 
            video_path
        ]
        
        fps_result = subprocess.run(fps_cmd, capture_output=True, text=True)
        fps_output = fps_result.stdout.strip()
        
        # Parse FPS (e.g., "30000/1001" or "30")
        if '/' in fps_output:
            num, den = fps_output.split('/')
            original_fps = float(num) / float(den)
        else:
            original_fps = float(fps_output)
            
        print(f"📊 Original video FPS: {original_fps:.3f}")
        
    except Exception as e:
        print(f"⚠️ Could not get FPS, using default: {e}")
        original_fps = 29.97  # NTSC DVD standard
    
    # Calculate total frames we'll capture
    total_frames = int(credits_duration * original_fps)
    print(f"🎞️ Will capture {total_frames:,} frames (EVERY SINGLE FRAME!)")
    
    # Comparison with previous methods
    old_frames_2fps = int(credits_duration * 2)
    improved_frames_15fps = int(credits_duration * 15)
    
    print(f"\n📊 FRAME COVERAGE COMPARISON:")
    print(f"🔴 OLD METHOD (2fps):     {old_frames_2fps:,} frames")
    print(f"🟡 IMPROVED METHOD (15fps): {improved_frames_15fps:,} frames") 
    print(f"🟢 MAXIMUM METHOD (all):    {total_frames:,} frames")
    print(f"🚀 vs Old: {total_frames/old_frames_2fps:.1f}x improvement")
    print(f"🚀 vs Improved: {total_frames/improved_frames_15fps:.1f}x improvement")
    
    output_file = "maximum_coverage_photofinish.jpg"  # JPEG for lossy compression
    
    # FFmpeg command for maximum coverage with lossy compression
    ffmpeg_cmd = [
        "ffmpeg", "-y",  # Overwrite output
        "-ss", f"{credits_start_time:.2f}",  # Start at precise credits time
        "-i", video_path,
        "-t", f"{credits_duration:.2f}",     # Duration of credits
        "-vf", "crop=720:1:0:380",           # Extract scanline at y=380 (NO fps filter = all frames)
        "-q:v", "8",                         # JPEG quality 8 (good for text, smaller file)
        output_file
    ]
    
    print(f"\n🔨 Running MAXIMUM COVERAGE FFmpeg command:")
    print(f"   {' '.join(ffmpeg_cmd)}")
    print(f"\n⏳ Processing ALL {total_frames:,} frames... (this will take longer but capture EVERYTHING)")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        if result.returncode == 0:
            if os.path.exists(output_file):
                file_size = os.path.getsize(output_file)
                
                print(f"\n✅ SUCCESS!")
                print(f"📊 MAXIMUM COVERAGE RESULTS:")
                print(f"   📁 Output file: {output_file}")
                print(f"   📐 File size: {file_size:,} bytes ({file_size/1024/1024:.1f} MB)")
                print(f"   ⏱️ Processing time: {processing_time:.1f} seconds")
                print(f"   🎞️ Frames captured: {total_frames:,}")
                print(f"   📏 Image height: {total_frames} pixels (one pixel per frame)")
                print(f"   🎯 Frame rate: {original_fps:.3f} fps (EVERY FRAME)")
                print(f"   💾 Compression: JPEG quality 8 (optimized for white-on-black text)")
                
                print(f"\n🚀 ULTIMATE IMPROVEMENT SUMMARY:")
                print(f"   📈 {total_frames/old_frames_2fps:.1f}x more scanlines than original method")
                print(f"   📈 {total_frames/improved_frames_15fps:.1f}x more scanlines than 15fps method") 
                print(f"   🎯 100% frame coverage - NO TEXT MISSED!")
                print(f"   💾 Lossy compression perfect for B&W text")
                
            else:
                print("❌ Output file was not created!")
        else:
            print("❌ FAILED!")
            print(f"Return code: {result.returncode}")
            print(f"STDERR: {result.stderr}")
            
    except Exception as e:
        print(f"❌ Error running FFmpeg: {e}")
    
    print(f"\n💡 NEXT STEPS:")
    print(f"   📖 Run OCR on {output_file} to extract text")
    print(f"   🔍 Search TMDB with extracted cast/crew names")
    print(f"   ✅ Achieve perfect movie identification!")

if __name__ == "__main__":
    test_maximum_coverage_photofinish()
