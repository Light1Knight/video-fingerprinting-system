#!/usr/bin/env python3
"""
FIXED MAXIMUM COVERAGE PHOTOFINISH TEST
=======================================
Two-step process: 1) Create intermediate video, 2) Stack all frames
Uses lossy compression optimized for white-on-black text
"""

import subprocess
import os
import time

def test_fixed_maximum_coverage_photofinish():
    print("🔧 FIXED MAXIMUM COVERAGE PHOTOFINISH TEST")
    print("==========================================")
    print("🎬 Two-Step Process: Video → Frame Stacking")
    print("============================================")
    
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
    
    # Output files
    temp_video_file = "maximum_coverage_temp.mp4"
    final_composite_file = "maximum_coverage_fixed.jpg"
    
    print(f"\n🔧 STEP 1: Create intermediate video with cropped scanlines")
    
    # Step 1: Create intermediate video with all frames
    video_cmd = [
        "ffmpeg", "-y",  # Overwrite output
        "-ss", f"{credits_start_time:.2f}",  # Start at precise credits time
        "-i", video_path,
        "-t", f"{credits_duration:.2f}",     # Duration of credits
        "-vf", "crop=720:5:0:375",           # Extract 5-pixel height scanline at y=375
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",  # High quality H.264
        "-an",                               # No audio
        temp_video_file
    ]
    
    print(f"   📹 {' '.join(video_cmd)}")
    
    start_time = time.time()
    
    try:
        print(f"\n⏳ Creating intermediate video...")
        result1 = subprocess.run(video_cmd, capture_output=True, text=True)
        
        if result1.returncode != 0 or not os.path.exists(temp_video_file):
            print(f"❌ STEP 1 FAILED!")
            print(f"Return code: {result1.returncode}")
            print(f"STDERR: {result1.stderr}")
            return
        
        temp_size = os.path.getsize(temp_video_file)
        print(f"✅ Step 1 complete: {temp_video_file} ({temp_size:,} bytes)")
        
        print(f"\n🔧 STEP 2: Stack all {total_frames:,} frames vertically")
        
        # Step 2: Extract all frames and stack them vertically
        composite_cmd = [
            "ffmpeg", "-y",  # Overwrite output
            "-i", temp_video_file,
            "-vf", f"tile=1x{total_frames}:nb_frames={total_frames}:padding=0",  # Stack vertically
            "-q:v", "8",     # JPEG quality 8
            final_composite_file
        ]
        
        print(f"   🖼️ {' '.join(composite_cmd)}")
        print(f"\n⏳ Stacking {total_frames:,} frames into photofinish composite...")
        
        result2 = subprocess.run(composite_cmd, capture_output=True, text=True)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Cleanup intermediate video
        try:
            os.remove(temp_video_file)
            print(f"🧹 Cleaned up intermediate video")
        except:
            pass
        
        if result2.returncode == 0 and os.path.exists(final_composite_file):
            file_size = os.path.getsize(final_composite_file)
            
            print(f"\n🎉 SUCCESS!")
            print(f"📊 MAXIMUM COVERAGE RESULTS:")
            print(f"   📁 Output file: {final_composite_file}")
            print(f"   📐 File size: {file_size:,} bytes ({file_size/1024/1024:.1f} MB)")
            print(f"   ⏱️ Processing time: {processing_time:.1f} seconds")
            print(f"   🎞️ Frames captured: {total_frames:,}")
            print(f"   📏 Expected image height: {total_frames * 5} pixels")
            print(f"   🎯 Frame rate: {original_fps:.3f} fps (EVERY FRAME)")
            print(f"   💾 Compression: JPEG quality 8 (optimized for white-on-black text)")
            
            # Comparison with previous methods
            old_frames_2fps = int(credits_duration * 2)
            improved_frames_15fps = int(credits_duration * 15)
            
            print(f"\n🚀 ULTIMATE IMPROVEMENT SUMMARY:")
            print(f"   📈 {total_frames/old_frames_2fps:.1f}x more scanlines than original 2fps method")
            print(f"   📈 {total_frames/improved_frames_15fps:.1f}x more scanlines than 15fps method") 
            print(f"   🎯 100% frame coverage - NO TEXT MISSED!")
            print(f"   💾 Two-step process avoids FFmpeg single-image limitations")
            
        else:
            print(f"❌ STEP 2 FAILED!")
            print(f"Return code: {result2.returncode}")
            print(f"STDERR: {result2.stderr}")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        # Cleanup on error
        try:
            if os.path.exists(temp_video_file):
                os.remove(temp_video_file)
        except:
            pass
    
    print(f"\n💡 NEXT STEPS:")
    print(f"   📖 Run OCR on {final_composite_file} to extract text")
    print(f"   🔍 Search TMDB with extracted cast/crew names")
    print(f"   ✅ Achieve perfect movie identification!")

if __name__ == "__main__":
    test_fixed_maximum_coverage_photofinish()
