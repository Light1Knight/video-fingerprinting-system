#!/usr/bin/env python3
"""
Test the improved photofinish method with adaptive frame rate sampling.
This mirrors the updated C# MetadataIdentificationService logic.
"""

import cv2
import numpy as np
import os
import subprocess
import time

def get_video_info(video_path):
    """
    Get video duration and frame rate using FFprobe (same as C# code).
    """
    try:
        # Get duration
        duration_cmd = [
            "ffprobe", "-v", "quiet", 
            "-show_entries", "format=duration", 
            "-of", "default=noprint_wrappers=1:nokey=1", 
            video_path
        ]
        
        duration_result = subprocess.run(duration_cmd, capture_output=True, text=True)
        duration = float(duration_result.stdout.strip())
        
        # Get frame rate  
        fps_cmd = [
            "ffprobe", "-v", "quiet",
            "-show_entries", "stream=r_frame_rate",
            "-select_streams", "v:0",
            "-of", "csv=p=0",
            video_path
        ]
        
        fps_result = subprocess.run(fps_cmd, capture_output=True, text=True)
        fps_str = fps_result.stdout.strip()
        
        if '/' in fps_str:
            num, den = fps_str.split('/')
            fps = float(num) / float(den)
        else:
            fps = float(fps_str)
            
        return duration, fps
        
    except Exception as e:
        print(f"❌ Error getting video info: {e}")
        return None, None

def detect_credits_start_precise(video_path):
    """
    Simplified credits detection - for this test we'll use the known frame from previous testing.
    In real implementation this would use the full two-phase detection.
    """
    # We know from previous testing that credits start at frame 201157
    _, fps = get_video_info(video_path)
    if fps:
        credits_start_time = 201157 / fps
        print(f"🎯 Using known credits start: {credits_start_time/60:.1f} minutes (frame 201157)")
        return credits_start_time
    return None

def determine_target_fps(credits_duration):
    """
    Determine optimal frame rate based on credits duration (same logic as C# code).
    """
    if credits_duration < 180:  # < 3 minutes
        return 20  # High quality for short credits
    elif credits_duration < 360:  # 3-6 minutes  
        return 15  # Good balance
    else:  # > 6 minutes
        return 12  # Manage file size for long credits

def create_improved_photofinish(video_path):
    """
    Create photofinish composite using the improved method with adaptive frame rate.
    """
    print("🎬 Creating Improved Photofinish Composite")
    print("=" * 45)
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return None
    
    # Get video information
    total_duration, fps = get_video_info(video_path)
    if not total_duration or not fps:
        print("❌ Could not get video information")
        return None
        
    print(f"📊 Video: {total_duration/60:.1f}min, {fps:.2f}fps")
    
    # Detect credits start time
    credits_start_time = detect_credits_start_precise(video_path)
    if not credits_start_time:
        print("❌ Could not detect credits start time")
        return None
    
    # Calculate credits duration
    credits_duration = total_duration - credits_start_time
    print(f"📏 Credits duration: {credits_duration/60:.1f} minutes")
    
    # Determine optimal frame rate
    target_fps = determine_target_fps(credits_duration)
    print(f"🎯 Using {target_fps}fps sampling for {credits_duration/60:.1f}min credits")
    
    # Estimate output characteristics
    estimated_scanlines = int(credits_duration * target_fps)
    estimated_size_mb = (1920 * estimated_scanlines * 3) / (1024 * 1024)
    
    print(f"📐 Estimated: {estimated_scanlines:,} scanlines, ~{estimated_size_mb:.1f}MB")
    
    # Create output filename
    output_file = f"improved_photofinish_{target_fps}fps.png"
    
    # Build FFmpeg command (same as C# code)
    ffmpeg_cmd = [
        "ffmpeg", "-y",  # Overwrite output
        "-ss", f"{credits_start_time:.2f}",  # Start at credits
        "-i", video_path,
        "-t", f"{credits_duration:.2f}",  # Duration of credits
        "-vf", f"crop=iw:1:0:ih-100,fps={target_fps}",  # Extract scanline at target fps
        output_file
    ]
    
    print(f"\n🔨 Running FFmpeg command:")
    print(f"   {' '.join(ffmpeg_cmd)}")
    
    # Run FFmpeg
    start_time = time.time()
    result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
    elapsed_time = time.time() - start_time
    
    if result.returncode == 0 and os.path.exists(output_file):
        # Get actual file info
        file_size = os.path.getsize(output_file)
        
        # Get image dimensions
        img = cv2.imread(output_file)
        if img is not None:
            height, width = img.shape[:2]
            
            print(f"\n✅ SUCCESS!")
            print(f"📂 Created: {output_file}")
            print(f"📊 File size: {file_size:,} bytes ({file_size/1024/1024:.1f} MB)")
            print(f"📐 Dimensions: {width}x{height} pixels")
            print(f"🎞️ Actual scanlines: {height:,}")
            print(f"⏱️ Processing time: {elapsed_time:.1f} seconds")
            print(f"🎯 Sampling rate: {height/credits_duration:.1f} scanlines/second")
            
            # Compare with old method
            old_scanlines = int(credits_duration * 2)  # Old method used 2fps
            improvement = height / old_scanlines if old_scanlines > 0 else 0
            
            print(f"\n📈 Improvement vs old method:")
            print(f"   Old (2fps): {old_scanlines:,} scanlines")
            print(f"   New ({target_fps}fps): {height:,} scanlines")
            print(f"   Improvement: {improvement:.1f}x more text coverage!")
            
            return output_file
        
    else:
        print(f"\n❌ FAILED!")
        print(f"FFmpeg stdout: {result.stdout}")
        print(f"FFmpeg stderr: {result.stderr}")
        return None

def test_ocr_on_improved_composite(composite_file):
    """
    Test OCR on the improved composite (if Tesseract is available).
    """
    if not composite_file or not os.path.exists(composite_file):
        return
        
    print(f"\n📝 Testing OCR on Improved Composite")
    print("-" * 35)
    
    try:
        # Try to run Tesseract
        ocr_cmd = ["tesseract", composite_file, "stdout", "-l", "eng", "--psm", "6"]
        result = subprocess.run(ocr_cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            text = result.stdout
            
            # Analyze results
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            readable_lines = [line for line in lines if len(line) >= 3 and any(c.isalpha() for c in line)]
            potential_names = [line for line in readable_lines if len(line.split()) >= 2 and any(word[0].isupper() for word in line.split() if word)]
            
            print(f"📄 Total characters: {len(text):,}")
            print(f"📝 Readable lines: {len(readable_lines):,}")
            print(f"👤 Potential names: {len(potential_names):,}")
            
            if readable_lines:
                print(f"\n📋 Sample readable text:")
                for i, line in enumerate(readable_lines[:5]):
                    print(f"   {i+1}. {line}")
            
            if potential_names:
                print(f"\n👥 Sample potential names:")
                for i, name in enumerate(potential_names[:5]):
                    print(f"   {i+1}. {name}")
                    
            # Quality assessment
            if len(readable_lines) > 50 and len(potential_names) > 10:
                print(f"\n✅ EXCELLENT: High quality text extraction - ready for movie identification!")
            elif len(readable_lines) > 20 and len(potential_names) > 5:
                print(f"\n✅ GOOD: Decent text extraction - should work for identification")
            else:
                print(f"\n⚠️ FAIR: Some text extracted - may need further tuning")
                
        else:
            print(f"❌ Tesseract failed: {result.stderr}")
            
    except subprocess.TimeoutExpired:
        print(f"⏱️ OCR timed out (composite too large)")
    except FileNotFoundError:
        print(f"⚠️ Tesseract not installed - skipping OCR test")
    except Exception as e:
        print(f"❌ OCR error: {e}")

def main():
    """
    Main test function.
    """
    print("🧪 Improved Photofinish Test")
    print("============================")
    
    # Try to find a video file
    test_videos = [
        "sample_videos/Back to the future (1985).mkv",
        "Back to the future (1985).mkv",
        # Add other potential paths here
    ]
    
    video_path = None
    for path in test_videos:
        if os.path.exists(path):
            video_path = path
            break
    
    if not video_path:
        print("❌ No test video found. Please ensure you have a video file available.")
        print("💡 Expected: 'Back to the future (1985).mkv' or similar")
        return
    
    print(f"🎥 Using video: {video_path}")
    
    # Create improved photofinish composite
    composite_file = create_improved_photofinish(video_path)
    
    # Test OCR if composite was created
    if composite_file:
        test_ocr_on_improved_composite(composite_file)
        
        print(f"\n✅ Test complete!")
        print(f"📁 Generated file: {composite_file}")
        print(f"💡 This demonstrates the improved frame sampling for readable credits.")
    else:
        print(f"\n❌ Test failed - could not create composite")

if __name__ == "__main__":
    main()
