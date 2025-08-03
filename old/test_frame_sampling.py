#!/usr/bin/env python3
"""
Test improved photofinish method with higher frame rate for readable credits.
Tests different frame sampling rates to find the best balance between quality and file size.
"""

import cv2
import numpy as np
import pytesseract
import os

def test_improved_photofinish_sampling():
    """
    Test different frame sampling rates for photofinish credits.
    """
    video_path = "sample_videos/Back to the future (1985).mkv"
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return
    
    print("🎬 Testing Improved Photofinish Sampling")
    print("=" * 50)
    
    # Get video info
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video file")
        return
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps
    
    print(f"📊 Video: {duration/60:.1f}min, {fps:.1f}fps, {total_frames:,} frames")
    
    # Use precise credits start (from previous testing)
    credits_start_frame = 201157  # Frame where credits actually start
    credits_start_time = credits_start_frame / fps
    credits_duration = duration - credits_start_time
    
    print(f"🎯 Credits start: Frame {credits_start_frame:,} ({credits_start_time/60:.1f}min)")
    print(f"📏 Credits duration: {credits_duration/60:.1f} minutes")
    
    cap.release()
    
    # Test different sampling rates
    sampling_tests = [
        {"name": "Every 15th frame (Old Method)", "step": 15, "desc": "~1.6fps from 24fps source"},
        {"name": "Every 5th frame", "step": 5, "desc": "~4.8fps from 24fps source"},
        {"name": "Every 3rd frame", "step": 3, "desc": "~8fps from 24fps source"},
        {"name": "Every 2nd frame", "step": 2, "desc": "~12fps from 24fps source"},
        {"name": "Every frame", "step": 1, "desc": "Full 24fps - maximum quality"},
    ]
    
    for test in sampling_tests:
        print(f"\n🔍 Testing: {test['name']} ({test['desc']})")
        print("-" * 40)
        
        composite_file = create_photofinish_with_sampling(video_path, credits_start_frame, test['step'])
        
        if composite_file:
            # Get file size
            file_size = os.path.getsize(composite_file)
            print(f"📂 File size: {file_size:,} bytes ({file_size/1024/1024:.1f} MB)")
            
            # Test OCR quality
            text_quality = test_ocr_quality(composite_file)
            print(f"📝 OCR quality: {text_quality['readable_lines']} readable lines, {text_quality['total_chars']} characters")
            
            # Show sample text
            if text_quality.get('sample_text'):
                print(f"📄 Sample text: {text_quality['sample_text'][:100]}...")
            
            # Cleanup
            if os.path.exists(composite_file):
                os.remove(composite_file)
        else:
            print("❌ Failed to create composite")

def create_photofinish_with_sampling(video_path, start_frame, frame_step):
    """
    Create photofinish composite with specified frame sampling rate.
    """
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        scanlines = []
        frame_count = 0
        
        print(f"   Extracting frames from {start_frame:,} to {total_frames:,} (step={frame_step})")
        
        # Extract frames with specified step
        for frame_num in range(start_frame, total_frames, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            
            if not ret:
                break
            
            height, width = frame.shape[:2]
            
            if height > 100:
                scanline_y = height - 100  # 100px from bottom
                scanline = frame[scanline_y:scanline_y+1, :]
                scanlines.append(scanline)
                frame_count += 1
                
                # Progress indicator every 1000 frames
                if frame_count % 1000 == 0:
                    time_min = (frame_num / fps) / 60
                    print(f"   Progress: {frame_count:,} scanlines extracted ({time_min:.1f}min)")
        
        cap.release()
        
        if not scanlines:
            return None
        
        # Create composite
        composite = np.vstack(scanlines)
        output_filename = f"photofinish_step_{frame_step}.png"
        cv2.imwrite(output_filename, composite)
        
        print(f"   ✅ Created: {output_filename}")
        print(f"   📐 Dimensions: {composite.shape[1]}x{composite.shape[0]} pixels")
        print(f"   🎞️ Scanlines: {len(scanlines):,} ({len(scanlines)/60:.1f}min at 1 scanline/sec)")
        
        return output_filename
        
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return None

def test_ocr_quality(composite_file):
    """
    Test OCR quality on the composite image.
    """
    try:
        # Read the composite image
        image = cv2.imread(composite_file)
        if image is None:
            return {"readable_lines": 0, "total_chars": 0}
        
        # Convert to grayscale for better OCR
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Use Tesseract OCR
        text = pytesseract.image_to_string(gray, config='--psm 6')
        
        # Analyze quality
        lines = text.split('\n')
        readable_lines = 0
        total_chars = len(text.replace('\n', '').replace(' ', ''))
        
        for line in lines:
            line = line.strip()
            # Consider a line "readable" if it has at least 3 characters and looks like text
            if len(line) >= 3 and any(c.isalpha() for c in line):
                readable_lines += 1
        
        return {
            "readable_lines": readable_lines,
            "total_chars": total_chars,
            "sample_text": text[:200] + "..." if len(text) > 200 else text
        }
        
    except Exception as e:
        print(f"   ❌ OCR Error: {e}")
        return {"readable_lines": 0, "total_chars": 0}

def test_ffmpeg_equivalent():
    """
    Test what FFmpeg command would be equivalent to our improved sampling.
    """
    print(f"\n🎥 FFmpeg Equivalent Commands")
    print("=" * 50)
    
    video_path = "sample_videos/Back to the future (1985).mkv"
    credits_start_time = 201157 / 23.976  # Convert frame to seconds (assuming 23.976 fps)
    credits_duration = 4.2 * 60  # About 4.2 minutes of credits
    
    ffmpeg_tests = [
        {"fps": 2, "desc": "Original (too sparse)"},
        {"fps": 5, "desc": "Better sampling"},
        {"fps": 10, "desc": "Good sampling"},
        {"fps": 15, "desc": "High sampling (recommended)"},
        {"fps": 24, "desc": "Full frame rate (maximum quality)"},
    ]
    
    for test in ffmpeg_tests:
        fps = test['fps']
        desc = test['desc']
        
        print(f"\n📋 FFmpeg {fps}fps ({desc}):")
        print(f"   ffmpeg -ss {credits_start_time:.2f} -i \"{video_path}\" \\")
        print(f"          -t {credits_duration:.2f} \\")
        print(f"          -vf \"crop=iw:1:0:ih-100,fps={fps}\" \\")
        print(f"          -y photofinish_{fps}fps.png")
        
        # Estimate file size and quality
        estimated_lines = int(credits_duration * fps)
        estimated_size_mb = (1920 * estimated_lines * 3) / (1024 * 1024)  # Rough estimate
        
        print(f"   📐 Estimated: {estimated_lines:,} scanlines, ~{estimated_size_mb:.1f}MB")

if __name__ == "__main__":
    print("🧪 Improved Photofinish Sampling Test")
    print("=====================================")
    
    # Test different sampling rates
    test_improved_photofinish_sampling()
    
    # Show FFmpeg equivalents
    test_ffmpeg_equivalent()
    
    print(f"\n✅ Testing complete! Check the generated composite files.")
    print("💡 Recommendation: Use 'Every 2nd frame' or 'Every 3rd frame' for best balance of quality/size.")
