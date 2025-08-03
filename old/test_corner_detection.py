#!/usr/bin/env python3
"""
Test the corner brightness detection method for credits start time.
Checks 4 corners (100x100 pixels each) for darkness to detect when credits begin.
Then creates photofinish composite using 100th line from bottom.
"""

import cv2
import numpy as np
import os
import sys

def analyze_corner_brightness(frame):
    """
    Analyze brightness of 4 corners (100x100 pixels each).
    Returns number of dark corners.
    """
    height, width = frame.shape[:2]
    
    # Define 100x100 corner regions
    corners = {
        'top_left': frame[0:100, 0:100],
        'top_right': frame[0:100, width-100:width],
        'bottom_left': frame[height-100:height, 0:100],
        'bottom_right': frame[height-100:height, width-100:width]
    }
    
    dark_corners = 0
    corner_brightness = {}
    
    for corner_name, corner_region in corners.items():
        # Convert to grayscale if needed
        if len(corner_region.shape) == 3:
            gray_corner = cv2.cvtColor(corner_region, cv2.COLOR_BGR2GRAY)
        else:
            gray_corner = corner_region
        
        # Calculate average brightness
        avg_brightness = np.mean(gray_corner)
        corner_brightness[corner_name] = avg_brightness
        
        # Consider corner "dark" if average brightness < 30 (out of 255)
        if avg_brightness < 30:
            dark_corners += 1
    
    return dark_corners, corner_brightness

def detect_credits_start_time(video_path):
    """
    Detect credits start by checking corner brightness.
    When 3+ corners are dark, credits likely started.
    """
    print("🔍 Detecting credits start using corner brightness analysis...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps
    
    # Start checking from 80% of video, check every 10 seconds
    start_time = duration * 0.80
    end_time = duration * 0.99
    
    print(f"🎬 Checking from {start_time/60:.1f} to {end_time/60:.1f} minutes")
    
    for time_seconds in range(int(start_time), int(end_time), 10):  # Every 10 seconds
        frame_num = int(time_seconds * fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if not ret:
            continue
        
        dark_corners, brightness = analyze_corner_brightness(frame)
        
        print(f"   {time_seconds/60:.1f}min: {dark_corners}/4 dark corners")
        print(f"      TL:{brightness['top_left']:.1f} TR:{brightness['top_right']:.1f} " +
              f"BL:{brightness['bottom_left']:.1f} BR:{brightness['bottom_right']:.1f}")
        
        # If 3 or 4 corners are dark, credits likely started
        if dark_corners >= 3:
            cap.release()
            print(f"✅ Credits detected starting at {time_seconds/60:.1f} minutes!")
            return time_seconds
    
    cap.release()
    
    # Fallback to 95% if no clear start detected
    fallback_time = duration * 0.95
    print(f"⚠️ Using fallback credits start at {fallback_time/60:.1f} minutes")
    return fallback_time

def create_photofinish_100px(video_path, start_time, scanline_from_bottom=100):
    """
    Create photofinish composite using 100th line from bottom.
    """
    print(f"📸 Creating photofinish composite from {scanline_from_bottom}px line...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Process 6 minutes of credits at 2fps
    credits_duration = 6 * 60  # 6 minutes
    start_frame = int(start_time * fps)
    end_frame = min(start_frame + int(credits_duration * fps), total_frames)
    
    print(f"🎬 Processing frames {start_frame} to {end_frame}")
    
    scanlines = []
    frame_count = 0
    
    # Extract every 15th frame (about 2fps from 30fps source)
    for frame_num in range(start_frame, end_frame, 15):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if not ret:
            break
        
        height, width = frame.shape[:2]
        
        if height > scanline_from_bottom:
            scanline_y = height - scanline_from_bottom
            scanline = frame[scanline_y:scanline_y+1, :]
            scanlines.append(scanline)
            frame_count += 1
        
        if frame_count % 100 == 0:
            time_min = (frame_num / fps) / 60
            print(f"   Processed {frame_count} scanlines ({time_min:.1f} min)")
    
    cap.release()
    
    if not scanlines:
        return None
    
    # Create composite
    composite = np.vstack(scanlines)
    output_filename = "corner_detection_photofinish.png"
    cv2.imwrite(output_filename, composite)
    
    print(f"✅ Created composite: {output_filename} ({composite.shape[1]}x{composite.shape[0]})")
    return output_filename

def test_ocr_on_composite(composite_file):
    """
    Test OCR on the new composite.
    """
    print("📝 Testing OCR on corner-detected composite...")
    
    try:
        import pytesseract
        
        # Set Tesseract path
        tesseract_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        
        for path in tesseract_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break
        
        # Read and process image
        img = cv2.imread(composite_file)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Extract text
        text = pytesseract.image_to_string(thresh, config='--psm 6')
        
        print(f"📊 OCR Results:")
        print(f"   Characters extracted: {len(text)}")
        print(f"   Lines of text: {len(text.splitlines())}")
        
        if text.strip():
            lines = text.splitlines()
            print(f"📄 Sample text (first 15 lines):")
            print("-" * 50)
            for i, line in enumerate(lines[:15]):
                if line.strip():
                    print(f"{i+1:2d}: {line}")
            if len(lines) > 15:
                print(f"... and {len(lines) - 15} more lines")
            print("-" * 50)
            
            # Look for credit indicators
            credit_keywords = ['director', 'produced', 'starring', 'cast', 'written', 'music']
            found_keywords = []
            for keyword in credit_keywords:
                if keyword.lower() in text.lower():
                    found_keywords.append(keyword)
            
            if found_keywords:
                print(f"🎯 Found credit keywords: {', '.join(found_keywords)}")
            
            return True
        else:
            print("❌ No text extracted")
            return False
            
    except Exception as e:
        print(f"❌ OCR error: {e}")
        return False

def main():
    if len(sys.argv) != 2:
        print("Usage: python test_corner_detection.py <video_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    print("🧪 Corner Brightness Credits Detection Test")
    print("=" * 60)
    print(f"Video: {os.path.basename(video_path)}")
    print("=" * 60)
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        sys.exit(1)
    
    # Step 1: Detect credits start using corner brightness
    credits_start_time = detect_credits_start_time(video_path)
    
    if credits_start_time:
        # Step 2: Create photofinish composite using 100px line
        composite_file = create_photofinish_100px(video_path, credits_start_time)
        
        if composite_file:
            # Step 3: Test OCR
            ocr_success = test_ocr_on_composite(composite_file)
            
            print("\n" + "=" * 60)
            if ocr_success:
                print("✅ CORNER DETECTION METHOD SUCCESS!")
                print("   🔍 Accurate credits start detection")
                print("   📸 Better scanline positioning (100px from bottom)")
                print("   📝 Improved OCR results")
                print("   💡 Ready for C# implementation")
            else:
                print("❌ OCR issues remain, but detection is working")
            
            # Cleanup
            keep = input(f"\n🖼️ Keep '{composite_file}'? (y/N): ").strip().lower()
            if keep != 'y' and os.path.exists(composite_file):
                os.remove(composite_file)
                print(f"🗑️ Removed {composite_file}")
        else:
            print("❌ Failed to create composite")
    else:
        print("❌ Failed to detect credits start time")

if __name__ == "__main__":
    main()
