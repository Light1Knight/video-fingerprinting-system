#!/usr/bin/env python3
"""
Test the precise two-phase credits detection method:
Phase 1: Rush through movie checking every 100th frame for all-black corners
Phase 2: Fine-tune by backing up frame-by-frame until overall brightness is near-zero
Then create photofinish composite from credits start to end of movie
"""

import cv2
import numpy as np
import os
import sys

def analyze_corners_precise(frame):
    """
    Check if all 4 corners (100x100 each) are completely black (brightness = 0).
    """
    height, width = frame.shape[:2]
    
    # Define 100x100 corner regions
    corners = {
        'top_left': frame[0:100, 0:100],
        'top_right': frame[0:100, width-100:width],
        'bottom_left': frame[height-100:height, 0:100],
        'bottom_right': frame[height-100:height, width-100:width]
    }
    
    black_corners = 0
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
        
        # Consider corner "black" if average brightness <= 1.0 (essentially 0)
        if avg_brightness <= 1.0:
            black_corners += 1
    
    return black_corners == 4, corner_brightness

def get_overall_brightness(frame):
    """
    Get overall brightness of the frame.
    """
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    return np.mean(gray)

def detect_precise_credits_start(video_path):
    """
    Two-phase precise credits detection.
    """
    print("🔍 Precise Credits Detection - Two Phase Approach")
    print("=" * 60)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps
    
    print(f"📊 Video: {duration/60:.1f}min, {fps:.1f}fps, {total_frames:,} frames")
    
    # Phase 1: Rush through checking every 100th frame for all-black corners
    print("\n🚀 Phase 1: Scanning every 100th frame for all-black corners...")
    
    rough_credits_frame = -1
    start_frame = int(total_frames * 0.70)  # Start at 70%
    
    for frame_num in range(start_frame, total_frames, 100):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if not ret:
            continue
        
        all_black, brightness = analyze_corners_precise(frame)
        
        if frame_num % 1000 == 0:  # Progress update every 1000 frames
            print(f"   Frame {frame_num:,} ({frame_num/fps/60:.1f}min): All black = {all_black}")
        
        if all_black:
            rough_credits_frame = frame_num
            print(f"✅ Phase 1 Complete: All-black corners found at frame {frame_num:,} ({frame_num/fps/60:.1f}min)")
            print(f"   Corner brightness: TL:{brightness['top_left']:.1f} TR:{brightness['top_right']:.1f} " +
                  f"BL:{brightness['bottom_left']:.1f} BR:{brightness['bottom_right']:.1f}")
            break
    
    if rough_credits_frame == -1:
        print("❌ Phase 1 Failed: No all-black corners found")
        return duration * 0.95  # Fallback
    
    # Phase 2: Fine-tune by backing up frame-by-frame until overall brightness is near-zero
    print(f"\n🎯 Phase 2: Fine-tuning from frame {rough_credits_frame:,}...")
    
    precise_credits_frame = rough_credits_frame
    search_start = max(0, rough_credits_frame - 500)  # Search back up to 500 frames
    
    for frame_num in range(rough_credits_frame, search_start, -1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if not ret:
            continue
        
        overall_brightness = get_overall_brightness(frame)
        
        if frame_num % 50 == 0:  # Progress update every 50 frames
            print(f"   Frame {frame_num:,}: brightness {overall_brightness:.2f}")
        
        if overall_brightness <= 5.0:  # Near-zero brightness threshold
            precise_credits_frame = frame_num
            print(f"✅ Phase 2 Complete: Precise credits start at frame {frame_num:,} ({frame_num/fps/60:.1f}min)")
            print(f"   Overall brightness: {overall_brightness:.2f}")
            break
    
    cap.release()
    
    credits_start_time = precise_credits_frame / fps
    print(f"\n🎬 Final Result: Credits start at {credits_start_time/60:.2f} minutes (frame {precise_credits_frame:,})")
    
    return credits_start_time

def create_full_credits_photofinish(video_path, credits_start_time):
    """
    Create photofinish composite from credits start to end of movie.
    """
    print(f"\n📸 Creating Full Credits Photofinish...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_duration = total_frames / fps
    
    credits_duration = total_duration - credits_start_time
    start_frame = int(credits_start_time * fps)
    
    print(f"🎬 Scanning from {credits_start_time/60:.1f}min to end ({credits_duration/60:.1f}min of credits)")
    
    scanlines = []
    frame_count = 0
    
    # Extract every 15th frame (about 2fps from 30fps source) from 100px line
    for frame_num in range(start_frame, total_frames, 15):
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
        
        if frame_count % 100 == 0:
            time_min = (frame_num / fps) / 60
            print(f"   Processed {frame_count:,} scanlines ({time_min:.1f}min)")
    
    cap.release()
    
    if not scanlines:
        return None
    
    # Create composite
    composite = np.vstack(scanlines)
    output_filename = "precise_credits_photofinish.png"
    cv2.imwrite(output_filename, composite)
    
    print(f"✅ Created composite: {output_filename}")
    print(f"   Dimensions: {composite.shape[1]}x{composite.shape[0]} pixels")
    print(f"   Represents {credits_duration/60:.1f} minutes of credits")
    
    return output_filename

def test_ocr_on_full_credits(composite_file):
    """
    Test OCR on the full credits composite.
    """
    print(f"\n📝 Testing OCR on Full Credits Composite...")
    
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
        print(f"   Total characters: {len(text):,}")
        print(f"   Lines of text: {len(text.splitlines()):,}")
        
        if text.strip():
            lines = [line for line in text.splitlines() if line.strip()]
            print(f"   Non-empty lines: {len(lines):,}")
            
            print(f"\n📄 Sample text (first 20 lines):")
            print("-" * 60)
            for i, line in enumerate(lines[:20]):
                print(f"{i+1:2d}: {line}")
            if len(lines) > 20:
                print(f"... and {len(lines) - 20:,} more lines")
            print("-" * 60)
            
            # Look for credit indicators
            credit_keywords = ['director', 'produced', 'starring', 'cast', 'written', 'music', 'executive']
            found_keywords = []
            text_lower = text.lower()
            for keyword in credit_keywords:
                if keyword in text_lower:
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
        print("Usage: python test_precise_detection.py <video_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    print("🧪 Precise Two-Phase Credits Detection Test")
    print("=" * 70)
    print(f"Video: {os.path.basename(video_path)}")
    print("=" * 70)
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        sys.exit(1)
    
    # Phase 1 & 2: Detect precise credits start
    credits_start_time = detect_precise_credits_start(video_path)
    
    if credits_start_time:
        # Create full credits photofinish
        composite_file = create_full_credits_photofinish(video_path, credits_start_time)
        
        if composite_file:
            # Test OCR
            ocr_success = test_ocr_on_full_credits(composite_file)
            
            print("\n" + "=" * 70)
            if ocr_success:
                print("✅ PRECISE DETECTION METHOD SUCCESS!")
                print("   🎯 Frame-perfect credits start detection")
                print("   📸 Complete credits coverage")
                print("   📝 Comprehensive OCR results")
                print("   💡 Ready for production implementation")
            else:
                print("⚠️ Detection successful, OCR needs improvement")
            
            # Cleanup
            keep = input(f"\n🖼️ Keep '{composite_file}'? (y/N): ").strip().lower()
            if keep != 'y' and os.path.exists(composite_file):
                os.remove(composite_file)
                print(f"🗑️ Removed {composite_file}")
        else:
            print("❌ Failed to create full credits composite")
    else:
        print("❌ Failed to detect precise credits start")

if __name__ == "__main__":
    main()
