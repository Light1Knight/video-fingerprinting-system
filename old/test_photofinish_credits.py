#!/usr/bin/env python3
"""
Photofinish method for credits extraction.
Extracts the 300th horizontal line from bottom of each frame during credits
and creates a composite image showing all credits as they scroll by.
"""

import cv2
import numpy as np
import os
import sys

def detect_credits_start(video_path, sample_interval=30):
    """
    Detect when credits actually start by looking for text movement patterns.
    Returns the frame number where credits begin.
    """
    print("🔍 Detecting credits start time...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Start checking from 85% of the video
    start_frame = int(total_frames * 0.85)
    
    # Look for consistent vertical text movement (credits scrolling)
    text_densities = []
    
    for frame_offset in range(0, int(total_frames * 0.10), sample_interval):
        frame_num = start_frame + frame_offset
        if frame_num >= total_frames:
            break
            
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Convert to grayscale and detect text areas
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Focus on bottom area where credits typically appear
        height = gray.shape[0]
        credits_area = gray[int(height * 0.6):, :]  # Bottom 40%
        
        # Detect text using edge detection
        edges = cv2.Canny(credits_area, 50, 150)
        text_density = np.sum(edges > 0) / edges.size
        
        text_densities.append((frame_num, text_density))
        
        time_min = (frame_num / fps) / 60
        print(f"   Frame {frame_num} ({time_min:.1f}min): text density {text_density:.4f}")
    
    cap.release()
    
    if not text_densities:
        return None
    
    # Find where text density significantly increases (credits start)
    max_density = max(td[1] for td in text_densities)
    threshold = max_density * 0.3  # 30% of max density
    
    for frame_num, density in text_densities:
        if density > threshold:
            time_min = (frame_num / fps) / 60
            print(f"✅ Credits detected starting at frame {frame_num} ({time_min:.1f} min)")
            return frame_num
    
    # Fallback to 90% if no clear start detected
    fallback_frame = int(total_frames * 0.90)
    time_min = (fallback_frame / fps) / 60
    print(f"⚠️ Using fallback credits start at {time_min:.1f} min")
    return fallback_frame

def create_photofinish_credits(video_path, credits_start_frame=None, scanline_from_bottom=300):
    """
    Create a photofinish-style composite of credits by extracting horizontal scanlines.
    """
    print(f"📸 Creating photofinish credits composite...")
    print(f"   Scanline: {scanline_from_bottom} pixels from bottom")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video")
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Auto-detect credits start if not provided
    if credits_start_frame is None:
        credits_start_frame = detect_credits_start(video_path)
        if credits_start_frame is None:
            print("❌ Could not detect credits start")
            cap.release()
            return None
    
    # Calculate credits duration (assume 5-8 minutes of credits)
    credits_duration_frames = int(fps * 6 * 60)  # 6 minutes
    credits_end_frame = min(credits_start_frame + credits_duration_frames, total_frames)
    
    print(f"🎬 Processing frames {credits_start_frame} to {credits_end_frame}")
    
    # Extract scanlines from credits frames
    scanlines = []
    frame_count = 0
    
    for frame_num in range(credits_start_frame, credits_end_frame, 2):  # Every 2nd frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if not ret:
            break
        
        height, width = frame.shape[:2]
        
        # Extract the specified scanline from bottom
        if height > scanline_from_bottom:
            scanline_y = height - scanline_from_bottom
            scanline = frame[scanline_y:scanline_y+1, :]  # Extract 1 pixel height
            scanlines.append(scanline)
            frame_count += 1
        
        if frame_count % 100 == 0:
            time_min = (frame_num / fps) / 60
            print(f"   Processed {frame_count} scanlines ({time_min:.1f} min)")
    
    cap.release()
    
    if not scanlines:
        print("❌ No scanlines extracted")
        return None
    
    # Create composite image
    print(f"🔧 Creating composite from {len(scanlines)} scanlines...")
    
    # Stack all scanlines vertically to create photofinish effect
    composite = np.vstack(scanlines)
    
    # Save the composite
    output_filename = "photofinish_credits_composite.png"
    cv2.imwrite(output_filename, composite)
    
    print(f"✅ Saved photofinish composite: {output_filename}")
    print(f"   Dimensions: {composite.shape[1]}x{composite.shape[0]} pixels")
    print(f"   Represents {frame_count} frames of credits scrolling")
    
    return output_filename

def test_photofinish_ocr(composite_image):
    """
    Test OCR on the photofinish composite image.
    """
    print(f"📝 Testing OCR on photofinish composite...")
    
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
        
        # Read and preprocess image
        img = cv2.imread(composite_image)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply threshold for better OCR
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Extract text
        text = pytesseract.image_to_string(thresh, config='--psm 6')
        
        print(f"📊 OCR Results:")
        print(f"   Characters extracted: {len(text)}")
        print(f"   Lines of text: {len(text.splitlines())}")
        
        if text.strip():
            print(f"📄 Sample text:")
            print("-" * 50)
            # Show first 20 lines
            lines = text.splitlines()
            for i, line in enumerate(lines[:20]):
                if line.strip():
                    print(f"{i+1:2d}: {line}")
            if len(lines) > 20:
                print(f"... and {len(lines) - 20} more lines")
            print("-" * 50)
            
            # Look for key credit terms
            credit_terms = ['director', 'produced', 'starring', 'cast', 'written', 'music', 'executive']
            found_terms = []
            for term in credit_terms:
                if term.lower() in text.lower():
                    found_terms.append(term)
            
            if found_terms:
                print(f"🎯 Found credit keywords: {', '.join(found_terms)}")
            
            return True
        else:
            print("❌ No text extracted from composite")
            return False
            
    except ImportError:
        print("❌ pytesseract not installed")
        return False
    except Exception as e:
        print(f"❌ OCR error: {e}")
        return False

def main():
    if len(sys.argv) != 2:
        print("Usage: python test_photofinish_credits.py <video_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    print("🧪 Photofinish Credits Extraction Test")
    print("=" * 60)
    print(f"Video: {os.path.basename(video_path)}")
    print("=" * 60)
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        sys.exit(1)
    
    # Step 1: Create photofinish composite
    composite_file = create_photofinish_credits(video_path)
    
    if composite_file:
        # Step 2: Test OCR on composite
        ocr_success = test_photofinish_ocr(composite_file)
        
        # Step 3: Summary
        print("\n" + "=" * 60)
        if ocr_success:
            print("✅ PHOTOFINISH METHOD SUCCESS!")
            print("   📸 Composite image created successfully")
            print("   📝 OCR can read credits from composite")
            print("   💡 Ready for implementation in Jellyfin plugin")
        else:
            print("❌ PHOTOFINISH METHOD NEEDS WORK")
            print("   📸 Composite created but OCR failed")
            print("   💡 May need image preprocessing improvements")
        
        # Ask about cleanup
        keep = input(f"\n🖼️ Keep composite image '{composite_file}'? (y/N): ").strip().lower()
        if keep != 'y':
            if os.path.exists(composite_file):
                os.remove(composite_file)
                print(f"🗑️ Removed {composite_file}")
    else:
        print("❌ Failed to create photofinish composite")

if __name__ == "__main__":
    main()
