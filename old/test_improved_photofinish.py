#!/usr/bin/env python3
"""
Test the updated photofinish credits approach with improved name parsing.
This simulates what the C# service will do.
"""

import cv2
import numpy as np
import os
import sys
import re

def create_improved_photofinish(video_path, scanline_from_bottom=300):
    """
    Create photofinish composite using the improved method.
    """
    print(f"📸 Creating improved photofinish composite...")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps
    
    # Start at 98% of video (actual credits timing)
    start_time = duration * 0.98
    start_frame = int(start_time * fps)
    
    # Process 6 minutes of credits at 2fps
    credits_duration = 6 * 60  # 6 minutes
    end_frame = min(start_frame + int(credits_duration * fps), total_frames)
    
    print(f"🎬 Processing {start_time/60:.1f} to {(end_frame/fps)/60:.1f} minutes")
    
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
        
        if frame_count % 50 == 0:
            print(f"   Processed {frame_count} scanlines...")
    
    cap.release()
    
    if not scanlines:
        return None
    
    # Create composite
    composite = np.vstack(scanlines)
    output_filename = "improved_photofinish_composite.png"
    cv2.imwrite(output_filename, composite)
    
    print(f"✅ Created composite: {output_filename} ({composite.shape[1]}x{composite.shape[0]})")
    return output_filename

def parse_credits_improved(text):
    """
    Improved credits parsing that matches the C# implementation.
    """
    print("🔍 Parsing credits with improved algorithm...")
    
    credits_info = {
        'directors': [],
        'cast': [],
        'producers': [],
        'writers': []
    }
    
    lines = text.split('\n')
    current_section = ""
    
    # Name patterns
    name_patterns = [
        r'^[A-Z][A-Z\s]{2,30}$',  # ALL CAPS names
        r'^[A-Z][a-z]+\s+[A-Z][a-z]+.*$',  # Standard format
        r'^[A-Z]\.\s*[A-Z][a-z]+.*$',  # Initial + name
    ]
    
    for line in lines:
        trimmed = line.strip()
        if not trimmed or len(trimmed) < 3:
            continue
        
        # Clean OCR artifacts
        trimmed = re.sub(r'[^\w\s\.]', ' ', trimmed)
        trimmed = re.sub(r'\s+', ' ', trimmed)
        trimmed = trimmed.strip()
        
        if not trimmed:
            continue
        
        upper_line = trimmed.upper()
        
        # Identify sections
        if 'DIRECT' in upper_line and ('BY' in upper_line or 'ED' in upper_line):
            current_section = "director"
            # Try to extract name from same line
            name_match = re.search(r'(?:DIRECTED?\s+BY\s+)?([A-Z][A-Z\s]{3,25})', trimmed, re.IGNORECASE)
            if name_match and is_valid_name(name_match.group(1)):
                credits_info['directors'].append(name_match.group(1).strip())
            continue
        elif 'STARRING' in upper_line or 'CAST' in upper_line:
            current_section = "cast"
            continue
        elif 'PRODUCED' in upper_line or 'PRODUCER' in upper_line:
            current_section = "producer"
            name_match = re.search(r'(?:PRODUCED?\s+BY\s+)?([A-Z][A-Z\s]{3,25})', trimmed, re.IGNORECASE)
            if name_match and is_valid_name(name_match.group(1)):
                credits_info['producers'].append(name_match.group(1).strip())
            continue
        elif any(word in upper_line for word in ['WRITTEN', 'SCREENPLAY', 'WRITER']):
            current_section = "writer"
            continue
        
        # Extract names based on patterns
        for pattern in name_patterns:
            if re.match(pattern, trimmed) and is_valid_name(trimmed):
                if current_section == "director" and trimmed not in credits_info['directors']:
                    credits_info['directors'].append(trimmed)
                elif current_section == "cast" and trimmed not in credits_info['cast']:
                    credits_info['cast'].append(trimmed)
                elif current_section == "producer" and trimmed not in credits_info['producers']:
                    credits_info['producers'].append(trimmed)
                elif current_section == "writer" and trimmed not in credits_info['writers']:
                    credits_info['writers'].append(trimmed)
                break
    
    # Limit results
    credits_info['directors'] = credits_info['directors'][:3]
    credits_info['cast'] = credits_info['cast'][:10]
    credits_info['producers'] = credits_info['producers'][:5]
    credits_info['writers'] = credits_info['writers'][:3]
    
    return credits_info

def is_valid_name(name):
    """
    Validate if string looks like a real person's name.
    """
    if not name or len(name) < 3 or len(name) > 30:
        return False
    
    # Invalid patterns
    invalid_patterns = [
        r'^\d+$',  # Only numbers
        r'^[^A-Za-z]*$',  # No letters
        r'\b(THE|AND|FOR|WITH|BY)\b',  # Prepositions
        r'\b(MUSIC|SOUND|EDITING|EFFECTS|DESIGN)\b',  # Technical terms
    ]
    
    for pattern in invalid_patterns:
        if re.search(pattern, name, re.IGNORECASE):
            return False
    
    # Must have letters
    if not re.search(r'[A-Za-z]', name):
        return False
    
    # Check word count
    words = name.split()
    return 1 <= len(words) <= 4

def test_improved_ocr(composite_file):
    """
    Test OCR with improved parsing.
    """
    print("📝 Testing improved OCR and parsing...")
    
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
        
        print(f"📊 OCR extracted {len(text)} characters")
        
        if text.strip():
            # Parse credits
            credits = parse_credits_improved(text)
            
            print("\n🎯 Parsed Credits:")
            print(f"   Directors: {credits['directors']}")
            print(f"   Cast: {credits['cast']}")
            print(f"   Producers: {credits['producers']}")
            print(f"   Writers: {credits['writers']}")
            
            total_names = sum(len(credits[key]) for key in credits)
            if total_names > 0:
                print(f"✅ Successfully extracted {total_names} names!")
                return True
            else:
                print("⚠️ No valid names extracted")
                return False
        else:
            print("❌ No text extracted")
            return False
            
    except Exception as e:
        print(f"❌ OCR error: {e}")
        return False

def main():
    if len(sys.argv) != 2:
        print("Usage: python test_improved_photofinish.py <video_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    
    print("🧪 Testing Improved Photofinish Credits Method")
    print("=" * 60)
    print(f"Video: {os.path.basename(video_path)}")
    print("=" * 60)
    
    # Create improved composite
    composite_file = create_improved_photofinish(video_path)
    
    if composite_file:
        # Test improved OCR and parsing
        success = test_improved_ocr(composite_file)
        
        print("\n" + "=" * 60)
        if success:
            print("✅ IMPROVED PHOTOFINISH METHOD SUCCESS!")
            print("   📸 Better composite creation")
            print("   🔍 Enhanced name parsing")
            print("   🎯 Ready for C# implementation")
        else:
            print("❌ Method needs more refinement")
        
        # Cleanup
        keep = input(f"\n🖼️ Keep '{composite_file}'? (y/N): ").strip().lower()
        if keep != 'y' and os.path.exists(composite_file):
            os.remove(composite_file)
            print(f"🗑️ Removed {composite_file}")
    else:
        print("❌ Failed to create composite")

if __name__ == "__main__":
    main()
