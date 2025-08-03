#!/usr/bin/env python3
"""
Test OCR on Back to the Future credits at the CORRECT timing (98-99%).
Based on our timing analysis, the actual credits appear at 98-99% of the video.
"""

import cv2
import os
import sys

def test_corrected_timing(video_path):
    """Test OCR on credits frames at the correct timing."""
    print(f"🎬 Testing OCR at CORRECTED timing: {os.path.basename(video_path)}")
    print("=" * 60)
    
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
    
    print(f"📊 Video: {duration_minutes:.1f} minutes, {fps:.2f} FPS")
    
    # Target the ACTUAL credits at 98-99%
    percentages = [98.0, 98.5, 99.0]
    
    extracted_frames = []
    
    for pct in percentages:
        frame_num = int(total_frames * (pct / 100))
        time_minutes = (frame_num / fps) / 60
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if ret:
            filename = f"corrected_credits_{pct}pct_{time_minutes:.1f}min.png"
            cv2.imwrite(filename, frame)
            extracted_frames.append(filename)
            print(f"   💾 {filename}")
        else:
            print(f"   ❌ Failed to extract frame at {pct}%")
    
    cap.release()
    
    print(f"✅ Extracted {len(extracted_frames)} frames at correct timing")
    
    # Try OCR with proper Tesseract path
    try:
        import pytesseract
        
        # Try to set Tesseract path for Windows
        tesseract_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"C:\Users\Jeesss\AppData\Local\Tesseract-OCR\tesseract.exe"
        ]
        
        tesseract_found = False
        for path in tesseract_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                tesseract_found = True
                print(f"✅ Found Tesseract at: {path}")
                break
        
        if not tesseract_found:
            print("⚠️ Tesseract not found at standard locations")
            print("💡 You may need to install Tesseract or add it to PATH")
            return False
        
        print("📝 Running OCR on corrected timing frames...")
        
        total_text = ""
        readable_frames = 0
        
        for filename in extracted_frames:
            try:
                # Read image
                img = cv2.imread(filename)
                
                # Convert to grayscale
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # Apply threshold to get white text on black background
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                # Extract text
                text = pytesseract.image_to_string(thresh, config='--psm 6')
                
                if text.strip():
                    print(f"   ✅ {filename}: Found {len(text.strip())} characters")
                    print(f"      📝 Text preview: {text[:100]}...")
                    total_text += text + "\n"
                    readable_frames += 1
                else:
                    print(f"   ⚠️ {filename}: No text detected")
                    
            except Exception as e:
                print(f"   ❌ Error processing {filename}: {str(e)}")
        
        print(f"\n📊 OCR Results:")
        print(f"   📝 Total text: {len(total_text)} characters")
        print(f"   ✅ Readable frames: {readable_frames}/{len(extracted_frames)}")
        
        if readable_frames > 0:
            print(f"✅ SUCCESS: OCR can read credits at correct timing!")
            print(f"📄 Full extracted text:")
            print("-" * 40)
            print(total_text)
            print("-" * 40)
            
            # Look for common credit keywords
            keywords = ['director', 'produced', 'starring', 'cast', 'crew', 'written', 'music']
            found_keywords = [kw for kw in keywords if kw.lower() in total_text.lower()]
            if found_keywords:
                print(f"🎯 Found credit keywords: {', '.join(found_keywords)}")
            
        else:
            print(f"❌ FAILED: Could not read any text from corrected timing")
            
    except ImportError:
        print("❌ pytesseract not installed")
        return False
    
    # Ask if user wants to keep frames
    keep = input("🖼️ Keep credit frame images? (y/N): ").lower().strip()
    if keep != 'y':
        for filename in extracted_frames:
            if os.path.exists(filename):
                os.remove(filename)
                print(f"🗑️ Removed {filename}")
    
    return readable_frames > 0

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python test_corrected_timing.py <video_path>")
        sys.exit(1)
    
    video_path = sys.argv[1]
    print("🧪 Back to the Future Credits OCR Test - CORRECTED TIMING")
    print("Testing credits at 98-99% timing (actual credits location)")
    print("=" * 70)
    
    success = test_corrected_timing(video_path)
    
    print("=" * 70)
    if success:
        print("✅ CONCLUSION: Credits OCR approach is VIABLE at correct timing!")
        print("   💡 Implementation can proceed with 98-99% timing")
    else:
        print("❌ CONCLUSION: Credits OCR approach has issues")
        print("   💡 May need alternative approach or better OCR setup")
