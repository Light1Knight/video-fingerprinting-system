#!/usr/bin/env python3
"""
Test OCR on the actual Back to the Future credits (at 98-99% of the video).
"""

import cv2
import os

def test_actual_credits_ocr(video_path):
    """Test OCR on the real credits section at 98-99%."""
    print(f"🎬 Testing actual credits OCR: {os.path.basename(video_path)}")
    print("=" * 60)
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return False
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Could not open video file")
        return False
    
    # Get video info
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"📊 Video: {total_frames:,} frames, {fps:.2f} FPS")
    
    # Target the actual credits: 98% to 100%
    start_frame = int(total_frames * 0.98)  # 98% - where credits actually start
    end_frame = total_frames
    
    start_time = start_frame / fps / 60
    end_time = end_frame / fps / 60
    
    print(f"🎯 Extracting from ACTUAL credits section:")
    print(f"   📍 From {start_time:.1f} min (98%) to {end_time:.1f} min (100%)")
    print(f"   🎞️ Frames {start_frame:,} to {end_frame:,}")
    
    # Extract frames every 2 seconds during credits
    frame_step = int(fps * 2)  # Every 2 seconds
    sample_frames = []
    
    current_frame = start_frame
    frame_count = 0
    
    while current_frame < end_frame and frame_count < 10:  # Max 10 frames
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        ret, frame = cap.read()
        
        if ret:
            timestamp_min = current_frame / fps / 60
            filename = f"real_credits_{frame_count+1:02d}_{timestamp_min:.1f}min.png"
            cv2.imwrite(filename, frame)
            sample_frames.append(filename)
            frame_count += 1
            print(f"   💾 {filename} (at {timestamp_min:.1f} min)")
        
        current_frame += frame_step
    
    cap.release()
    
    print(f"\n✅ Extracted {len(sample_frames)} frames from REAL credits")
    
    # Now try OCR on these frames
    try:
        import pytesseract
        print(f"\n📝 Running OCR on actual credits frames...")
        
        all_text = []
        readable_frames = 0
        cast_found = []
        directors_found = []
        
        for frame_file in sample_frames:
            try:
                # Load frame
                frame = cv2.imread(frame_file)
                
                # Convert to grayscale
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Try different preprocessing for better OCR
                # Method 1: Simple threshold
                _, thresh1 = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
                text1 = pytesseract.image_to_string(thresh1, config='--psm 6').strip()
                
                # Method 2: Inverted threshold (for white text on black)
                _, thresh2 = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
                text2 = pytesseract.image_to_string(thresh2, config='--psm 6').strip()
                
                # Use the longer text result
                text = text1 if len(text1) > len(text2) else text2
                
                print(f"\n   📄 {frame_file}:")
                if len(text) > 5:
                    readable_frames += 1
                    all_text.append(text)
                    
                    print(f"      ✅ {len(text)} characters extracted")
                    
                    # Show extracted text
                    lines = text.split('\n')[:8]  # Show first 8 lines
                    for line in lines:
                        line = line.strip()
                        if line:
                            print(f"      📝 '{line}'")
                            
                            # Look for known Back to the Future cast/crew
                            line_upper = line.upper()
                            if any(name in line_upper for name in ['MICHAEL J', 'FOX']):
                                cast_found.append(line)
                                print(f"      ⭐ FOUND MAIN ACTOR: {line}")
                            elif 'ZEMECKIS' in line_upper:
                                directors_found.append(line)
                                print(f"      🎬 FOUND DIRECTOR: {line}")
                            elif any(word in line_upper for word in ['CHRISTOPHER', 'LLOYD', 'THOMPSON', 'GLOVER']):
                                cast_found.append(line)
                                print(f"      🎭 FOUND CAST: {line}")
                else:
                    print(f"      ❌ No readable text ({len(text)} chars)")
                    
            except Exception as e:
                print(f"   ⚠️ Error processing {frame_file}: {e}")
        
        # Summary
        combined_text = '\n'.join(all_text)
        
        print(f"\n📊 REAL CREDITS OCR RESULTS:")
        print(f"   📝 Total text: {len(combined_text)} characters")
        print(f"   ✅ Readable frames: {readable_frames}/{len(sample_frames)}")
        print(f"   🎭 Cast found: {len(cast_found)}")
        for actor in set(cast_found):
            print(f"      • {actor}")
        print(f"   🎬 Directors found: {len(directors_found)}")
        for director in set(directors_found):
            print(f"      • {director}")
        
        if readable_frames > 0 and (cast_found or directors_found):
            print(f"\n🎉 SUCCESS: We can read credits and identify cast/crew!")
            print(f"✅ CONCLUSION: Credits OCR approach is VIABLE!")
            return True
        elif readable_frames > 0:
            print(f"\n⚠️ PARTIAL: We can read text but need better name extraction")
            return None
        else:
            print(f"\n❌ FAILED: Cannot read text from credits frames")
            return False
            
    except ImportError:
        print(f"\n❌ Tesseract OCR not available")
        print(f"   The frames are saved - you can manually check if they contain readable credits")
        return None
    except Exception as e:
        print(f"\n❌ OCR Error: {e}")
        return False

def main():
    print("🎯 Testing OCR on ACTUAL Back to the Future Credits")
    print("Targeting 98-99% of video where credits really appear")
    print("=" * 70)
    
    video_path = "F:\\diskripperOutput\\Back to the future (1985).mkv"
    
    if not os.path.exists(video_path):
        print(f"❌ Test video not found: {video_path}")
        return
    
    try:
        result = test_actual_credits_ocr(video_path)
        
        print(f"\n" + "=" * 70)
        if result is True:
            print("🚀 FINAL CONCLUSION: Credits OCR approach WORKS!")
            print("   ✅ We found the actual credits location")
            print("   ✅ We can extract readable text with OCR")
            print("   ✅ We can identify cast and crew names")
            print("   🎯 Ready to implement in Jellyfin plugin!")
            
            print(f"\n📋 Implementation notes:")
            print(f"   • Target 98-100% of video duration for credits")
            print(f"   • Extract frames every 2-3 seconds during credits")
            print(f"   • Use both normal and inverted thresholding")
            print(f"   • Look for known patterns (names, roles)")
            
        elif result is False:
            print("❌ CONCLUSION: Credits OCR approach not viable")
            print("   Either credits are unreadable or OCR failed")
        else:
            print("❓ CONCLUSION: Needs more work")
            print("   OCR works but name extraction needs improvement")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
    
    # Cleanup
    try:
        keep = input(f"\n🖼️ Keep credit frame images for inspection? (y/N): ").lower()
        if keep != 'y':
            import glob
            for file in glob.glob("real_credits_*.png"):
                os.remove(file)
                print(f"🗑️ Removed {file}")
    except:
        pass

if __name__ == "__main__":
    main()
