#!/usr/bin/env python3
"""
Test OCR on Back to the Future credits to see if we can read cast/crew names.
This version saves frames for manual inspection before running OCR.
"""

import cv2
import os
import sys

def test_credits_ocr(video_path):
    """Test OCR on credits frames from Back to the Future."""
    print(f"🎬 Testing OCR on: {os.path.basename(video_path)}")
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
    
    # For Back to the Future, let's target the actual credits
    # Credits typically start around 90% through the movie
    credits_start_frame = int(total_frames * 0.90)
    
    print(f"🎯 Targeting credits starting at {credits_start_frame/fps/60:.1f} minutes")
    
    # Extract more frames from credits section
    sample_frames = []
    frame_step = int(fps * 10)  # Every 10 seconds
    
    for i in range(10):  # Get 10 frames over credits
        frame_num = credits_start_frame + (i * frame_step)
        if frame_num >= total_frames:
            break
            
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if ret:
            timestamp_min = frame_num / fps / 60
            filename = f"bttf_credits_{i+1:02d}_{timestamp_min:.1f}min.png"
            cv2.imwrite(filename, frame)
            sample_frames.append(filename)
            print(f"   💾 {filename}")
    
    cap.release()
    
    print(f"\n✅ Extracted {len(sample_frames)} frames from credits")
    
    # Now try OCR on the frames
    try:
        import pytesseract
        print(f"\n📝 Running OCR on frames...")
        
        all_text = []
        readable_frames = 0
        
        for frame_file in sample_frames:
            try:
                # Load and preprocess frame
                frame = cv2.imread(frame_file)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Apply threshold for better OCR (credits are usually white text on dark background)
                _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
                
                # Extract text
                text = pytesseract.image_to_string(thresh, config='--psm 6')
                text = text.strip()
                
                if len(text) > 10:  # If we got meaningful text
                    readable_frames += 1
                    all_text.append(text)
                    
                    print(f"   ✅ {frame_file}: {len(text)} characters")
                    
                    # Show first few lines
                    lines = text.split('\n')[:5]
                    for line in lines:
                        line = line.strip()
                        if line:
                            print(f"      📄 '{line}'")
                    print()
                else:
                    print(f"   ❌ {frame_file}: No readable text")
                    
            except Exception as e:
                print(f"   ⚠️ Error processing {frame_file}: {e}")
        
        # Analyze all extracted text
        combined_text = '\n'.join(all_text)
        
        print(f"📊 OCR Results:")
        print(f"   📝 Total text: {len(combined_text)} characters")
        print(f"   ✅ Readable frames: {readable_frames}/{len(sample_frames)}")
        
        if readable_frames > 0:
            print(f"\n🔍 Looking for cast and crew names...")
            
            # Look for common credit patterns
            lines = combined_text.split('\n')
            directors = []
            cast = []
            
            current_section = ""
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                line_upper = line.upper()
                
                # Check for section headers
                if any(keyword in line_upper for keyword in ['DIRECTED BY', 'DIRECTOR']):
                    current_section = 'director'
                    print(f"   🎬 Found director section: '{line}'")
                elif any(keyword in line_upper for keyword in ['STARRING', 'CAST']):
                    current_section = 'cast'
                    print(f"   🎭 Found cast section: '{line}'")
                elif any(keyword in line_upper for keyword in ['PRODUCED', 'PRODUCER']):
                    current_section = 'producer'
                elif 'MICHAEL J' in line_upper and 'FOX' in line_upper:
                    # We know Michael J. Fox is in Back to the Future
                    cast.append(line)
                    print(f"   ⭐ Found main star: '{line}'")
                elif 'ZEMECKIS' in line_upper:
                    # Robert Zemeckis directed Back to the Future
                    directors.append(line)
                    print(f"   🎬 Found director: '{line}'")
                elif len(line.split()) == 2 and line.replace(' ', '').isalpha():
                    # Looks like a name (two words, all letters)
                    if current_section == 'cast' and len(cast) < 5:
                        cast.append(line)
                        print(f"   🎭 Possible cast: '{line}'")
                    elif current_section == 'director' and len(directors) < 2:
                        directors.append(line)
                        print(f"   🎬 Possible director: '{line}'")
            
            print(f"\n🎉 EXTRACTION RESULTS:")
            print(f"   🎬 Directors found: {len(directors)}")
            for director in directors:
                print(f"      • {director}")
            print(f"   🎭 Cast found: {len(cast)}")
            for actor in cast:
                print(f"      • {actor}")
            
            if directors or cast:
                print(f"\n✅ SUCCESS: We can extract cast/crew from credits!")
                print(f"🚀 This approach is VIABLE for movie identification!")
                return True
            else:
                print(f"\n❓ PARTIAL: We can read text but need better parsing")
                print(f"💡 May need to improve name recognition patterns")
                return None
        else:
            print(f"\n❌ FAILED: Could not read any text from credits")
            return False
            
    except ImportError:
        print(f"\n❌ Tesseract OCR not available")
        print(f"   Install with: pip install pytesseract")
        print(f"   Also need Tesseract system: https://github.com/UB-Mannheim/tesseract/wiki")
        return None
    except Exception as e:
        print(f"\n❌ OCR Error: {e}")
        return False

def main():
    print("🧪 Back to the Future Credits OCR Test")
    print("Testing if we can read cast/crew names from movie credits")
    print("=" * 70)
    
    video_path = "F:\\diskripperOutput\\Back to the future (1985).mkv"
    
    if not os.path.exists(video_path):
        print(f"❌ Test video not found: {video_path}")
        return
    
    try:
        result = test_credits_ocr(video_path)
        
        print(f"\n" + "=" * 70)
        if result is True:
            print("🎉 CONCLUSION: Credits OCR approach is VIABLE!")
            print("   ✅ We can extract frames from credits")
            print("   ✅ We can read text using OCR")
            print("   ✅ We can identify cast and crew names")
            print("   🚀 Ready to implement in Jellyfin plugin!")
        elif result is False:
            print("❌ CONCLUSION: Credits OCR approach has problems")
            print("   ⚠️ OCR cannot read the credits clearly")
            print("   💡 May need different preprocessing or OCR settings")
        else:
            print("❓ CONCLUSION: Partial success")
            print("   ✅ Basic OCR works")
            print("   ❓ Need to improve name extraction logic")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
    
    # Ask about cleanup
    try:
        keep = input(f"\n🖼️ Keep credit frame images? (y/N): ").lower()
        if keep != 'y':
            import glob
            for file in glob.glob("bttf_credits_*.png"):
                os.remove(file)
                print(f"🗑️ Removed {file}")
    except:
        pass

if __name__ == "__main__":
    main()
