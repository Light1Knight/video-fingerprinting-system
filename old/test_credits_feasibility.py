#!/usr/bin/env python3
"""
Simple test to verify we can read end credits from a video file.
This will help us understand if the OCR approach is viable before implementing in the plugin.
"""

import cv2
import os
import sys
from pathlib import Path

def test_credits_extraction(video_path):
    """Test if we can extract and read credits from a video file."""
    print(f"🎬 Testing credits extraction from: {os.path.basename(video_path)}")
    print("=" * 60)
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return False
    
    # Step 1: Open video and get basic info
    print("📹 Opening video file...")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("❌ Could not open video file")
        return False
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration_seconds = total_frames / fps if fps > 0 else 0
    
    print(f"✅ Video opened successfully")
    print(f"   📊 Total frames: {total_frames:,}")
    print(f"   ⏱️ FPS: {fps:.2f}")
    print(f"   🕐 Duration: {duration_seconds/60:.1f} minutes")
    
    # Step 2: Extract frames from the end (where credits typically are)
    print(f"\n📸 Extracting frames from end of video...")
    
    # Start from 85% of the video
    start_frame = int(total_frames * 0.85)
    end_frame = total_frames
    
    print(f"   🎯 Credits region: {start_frame:,} to {end_frame:,} frames")
    print(f"   📏 That's the last {((end_frame - start_frame) / fps / 60):.1f} minutes")
    
    # Extract some sample frames
    sample_frames = []
    frame_step = max(1, int((end_frame - start_frame) / 10))  # Get ~10 sample frames
    
    for frame_num in range(start_frame, end_frame, frame_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        if ret:
            # Save frame for inspection
            timestamp = frame_num / fps
            frame_filename = f"test_frame_{int(timestamp):04d}s.png"
            cv2.imwrite(frame_filename, frame)
            sample_frames.append(frame_filename)
            
            print(f"   💾 Saved frame at {timestamp/60:.1f}min: {frame_filename}")
    
    cap.release()
    
    print(f"\n✅ Extracted {len(sample_frames)} sample frames")
    print(f"📁 Files saved in current directory")
    
    # Step 3: Try basic OCR if available
    try:
        import pytesseract
        print(f"\n📝 Testing OCR on sample frames...")
        
        total_text_length = 0
        readable_frames = 0
        
        for frame_file in sample_frames[:3]:  # Test first 3 frames
            try:
                # Load frame
                frame = cv2.imread(frame_file)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Apply threshold for better OCR
                _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                
                # Extract text
                text = pytesseract.image_to_string(thresh, config='--psm 6')
                text_length = len(text.strip())
                total_text_length += text_length
                
                if text_length > 10:  # If we got some meaningful text
                    readable_frames += 1
                    print(f"   ✅ {frame_file}: {text_length} characters")
                    
                    # Show first few lines as sample
                    lines = text.strip().split('\n')[:3]
                    for line in lines:
                        if line.strip():
                            print(f"      📄 '{line.strip()}'")
                else:
                    print(f"   ❌ {frame_file}: No readable text")
                    
            except Exception as e:
                print(f"   ⚠️ Error processing {frame_file}: {e}")
        
        print(f"\n📊 OCR Results:")
        print(f"   📝 Total text extracted: {total_text_length} characters")
        print(f"   ✅ Readable frames: {readable_frames}/{len(sample_frames[:3])}")
        
        if readable_frames > 0:
            print(f"   🎉 SUCCESS: We can read text from credits!")
            return True
        else:
            print(f"   ❌ FAILED: No readable text found in credits")
            return False
            
    except ImportError:
        print(f"\n⚠️ Tesseract OCR not available - install with:")
        print(f"   pip install pytesseract")
        print(f"   Also install Tesseract system: https://github.com/UB-Mannheim/tesseract/wiki")
        print(f"\n📁 Sample frames saved - you can manually inspect them")
        return None
    
    except Exception as e:
        print(f"\n❌ Error during OCR testing: {e}")
        return False

def cleanup_test_frames():
    """Clean up test frame files."""
    print(f"\n🧹 Cleaning up test frames...")
    count = 0
    for file in Path('.').glob('test_frame_*.png'):
        file.unlink()
        count += 1
    print(f"   🗑️ Removed {count} test frame files")

def main():
    """Main test function."""
    print("🧪 Credits OCR Feasibility Test")
    print("=" * 40)
    
    # Check if video file is provided
    if len(sys.argv) < 2:
        print("Usage: python test_credits_feasibility.py <video_file>")
        print("\nExample:")
        print("  python test_credits_feasibility.py sample_videos/movie.mp4")
        return
    
    video_path = sys.argv[1]
    
    try:
        # Test the approach
        result = test_credits_extraction(video_path)
        
        print(f"\n" + "=" * 60)
        if result is True:
            print("🎉 CONCLUSION: Credits OCR approach is VIABLE!")
            print("   ✅ We can extract frames from video")
            print("   ✅ We can read text from credits using OCR")
            print("   ✅ Ready to implement in Jellyfin plugin")
        elif result is False:
            print("❌ CONCLUSION: Credits OCR approach has ISSUES")
            print("   ⚠️ Either video has no readable credits or OCR failed")
            print("   💡 Try with a different movie that has clear end credits")
        else:  # result is None
            print("❓ CONCLUSION: Cannot fully test without OCR")
            print("   ✅ Frame extraction works")
            print("   ❓ Install Tesseract to test OCR capability")
        
        print(f"\n💡 Next steps:")
        if result is True:
            print("   1. Implement the full service in Jellyfin plugin")
            print("   2. Add TMDB API integration")
            print("   3. Add name parsing and matching logic")
        else:
            print("   1. Try with different video files")
            print("   2. Check if credits are clear and readable")
            print("   3. Install and test Tesseract OCR")
        
    except KeyboardInterrupt:
        print(f"\n🛑 Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
    finally:
        # Ask user if they want to keep the test frames
        try:
            keep = input(f"\n🖼️ Keep test frame images for manual inspection? (y/N): ").lower()
            if keep != 'y':
                cleanup_test_frames()
        except:
            cleanup_test_frames()

if __name__ == "__main__":
    main()
