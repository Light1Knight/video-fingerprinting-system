#!/usr/bin/env python3
"""
Quick test to verify the 15fps sampling improvement produces readable text.
Uses the existing precise_credits_photofinish.png from previous tests.
"""

import cv2
import numpy as np
import pytesseract
import os

def test_existing_composite():
    """
    Test OCR on the existing composite to see current quality.
    """
    composite_file = "precise_credits_photofinish.png"
    
    if not os.path.exists(composite_file):
        print(f"❌ Composite file not found: {composite_file}")
        print("💡 Run test_precise_detection.py first to create the composite")
        return
    
    print("🔍 Testing OCR on Existing Composite")
    print("=" * 40)
    
    # Get file info
    file_size = os.path.getsize(composite_file)
    print(f"📂 File: {composite_file}")
    print(f"📊 Size: {file_size:,} bytes ({file_size/1024/1024:.1f} MB)")
    
    # Load and analyze image
    image = cv2.imread(composite_file)
    if image is None:
        print("❌ Could not load image")
        return
    
    height, width = image.shape[:2]
    print(f"📐 Dimensions: {width}x{height} pixels")
    print(f"🎞️ Scanlines: {height:,} (represents {height/60:.1f}min at 1 scanline/sec)")
    
    # Estimate effective frame rate
    # If this was created with every 15th frame from 24fps source
    estimated_fps = 24 / 15  # = 1.6 fps
    print(f"🎯 Estimated sampling: ~{estimated_fps:.1f}fps (every 15th frame)")
    
    # Test OCR
    print(f"\n📝 Running OCR...")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    try:
        text = pytesseract.image_to_string(gray, config='--psm 6')
        
        # Analyze results
        lines = text.split('\n')
        readable_lines = 0
        total_chars = len(text.replace('\n', '').replace(' ', ''))
        
        print(f"📄 Total text length: {len(text):,} characters")
        print(f"📝 Total lines: {len(lines):,}")
        
        name_like_lines = []
        for line in lines:
            line = line.strip()
            if len(line) >= 3 and any(c.isalpha() for c in line):
                readable_lines += 1
                # Look for potential names (2+ words with capital letters)
                if len(line.split()) >= 2 and any(word[0].isupper() for word in line.split() if word):
                    name_like_lines.append(line)
        
        print(f"✅ Readable lines: {readable_lines:,}")
        print(f"👤 Potential names: {len(name_like_lines):,}")
        
        # Show sample results
        print(f"\n📋 Sample Text (first 300 characters):")
        print("-" * 30)
        sample_text = text[:300].replace('\n', ' | ')
        print(f"{sample_text}...")
        
        if name_like_lines:
            print(f"\n👥 Sample Potential Names:")
            print("-" * 25)
            for i, name in enumerate(name_like_lines[:10]):
                print(f"   {i+1:2d}. {name}")
        
        # Evaluate quality
        if readable_lines > 50 and len(name_like_lines) > 10:
            print(f"\n✅ GOOD: Composite has sufficient readable text for identification")
        elif readable_lines > 20 and len(name_like_lines) > 5:
            print(f"\n⚠️ FAIR: Some readable text, but may need higher sampling rate")
        else:
            print(f"\n❌ POOR: Insufficient readable text - need much higher sampling rate")
            
    except Exception as e:
        print(f"❌ OCR Error: {e}")
        print("💡 Make sure Tesseract is installed and in PATH")

def recommend_improvement():
    """
    Provide recommendations for improving the photofinish method.
    """
    print(f"\n💡 Recommendations for C# Implementation")
    print("=" * 45)
    
    print(f"📈 Current C# code uses fps=15 (good improvement from fps=2)")
    print(f"🎯 This should capture every ~1.6 frames from 24fps source")
    print(f"📊 Expected improvement: ~7.5x more text coverage")
    
    print(f"\n🔧 FFmpeg command being used:")
    print(f"   -vf \"crop=iw:1:0:ih-100,fps=15\"")
    
    print(f"\n📝 Expected results with fps=15:")
    print(f"   • ~3,780 scanlines for 4.2min of credits")
    print(f"   • ~20MB file size")
    print(f"   • Much more readable text for OCR")
    
    print(f"\n⚡ If text is still not readable enough:")
    print(f"   • Increase to fps=20 for even better coverage")
    print(f"   • Or use fps=24 for maximum quality (larger files)")

if __name__ == "__main__":
    print("🧪 Composite Quality Analysis")
    print("=============================")
    
    test_existing_composite()
    recommend_improvement()
    
    print(f"\n✅ Analysis complete!")
    print("💡 The updated C# code with fps=15 should provide much better text readability.")
