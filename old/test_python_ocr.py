#!/usr/bin/env python3
"""
PYTHON OCR TEXT EXTRACTION TEST
===============================
Extract text from the maximum coverage photofinish composite using pytesseract
"""

import os
import time
import cv2
from PIL import Image
import pytesseract

def test_python_ocr_extraction():
    print("📖 PYTHON OCR TEXT EXTRACTION TEST")
    print("===================================")
    print("🔍 Running PyTesseract OCR on Maximum Coverage Composite")
    print("=========================================================")
    
    # Check if our composite exists
    composite_file = "maximum_coverage_fixed.jpg"
    
    if not os.path.exists(composite_file):
        print(f"❌ Composite file not found: {composite_file}")
        print("💡 Please run the maximum coverage test first to create the composite")
        return
    
    file_size = os.path.getsize(composite_file)
    print(f"✅ Found composite: {composite_file} ({file_size:,} bytes)")
    
    try:
        # Load image to get dimensions
        img = cv2.imread(composite_file)
        if img is not None:
            height, width = img.shape[:2]
            print(f"📐 Image dimensions: {width}x{height} pixels")
            print(f"   💾 Image size: {width * height:,} pixels total")
        else:
            print("📐 Could not load image for dimension check")
            
    except Exception as e:
        print(f"📐 Error loading image: {e}")
    
    print(f"\n🔍 Running PyTesseract OCR...")
    print(f"   Using Tesseract via Python interface")
    print(f"   PSM 6: Uniform block of text")
    
    start_time = time.time()
    
    try:
        # Load image with PIL for OCR
        pil_image = Image.open(composite_file)
        
        # Configure Tesseract
        custom_config = r'--oem 3 --psm 6'
        
        print(f"   🔧 Tesseract config: {custom_config}")
        
        # Extract text
        extracted_text = pytesseract.image_to_string(pil_image, config=custom_config)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        # Save extracted text
        ocr_output_file = "extracted_credits_text.txt"
        with open(ocr_output_file, 'w', encoding='utf-8') as f:
            f.write(extracted_text)
        
        text_length = len(extracted_text)
        line_count = len(extracted_text.split('\n'))
        
        print(f"\n✅ OCR SUCCESS!")
        print(f"📊 OCR RESULTS:")
        print(f"   📁 Output file: {ocr_output_file}")
        print(f"   📝 Text length: {text_length:,} characters")
        print(f"   📄 Line count: {line_count:,} lines")
        print(f"   ⏱️ Processing time: {processing_time:.1f} seconds")
        
        if text_length > 0:
            print(f"\n📖 FIRST 1000 CHARACTERS OF EXTRACTED TEXT:")
            print("=" * 60)
            print(extracted_text[:1000])
            if text_length > 1000:
                print("..." + f" ({text_length-1000:,} more characters)")
            print("=" * 60)
            
            # Look for key sections
            text_upper = extracted_text.upper()
            
            sections_found = []
            if "DIRECT" in text_upper and "BY" in text_upper:
                sections_found.append("DIRECTOR")
            if "STARRING" in text_upper or "CAST" in text_upper:
                sections_found.append("CAST")
            if "PRODUC" in text_upper:
                sections_found.append("PRODUCER")
            if "WRITTEN" in text_upper or "SCREENPLAY" in text_upper:
                sections_found.append("WRITER")
            
            if sections_found:
                print(f"\n🎯 DETECTED CREDIT SECTIONS:")
                for section in sections_found:
                    print(f"   ✅ {section}")
            else:
                print(f"\n⚠️ No standard credit sections detected")
            
            # Look for potential names (basic pattern)
            lines = extracted_text.split('\n')
            potential_names = []
            
            for line in lines:
                line = line.strip()
                # Basic name pattern: starts with capital letter, reasonable length
                if (len(line) > 3 and len(line) < 30 and 
                    line and line[0].isupper() and 
                    any(c.isalpha() for c in line) and
                    not any(word in line.upper() for word in ['THE', 'AND', 'MUSIC', 'SOUND', 'EDITING', 'EFFECTS'])):
                    potential_names.append(line)
            
            unique_names = list(set(potential_names))[:15]  # Top 15 unique potential names
            
            if unique_names:
                print(f"\n👥 POTENTIAL CAST/CREW NAMES (Top 15):")
                for i, name in enumerate(unique_names, 1):
                    print(f"   {i:2}. {name}")
            
            # Look for Back to the Future specific names
            bttf_cast = ["MICHAEL J FOX", "CHRISTOPHER LLOYD", "LEA THOMPSON", "CRISPIN GLOVER", "THOMAS F WILSON"]
            bttf_crew = ["ROBERT ZEMECKIS", "BOB GALE", "NEIL CANTON"]
            
            found_bttf = []
            for name in bttf_cast + bttf_crew:
                if name in text_upper:
                    found_bttf.append(name)
            
            if found_bttf:
                print(f"\n🎬 BACK TO THE FUTURE CAST/CREW DETECTED:")
                for name in found_bttf:
                    print(f"   ✅ {name}")
                print(f"   🎉 This confirms we're extracting the correct movie credits!")
            
            print(f"\n💡 NEXT STEPS:")
            print(f"   🔍 Parse the extracted text more systematically")
            print(f"   🎬 Search TMDB with director + cast names")
            print(f"   ✅ Confirm identification of 'Back to the Future (1985)'")
            
        else:
            print(f"\n⚠️ No text was extracted from the image")
            print(f"💡 This could indicate:")
            print(f"   • Image contrast issues") 
            print(f"   • OCR configuration problems")
            print(f"   • Need different preprocessing")
            
    except Exception as e:
        print(f"❌ Error running OCR: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n📊 SUMMARY:")
    print(f"   🎞️ Input: 7,552 frames of credits (100% coverage)")
    print(f"   🖼️ Composite: Maximum coverage photofinish image")
    print(f"   📖 OCR: PyTesseract text extraction") 
    print(f"   🎯 Goal: Extract cast/crew for TMDB movie identification")

if __name__ == "__main__":
    test_python_ocr_extraction()
