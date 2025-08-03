#!/usr/bin/env python3
"""
OCR TEXT EXTRACTION TEST
========================
Extract text from the maximum coverage photofinish composite using Tesseract OCR
"""

import subprocess
import os
import time

def test_ocr_extraction():
    print("📖 OCR TEXT EXTRACTION TEST")
    print("============================")
    print("🔍 Running Tesseract OCR on Maximum Coverage Composite")
    print("======================================================")
    
    # Check if our composite exists
    composite_file = "maximum_coverage_fixed.jpg"
    
    if not os.path.exists(composite_file):
        print(f"❌ Composite file not found: {composite_file}")
        print("💡 Please run the maximum coverage test first to create the composite")
        return
    
    file_size = os.path.getsize(composite_file)
    print(f"✅ Found composite: {composite_file} ({file_size:,} bytes)")
    
    # Get image dimensions
    try:
        identify_cmd = ["ffprobe", "-v", "quiet", "-select_streams", "v:0", 
                       "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", 
                       composite_file]
        
        result = subprocess.run(identify_cmd, capture_output=True, text=True)
        if result.returncode == 0:
            dimensions = result.stdout.strip()
            print(f"📐 Image dimensions: {dimensions} pixels")
        else:
            print("📐 Could not get image dimensions")
    except:
        print("📐 Could not get image dimensions")
    
    print(f"\n🔍 Running Tesseract OCR...")
    print(f"   Using English language model with PSM 6 (uniform text block)")
    
    # OCR output file
    ocr_output_file = "extracted_credits_text.txt"
    
    # Run Tesseract OCR
    ocr_cmd = [
        "tesseract",
        composite_file,
        "extracted_credits_text",  # Output filename (without extension)
        "-l", "eng",              # English language
        "--psm", "6"              # Page segmentation mode 6 (uniform block of text)
    ]
    
    print(f"   Command: {' '.join(ocr_cmd)}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(ocr_cmd, capture_output=True, text=True)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        if result.returncode == 0 and os.path.exists(ocr_output_file):
            # Read the extracted text
            with open(ocr_output_file, 'r', encoding='utf-8') as f:
                extracted_text = f.read()
            
            text_length = len(extracted_text)
            line_count = len(extracted_text.split('\n'))
            
            print(f"\n✅ OCR SUCCESS!")
            print(f"📊 OCR RESULTS:")
            print(f"   📁 Output file: {ocr_output_file}")
            print(f"   📝 Text length: {text_length:,} characters")
            print(f"   📄 Line count: {line_count:,} lines")
            print(f"   ⏱️ Processing time: {processing_time:.1f} seconds")
            
            if text_length > 0:
                print(f"\n📖 FIRST 500 CHARACTERS OF EXTRACTED TEXT:")
                print("=" * 50)
                print(extracted_text[:500])
                if text_length > 500:
                    print("..." + f" ({text_length-500:,} more characters)")
                print("=" * 50)
                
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
                        line[0].isupper() and 
                        any(c.isalpha() for c in line) and
                        not any(word in line.upper() for word in ['THE', 'AND', 'MUSIC', 'SOUND', 'EDITING'])):
                        potential_names.append(line)
                
                unique_names = list(set(potential_names))[:10]  # Top 10 unique potential names
                
                if unique_names:
                    print(f"\n👥 POTENTIAL CAST/CREW NAMES (Top 10):")
                    for i, name in enumerate(unique_names, 1):
                        print(f"   {i:2}. {name}")
                
                print(f"\n💡 NEXT STEPS:")
                print(f"   🔍 Parse the extracted text to identify cast and crew")
                print(f"   🎬 Search TMDB with director + cast names")
                print(f"   ✅ Identify 'Back to the Future (1985)'")
                
            else:
                print(f"\n⚠️ No text was extracted from the image")
                print(f"💡 This could indicate:")
                print(f"   • Image quality issues")
                print(f"   • OCR configuration problems") 
                print(f"   • Credits may be in a different format")
        
        else:
            print(f"\n❌ OCR FAILED!")
            print(f"Return code: {result.returncode}")
            print(f"STDERR: {result.stderr}")
            print(f"STDOUT: {result.stdout}")
            
    except Exception as e:
        print(f"❌ Error running OCR: {e}")
    
    print(f"\n📊 SUMMARY:")
    print(f"   🎞️ Input: 7,552 frames of credits (100% coverage)")
    print(f"   🖼️ Composite: 720x37,760 pixel photofinish image")  
    print(f"   📖 OCR: Tesseract text extraction")
    print(f"   🎯 Goal: Extract cast/crew for TMDB movie identification")

if __name__ == "__main__":
    test_ocr_extraction()
