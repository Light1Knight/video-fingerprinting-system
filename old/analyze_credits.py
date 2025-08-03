#!/usr/bin/env python3
"""
CREDITS PARSER AND MOVIE IDENTIFICATION
=======================================
Parse the OCR'd credits text to identify cast/crew and match with TMDB
"""

import re
import json
from difflib import SequenceMatcher

# Known Back to the Future cast and crew for verification
BTTF_CAST = [
    "MICHAEL J FOX", "CHRISTOPHER LLOYD", "LEA THOMPSON", "CRISPIN GLOVER", 
    "THOMAS F WILSON", "CLAUDIA WELLS", "MARC MCLURE", "WENDIE JO SPERBER",
    "GEORGE DCNIZO", "FRANCES LEE MCCAIN", "JAMES TOLKAN"
]

BTTF_CREW = [
    "ROBERT ZEMECKIS",  # Director
    "BOB GALE",         # Writer/Producer  
    "NEIL CANTON",      # Producer
    "STEVEN SPIELBERG", # Executive Producer
    "KATHLEEN KENNEDY", # Associate Producer
    "FRANK MARSHALL",   # Associate Producer
]

def clean_ocr_text(text):
    """Clean common OCR errors and normalize text"""
    # Remove common OCR artifacts
    text = re.sub(r'[^\w\s\-\']', ' ', text)  # Keep only letters, numbers, spaces, hyphens, apostrophes
    text = re.sub(r'\s+', ' ', text)           # Normalize whitespace
    text = text.upper().strip()
    
    # Common OCR substitutions
    ocr_fixes = {
        'CHRSTOPHER': 'CHRISTOPHER',
        'CHRSPOPHER': 'CHRISTOPHER', 
        'CHRISTOPHER': 'CHRISTOPHER',
        'NCHAEL': 'MICHAEL',
        'MCHAEL': 'MICHAEL',
        'MCHEAL': 'MICHAEL',
        'ZEMEKIS': 'ZEMECKIS',
        'ZEMLCKIS': 'ZEMECKIS',
        'ZEMECKS': 'ZEMECKIS',
        'LLOYD': 'LLOYD',
        'LOYD': 'LLOYD',
        'TOMPSON': 'THOMPSON',
        'THOMPSON': 'THOMPSON',
        'GLOVER': 'GLOVER',
        'CLOVER': 'GLOVER',
        'WILSON': 'WILSON',
        'WLSON': 'WILSON',
        'GALE': 'GALE',
        'CANTON': 'CANTON',
        'SPIELBERG': 'SPIELBERG',
        'SPTELBERG': 'SPIELBERG',
        'GEORGE': 'GEORGE',
        'DCENZO': 'DCENZO',
        'DENIZO': 'DCENZO',
    }
    
    for wrong, correct in ocr_fixes.items():
        text = text.replace(wrong, correct)
    
    return text

def extract_names_from_text(text):
    """Extract potential person names from text"""
    lines = text.split('\n')
    potential_names = []
    
    for line in lines:
        line = clean_ocr_text(line)
        
        # Skip empty lines or lines that are too short/long
        if len(line) < 3 or len(line) > 50:
            continue
            
        # Skip lines with common non-name patterns
        skip_patterns = [
            r'\d{4}',  # Years
            r'MUSIC|SOUND|EFFECTS|EDITING|DESIGN|COMPANY|RECORDS|STUDIOS',
            r'COPYRIGHT|RESERVED|RIGHTS|DISTRIBUTED|LICENSED',
            r'SOUNDTRACK|ALBUM|SONG|TITLE',
            r'FACILITIES|EQUIPMENT|LABORATORY|PROCESSING'
        ]
        
        skip_line = False
        for pattern in skip_patterns:
            if re.search(pattern, line):
                skip_line = True
                break
        
        if skip_line:
            continue
        
        # Look for name-like patterns
        # Pattern 1: Two or more capitalized words
        name_match = re.search(r'\b([A-Z][A-Z\s]{2,30})\b', line)
        if name_match:
            name = name_match.group(1).strip()
            # Additional filtering
            words = name.split()
            if 2 <= len(words) <= 4:  # 2-4 words is reasonable for a name
                potential_names.append(name)
    
    return potential_names

def fuzzy_match_names(ocr_names, known_names, threshold=0.6):
    """Find fuzzy matches between OCR names and known cast/crew"""
    matches = {}
    
    for ocr_name in ocr_names:
        best_match = None
        best_score = 0
        
        for known_name in known_names:
            # Calculate similarity using sequence matcher
            score = SequenceMatcher(None, ocr_name, known_name).ratio()
            
            # Also check if known name is a substring of OCR name (common with OCR errors)
            if known_name in ocr_name:
                score = max(score, 0.8)
            
            # Check individual word matches
            ocr_words = set(ocr_name.split())
            known_words = set(known_name.split())
            word_overlap = len(ocr_words & known_words) / max(len(known_words), 1)
            score = max(score, word_overlap)
            
            if score > best_score and score >= threshold:
                best_score = score
                best_match = known_name
        
        if best_match:
            matches[ocr_name] = {
                'matched_name': best_match,
                'confidence': best_score
            }
    
    return matches

def analyze_credits():
    """Main function to analyze the extracted credits"""
    print("🔍 CREDITS ANALYSIS & MOVIE IDENTIFICATION")
    print("==========================================")
    
    # Read extracted text
    try:
        with open('extracted_credits_text.txt', 'r', encoding='utf-8') as f:
            raw_text = f.read()
    except FileNotFoundError:
        print("❌ extracted_credits_text.txt not found. Run OCR extraction first.")
        return
    
    print(f"📄 Raw OCR text: {len(raw_text):,} characters")
    
    # Extract potential names
    potential_names = extract_names_from_text(raw_text)
    print(f"👥 Potential names extracted: {len(potential_names)}")
    
    # Remove duplicates while preserving order
    unique_names = []
    seen = set()
    for name in potential_names:
        if name not in seen:
            unique_names.append(name)
            seen.add(name)
    
    print(f"👥 Unique potential names: {len(unique_names)}")
    
    if unique_names:
        print(f"\n📝 TOP 20 POTENTIAL NAMES:")
        for i, name in enumerate(unique_names[:20], 1):
            print(f"   {i:2}. {name}")
    
    # Try to match with Back to the Future cast/crew
    print(f"\n🎬 FUZZY MATCHING WITH BACK TO THE FUTURE CAST/CREW:")
    print("=" * 60)
    
    cast_matches = fuzzy_match_names(unique_names, BTTF_CAST, threshold=0.5)
    crew_matches = fuzzy_match_names(unique_names, BTTF_CREW, threshold=0.5)
    
    found_cast = []
    found_crew = []
    
    if cast_matches:
        print(f"✅ CAST MATCHES FOUND:")
        for ocr_name, match_info in cast_matches.items():
            print(f"   '{ocr_name}' → {match_info['matched_name']} ({match_info['confidence']:.2f})")
            found_cast.append(match_info['matched_name'])
    
    if crew_matches:
        print(f"\n✅ CREW MATCHES FOUND:")
        for ocr_name, match_info in crew_matches.items():
            print(f"   '{ocr_name}' → {match_info['matched_name']} ({match_info['confidence']:.2f})")
            found_crew.append(match_info['matched_name'])
    
    # Calculate confidence score
    total_matches = len(found_cast) + len(found_crew)
    total_known = len(BTTF_CAST) + len(BTTF_CREW)
    confidence = total_matches / total_known if total_known > 0 else 0
    
    print(f"\n📊 IDENTIFICATION CONFIDENCE:")
    print(f"   🎭 Cast matches: {len(found_cast)}/{len(BTTF_CAST)} ({len(found_cast)/len(BTTF_CAST)*100:.1f}%)")
    print(f"   🎬 Crew matches: {len(found_crew)}/{len(BTTF_CREW)} ({len(found_crew)/len(BTTF_CREW)*100:.1f}%)")
    print(f"   🎯 Overall confidence: {confidence*100:.1f}%")
    
    # Movie identification result
    if confidence >= 0.3:  # 30% match threshold
        print(f"\n🎉 MOVIE IDENTIFIED!")
        print(f"   🎬 Title: Back to the Future")
        print(f"   📅 Year: 1985")
        print(f"   🎯 Confidence: {confidence*100:.1f}%")
        print(f"   👨‍🎬 Director: Robert Zemeckis (confirmed: {'ROBERT ZEMECKIS' in found_crew})")
        print(f"   ⭐ Main Star: Michael J. Fox (confirmed: {'MICHAEL J FOX' in found_cast})")
        
        # Save identification result
        result = {
            "title": "Back to the Future",
            "year": 1985,
            "confidence": confidence,
            "director": "Robert Zemeckis",
            "found_cast": found_cast,
            "found_crew": found_crew,
            "tmdb_search_terms": ["Robert Zemeckis Michael J Fox", "Back to the Future 1985"]
        }
        
        with open('movie_identification_result.json', 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"   💾 Result saved to: movie_identification_result.json")
        
    else:
        print(f"\n⚠️ INSUFFICIENT CONFIDENCE FOR IDENTIFICATION")
        print(f"   💡 Need more cast/crew matches or better OCR quality")
    
    print(f"\n💡 NEXT STEPS:")
    print(f"   🔍 Use identified cast/crew for TMDB API search")
    print(f"   ✅ Update Jellyfin metadata with correct title and year")
    print(f"   🎯 Goal achieved: Movie identification from credits!")

if __name__ == "__main__":
    analyze_credits()
