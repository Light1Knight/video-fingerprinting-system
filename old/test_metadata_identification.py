#!/usr/bin/env python3
"""
Test script for metadata-based video identification.
This demonstrates the new hybrid identification system.
"""

import sys
import os
import json
from smart_api_client import SmartFingerprintAPIClient

def test_metadata_search():
    """Test metadata-based search functionality."""
    print("🎭 Testing Metadata-Based Video Identification")
    print("=" * 50)
    
    # Initialize client with Cloudflare Workers API
    client = SmartFingerprintAPIClient('https://video-fingerprinting.your-worker.workers.dev')
    
    # Test connection
    print("📡 Testing API connection...")
    health = client.test_connection()
    if 'error' in health:
        print(f"❌ Connection failed: {health['error']}")
        return
    print("✅ Connected to API successfully")
    
    # Test cases for metadata search
    test_cases = [
        {
            'name': 'The Dark Knight (2008)',
            'title': 'The Dark Knight',
            'year': 2008,
            'directors': ['Christopher Nolan'],
            'cast': ['Christian Bale', 'Heath Ledger', 'Aaron Eckhart', 'Michael Caine'],
            'writers': ['Jonathan Nolan', 'Christopher Nolan'],
        },
        {
            'name': 'Inception (2010)',
            'title': 'Inception',
            'year': 2010,
            'directors': ['Christopher Nolan'],
            'cast': ['Leonardo DiCaprio', 'Marion Cotillard', 'Tom Hardy', 'Ellen Page'],
            'writers': ['Christopher Nolan'],
        },
        {
            'name': 'Partial Match Test',
            'title': 'Dark Knight',  # Partial title
            'year': 2008,
            'directors': ['Christopher Nolan'],
            'cast': ['Christian Bale', 'Heath Ledger'],
        }
    ]
    
    print("\n🔍 Testing Metadata Search...")
    print("-" * 30)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{i}. Testing: {test_case['name']}")
        
        # Perform metadata search
        result = client.search_metadata(
            title=test_case['title'],
            year=test_case.get('year'),
            directors=test_case.get('directors'),
            cast=test_case.get('cast'),
            writers=test_case.get('writers'),
            threshold=65  # Lower threshold for testing
        )
        
        if 'error' in result:
            print(f"   ❌ Error: {result['error']}")
            continue
            
        matches = result.get('matches', [])
        print(f"   📊 Found {len(matches)} matches")
        
        if matches:
            for j, match in enumerate(matches[:3], 1):  # Show top 3 matches
                similarity = match.get('similarity_score', 0)
                confidence = match.get('confidence_level', 'unknown')
                title = match.get('title', 'Unknown')
                year = match.get('year', 'Unknown')
                
                print(f"   {j}. {title} ({year}) - {similarity}% similarity ({confidence})")
                
                # Show similarity breakdown
                components = match.get('similarity_components', {})
                if components:
                    print(f"      Components: Title:{components.get('title', 0):.0f}% "
                          f"Year:{components.get('year', 0):.0f}% "
                          f"Director:{components.get('directors', 0):.0f}% "
                          f"Cast:{components.get('cast', 0):.0f}%")
        else:
            print("   📭 No matches found")

def test_metadata_contribution():
    """Test contributing fingerprints with metadata."""
    print("\n\n📤 Testing Metadata Contribution")
    print("=" * 50)
    
    client = SmartFingerprintAPIClient('https://video-fingerprinting.your-worker.workers.dev')
    
    # Create a test fingerprint with metadata
    test_data = {
        'fingerprint_code': 'TEST_METADATA_001_ABCD1234EFGH5678',
        'title': 'The Dark Knight',
        'year': 2008,
        'duration': 152,
        'content_type': 'movie',
        'directors': ['Christopher Nolan'],
        'cast_members': ['Christian Bale', 'Heath Ledger', 'Aaron Eckhart', 'Michael Caine', 'Gary Oldman'],
        'writers': ['Jonathan Nolan', 'Christopher Nolan'],
        'imdb_id': 'tt0468569',
        'contributor_hash': 'test_user_123'
    }
    
    print(f"📝 Contributing: {test_data['title']} ({test_data['year']})")
    print(f"   Directors: {', '.join(test_data['directors'])}")
    print(f"   Cast: {', '.join(test_data['cast_members'][:3])}...")
    
    result = client.store_fingerprint(**test_data)
    
    if 'error' in result:
        print(f"❌ Error: {result['error']}")
    else:
        print(f"✅ {result.get('message', 'Success')}")
        print(f"   Action: {result.get('action', 'unknown')}")
        print(f"   Confidence: {result.get('confidence_level', 'unknown')}")

def test_hybrid_search():
    """Test the hybrid search approach (metadata first, then visual)."""
    print("\n\n🔄 Testing Hybrid Search Approach")
    print("=" * 50)
    
    client = SmartFingerprintAPIClient('https://video-fingerprinting.your-worker.workers.dev')
    
    # Simulate what the Jellyfin plugin would do
    movie_metadata = {
        'title': 'The Dark Knight',
        'year': 2008,
        'directors': ['Christopher Nolan'],
        'cast': ['Christian Bale', 'Heath Ledger', 'Aaron Eckhart'],
        'writers': ['Jonathan Nolan', 'Christopher Nolan']
    }
    
    print(f"🎬 Processing: {movie_metadata['title']} ({movie_metadata['year']})")
    
    # Step 1: Try metadata identification
    print("\n1️⃣ Attempting metadata identification...")
    metadata_result = client.search_metadata(**movie_metadata, threshold=75)
    
    if 'error' not in metadata_result and metadata_result.get('matches'):
        best_match = metadata_result['matches'][0]
        similarity = best_match.get('similarity_score', 0)
        
        if similarity >= 75:
            print(f"   ✅ Instant match found! {similarity}% similarity")
            print(f"   📋 Title: {best_match.get('title')}")
            print(f"   📅 Year: {best_match.get('year')}")
            print(f"   🎯 Confidence: {best_match.get('confidence_level')}")
            print("   ⚡ No visual processing needed!")
            return
    
    print("   📭 No confident metadata match found")
    
    # Step 2: Fallback to visual fingerprinting
    print("\n2️⃣ Falling back to visual fingerprinting...")
    print("   🎥 [Simulated] Generating visual fingerprint...")
    print("   🔍 [Simulated] Searching visual database...")
    
    # Simulate visual search (this would be the actual fingerprint search)
    visual_fingerprint = "SIMULATED_VISUAL_FINGERPRINT_ABCD1234"
    visual_result = client.search_fingerprint(visual_fingerprint)
    
    if 'error' not in visual_result and visual_result.get('matches'):
        print("   ✅ Visual match found!")
    else:
        print("   📭 No visual matches found")
        print("   💾 Would contribute new fingerprint to database")

def main():
    """Run all metadata identification tests."""
    print("🚀 Video Fingerprinting - Metadata Identification Tests")
    print("=" * 60)
    
    try:
        # Test metadata search
        test_metadata_search()
        
        # Test metadata contribution
        test_metadata_contribution()
        
        # Test hybrid approach
        test_hybrid_search()
        
        print("\n\n🎉 All tests completed!")
        print("\n💡 Key Benefits of Metadata Identification:")
        print("   • ⚡ Instant results (no video processing needed)")
        print("   • 🎯 High accuracy with good metadata")
        print("   • 🔄 Perfect complement to visual fingerprinting")
        print("   • 📊 Builds comprehensive community database")
        print("   • 🌍 Works globally via Cloudflare")
        
    except KeyboardInterrupt:
        print("\n\n🛑 Tests interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")

if __name__ == "__main__":
    main()
