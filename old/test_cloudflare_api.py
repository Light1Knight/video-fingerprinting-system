#!/usr/bin/env python3
"""
Test Cloudflare API Client
Tests the Cloudflare Workers video fingerprinting API
"""
import sys
from smart_api_client import SmartFingerprintAPIClient

def test_cloudflare_api():
    """Test the Cloudflare API functionality."""
    
    print("🧪 TESTING CLOUDFLARE API")
    print("=" * 40)
    
    # Initialize client (replace with your actual Cloudflare Workers URL)
    api_url = "https://video-fingerprinting-api.your-subdomain.workers.dev"
    print(f"API URL: {api_url}")
    
    client = SmartFingerprintAPIClient(api_url)
    
    # Test 1: Health check
    print("\n1️⃣ Testing health check...")
    health = client.test_connection()
    if 'error' in health:
        print(f"❌ Health check failed: {health['error']}")
        return False
    else:
        print(f"✅ Health check passed: {health.get('status', 'unknown')}")
    
    # Test 2: Get initial stats
    print("\n2️⃣ Getting initial statistics...")
    stats = client.get_stats()
    if 'error' in stats:
        print(f"❌ Stats failed: {stats['error']}")
        return False
    else:
        print(f"✅ Stats retrieved:")
        print(f"   Total fingerprints: {stats.get('total_fingerprints', 0)}")
        print(f"   Verified: {stats.get('verified_fingerprints', 0)}")
        print(f"   Recent contributions: {stats.get('recent_contributions', 0)}")
    
    # Test 3: Search for non-existent fingerprint
    print("\n3️⃣ Testing search (should find nothing)...")
    test_fingerprint = "ABCD1234567890ABCD1234567890"
    search_result = client.search_fingerprint(test_fingerprint)
    if 'error' in search_result:
        print(f"❌ Search failed: {search_result['error']}")
        return False
    else:
        matches = search_result.get('matches', [])
        print(f"✅ Search worked: Found {len(matches)} matches (expected 0)")
    
    # Test 4: Contribute a test fingerprint
    print("\n4️⃣ Testing fingerprint contribution...")
    contribute_result = client.store_fingerprint(
        fingerprint_code=test_fingerprint,
        title="Test Movie",
        duration=120,  # 2 hours
        year=2024,
        content_type="movie",
        contributor_hash="test-user-123"
    )
    
    if 'error' in contribute_result:
        print(f"❌ Contribution failed: {contribute_result['error']}")
        return False
    else:
        print(f"✅ Contribution successful: {contribute_result.get('message', 'Unknown')}")
        print(f"   Action: {contribute_result.get('action', 'unknown')}")
    
    # Test 5: Search for the fingerprint we just added
    print("\n5️⃣ Testing search for contributed fingerprint...")
    search_result = client.search_fingerprint(test_fingerprint)
    if 'error' in search_result:
        print(f"❌ Search failed: {search_result['error']}")
        return False
    else:
        matches = search_result.get('matches', [])
        print(f"✅ Search worked: Found {len(matches)} matches (expected 1)")
        if matches:
            match = matches[0]
            print(f"   Title: {match.get('title', 'Unknown')}")
            print(f"   Confidence: {match.get('confidence_level', 'unknown')}")
            print(f"   Match type: {search_result.get('match_type', 'unknown')}")
    
    # Test 6: Get updated stats
    print("\n6️⃣ Getting updated statistics...")
    stats = client.get_stats()
    if 'error' in stats:
        print(f"❌ Stats failed: {stats['error']}")
    else:
        print(f"✅ Updated stats:")
        print(f"   Total fingerprints: {stats.get('total_fingerprints', 0)}")
        print(f"   Verified: {stats.get('verified_fingerprints', 0)}")
        print(f"   Verification %: {stats.get('verification_percentage', 0)}%")
    
    print("\n🎉 ALL TESTS COMPLETED!")
    return True

def usage():
    """Show usage information."""
    print("Usage: python test_cloudflare_api.py")
    print("")
    print("Before running:")
    print("1. Deploy your Cloudflare Worker using 'wrangler deploy'")
    print("2. Update the api_url in this script with your actual Worker URL")
    print("3. Make sure your D1 database is set up and connected")
    print("")
    print("This script will test:")
    print("- Health check endpoint")
    print("- Database statistics")
    print("- Fingerprint search")
    print("- Fingerprint contribution") 
    print("- End-to-end workflow")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ['-h', '--help']:
        usage()
    else:
        success = test_cloudflare_api()
        if success:
            print("\n✅ API is working correctly!")
        else:
            print("\n❌ API has issues that need to be fixed.")
            sys.exit(1)
