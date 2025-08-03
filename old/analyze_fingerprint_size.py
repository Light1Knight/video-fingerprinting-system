#!/usr/bin/env python3
"""
Calculate fingerprint size for database planning
"""
import json
import sys
from datetime import datetime

# Sample fingerprint structure (based on actual code)
sample_fingerprint = {
    'file_path': '/path/to/video/movie_title_2023.mp4',
    'filename': 'movie_title_2023.mp4',
    'duration': 7200.5,  # 2 hours
    'resolution': '1920x1080',
    'fps': 23.976,
    'file_size': 4000000000,  # ~4GB
    'segments_analyzed': 12,  # 2 hour movie = 12 segments
    'segment_fingerprints': [
        {
            'start_time': 0,
            'duration': 600,
            'frames_analyzed': 450,
            'grid_averages': [[125.5, 98.2, 203.7, 45.9, 167.3, 89.1],
                            [78.4, 234.6, 12.8, 156.9, 91.2, 200.5],
                            [145.8, 67.3, 189.4, 223.1, 34.7, 102.9],
                            [88.6, 177.2, 56.8, 198.5, 134.9, 76.3]],
            'segment_code': 'ABCD1234EFGH5678IJKL9012'
        }
        # ... repeat for each segment (multiply by segments_analyzed)
    ],
    'fingerprint_code': 'MOVIE_2023_ABCD1234EFGH5678',
    'created_at': '2025-07-29T10:30:45.123456',
    'fingerprint_version': '1.0',
    'title_info': {
        'current_title': 'Movie Title (2023)',
        'verified': True,
        'source': 'tmdb_api',
        'confidence': 0.95,
        'verification_history': [
            {
                'title': 'movie_title_2023.mp4',
                'source': 'filename_extraction',
                'verified': False,
                'confidence': 0.3,
                'timestamp': '2025-07-29T10:30:45.123456'
            },
            {
                'title': 'Movie Title (2023)',
                'source': 'tmdb_api',
                'verified': True,
                'confidence': 0.95,
                'timestamp': '2025-07-29T10:35:22.789012'
            }
        ]
    }
}

# Create full segment data (12 segments for 2-hour movie)
full_segments = []
for i in range(12):
    segment = {
        'start_time': i * 600,
        'duration': 600,
        'frames_analyzed': 450,
        'grid_averages': [[125.5, 98.2, 203.7, 45.9, 167.3, 89.1],
                        [78.4, 234.6, 12.8, 156.9, 91.2, 200.5],
                        [145.8, 67.3, 189.4, 223.1, 34.7, 102.9],
                        [88.6, 177.2, 56.8, 198.5, 134.9, 76.3]],
        'segment_code': f'ABCD1234EFGH5678IJKL{i:04d}'
    }
    full_segments.append(segment)

sample_fingerprint['segment_fingerprints'] = full_segments

# Calculate sizes
json_str = json.dumps(sample_fingerprint, indent=None)
json_pretty = json.dumps(sample_fingerprint, indent=2)

print("🔍 FINGERPRINT SIZE ANALYSIS")
print("=" * 50)
print(f"📊 Sample fingerprint (2-hour movie, 12 segments):")
print(f"   • JSON (compact): {len(json_str):,} bytes ({len(json_str)/1024:.1f} KB)")
print(f"   • JSON (pretty):  {len(json_pretty):,} bytes ({len(json_pretty)/1024:.1f} KB)")
print()

# Break down by components
base_metadata = {k: v for k, v in sample_fingerprint.items() if k != 'segment_fingerprints'}
metadata_size = len(json.dumps(base_metadata))
segments_size = len(json.dumps(sample_fingerprint['segment_fingerprints']))

print(f"📋 Component breakdown:")
print(f"   • Base metadata: {metadata_size:,} bytes ({metadata_size/1024:.1f} KB)")
print(f"   • Segment data:  {segments_size:,} bytes ({segments_size/1024:.1f} KB)")
print(f"   • Segments/total: {segments_size/len(json_str)*100:.1f}%")
print()

# Calculate for different video lengths
print(f"📏 Size by video length:")
segment_avg = segments_size / 12  # Average per segment
for duration_hours in [0.5, 1, 1.5, 2, 3, 4, 6]:
    segments = max(1, int(duration_hours * 6))  # 6 segments per hour (10min each)
    estimated_size = metadata_size + (segment_avg * segments)
    print(f"   • {duration_hours:3.1f}h ({segments:2d} segments): {estimated_size:5.0f} bytes ({estimated_size/1024:4.1f} KB)")

print()

# Database storage estimates
print(f"💾 DATABASE STORAGE ESTIMATES:")
print("=" * 50)

# Core fingerprint data (without full metadata)
core_data = {
    'fingerprint_code': sample_fingerprint['fingerprint_code'],
    'segment_fingerprints': [{'segment_code': s['segment_code']} for s in full_segments],
    'duration': sample_fingerprint['duration'],
    'title_info': {
        'current_title': sample_fingerprint['title_info']['current_title'],
        'verified': sample_fingerprint['title_info']['verified'],
        'confidence': sample_fingerprint['title_info']['confidence']
    }
}

core_size = len(json.dumps(core_data))
print(f"🎯 Core fingerprint (for matching): {core_size:,} bytes ({core_size/1024:.1f} KB)")

# Just the essential matching data
minimal_data = {
    'fingerprint_code': sample_fingerprint['fingerprint_code'],
    'segment_codes': [s['segment_code'] for s in full_segments],
    'title': sample_fingerprint['title_info']['current_title']
}
minimal_size = len(json.dumps(minimal_data))
print(f"⚡ Minimal (codes only): {minimal_size:,} bytes ({minimal_size/1024:.1f} KB)")

print()
print(f"📊 STORAGE SCALABILITY:")
print("=" * 30)

fingerprint_sizes = {
    'Full fingerprint': len(json_str),
    'Core data': core_size,
    'Minimal data': minimal_size
}

for name, size in fingerprint_sizes.items():
    print(f"\n{name}: {size} bytes each")
    for count in [1000, 10000, 100000, 1000000]:
        total_mb = (size * count) / (1024 * 1024)
        if total_mb < 1000:
            print(f"   • {count:7,} videos: {total_mb:6.1f} MB")
        else:
            print(f"   • {count:7,} videos: {total_mb/1024:6.1f} GB")

print("\n🎬 CONCLUSION:")
print("=" * 20)
print("• Each fingerprint averages 2-4 KB (depending on video length)")
print("• 1 million movies ≈ 2-4 GB database storage")
print("• Highly efficient for large-scale video databases!")
print("• Segment codes (24 chars each) are the key matching data")
