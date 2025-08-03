#!/usr/bin/env python3
"""
Debug FFmpeg crop filter issue
"""

def test_crop_filter():
    # Test the crop filter string construction
    crop_filter = "crop=720:1:0:380,fps=15"
    print(f"Crop filter: '{crop_filter}'")
    print(f"Length: {len(crop_filter)}")
    print(f"Bytes: {crop_filter.encode('utf-8')}")
    
    # Test in list
    cmd_part = ["-vf", crop_filter]
    print(f"Command part: {cmd_part}")
    print(f"Joined: {' '.join(cmd_part)}")
    
    # Test with f-string
    test_var = "380"
    crop_filter2 = f"crop=720:1:0:{test_var},fps=15"
    print(f"F-string version: '{crop_filter2}'")
    
if __name__ == "__main__":
    test_crop_filter()
