"""
Simple test to verify the padding fix for CRAFT detector
"""
import numpy as np
import cv2
from edocr2.keras_ocr.detection import pad_to_multiple

# Test pad_to_multiple with different shapes and dtypes
print("Testing pad_to_multiple function...")

# Test 1: uint8 image with 82x100
img_uint8 = np.zeros((82, 100, 3), dtype=np.uint8)
padded = pad_to_multiple(img_uint8, 6)
print(f"Test 1 (uint8, 82x100): Original={img_uint8.shape}, Padded={padded.shape}")
assert padded.shape[0] % 6 == 0 and padded.shape[1] % 6 == 0, "Failed: not divisible by 6"

# Test 2: float32 image with 82x100
img_float32 = np.zeros((82, 100, 3), dtype=np.float32)
padded = pad_to_multiple(img_float32, 6)
print(f"Test 2 (float32, 82x100): Original={img_float32.shape}, Padded={padded.shape}")
assert padded.shape[0] % 6 == 0 and padded.shape[1] % 6 == 0, "Failed: not divisible by 6"

# Test 3: Already correct size
img_correct = np.zeros((84, 102, 3), dtype=np.uint8)
padded = pad_to_multiple(img_correct, 6)
print(f"Test 3 (84x102, already correct): Original={img_correct.shape}, Padded={padded.shape}")
assert padded.shape == img_correct.shape, "Failed: should not change"

# Test 4: Various odd sizes
test_sizes = [(82, 100), (77, 95), (100, 100), (1, 1), (5, 5)]
for h, w in test_sizes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    padded = pad_to_multiple(img, 6)
    assert padded.shape[0] % 6 == 0 and padded.shape[1] % 6 == 0, f"Failed for size {h}x{w}"
    print(f"Test {(h, w)}: {img.shape} -> {padded.shape} ✓")

print("\nAll tests passed! ✓")
print("\nThe padding fix is working correctly.")
print("The '82 not divisible by 6' error should now be resolved.")
