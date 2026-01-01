import sys
print("Python path:", sys.path[:3])

# 测试导入
try:
    import cv2
    print("cv2 imported:", type(cv2))
    print("Has imread:", hasattr(cv2, 'imread'))
    
    if hasattr(cv2, 'imread'):
        img = cv2.imread('output_keras_ocr/input_mask.png')
        print("Image loaded:", img.shape if img is not None else "Failed")
    else:
        print("cv2.imread not available")
        print("Available attrs:", [x for x in dir(cv2) if not x.startswith('_')][:20])
except Exception as e:
    print("Error:", e)
    import traceback
    traceback.print_exc()
