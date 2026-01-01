"""
对检测到的倾斜文本区域进行OCR识别
特别针对45度倾斜的角度标注
"""
import cv2
import numpy as np
import os
import csv

try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except ImportError:
    HAS_PDF2IMAGE = False

def rotate_region(image, bbox, angle):
    """
    提取并旋转指定区域，使其变为水平
    """
    x, y, w, h = bbox
    
    # 扩展边界以避免裁剪
    padding = max(w, h)
    x_start = max(0, x - padding)
    y_start = max(0, y - padding)
    x_end = min(image.shape[1], x + w + padding)
    y_end = min(image.shape[0], y + h + padding)
    
    # 提取区域
    region = image[y_start:y_end, x_start:x_end].copy()
    
    # 计算新的中心点
    center_x = x - x_start + w // 2
    center_y = y - y_start + h // 2
    
    # 旋转使文本变为水平
    h_r, w_r = region.shape[:2]
    M = cv2.getRotationMatrix2D((center_x, center_y), -angle, 1.0)
    rotated = cv2.warpAffine(region, M, (w_r, h_r), 
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(255, 255, 255))
    
    # 重新提取中心区域
    margin = padding // 2
    final = rotated[margin:margin+h+w, margin:margin+w+h]
    
    return final

def recognize_rotated_text(input_file=None, 
                          csv_file='output_multiangle/detected_regions.csv',
                          output_folder='output_rotated_ocr'):
    """
    对检测到的倾斜文本进行OCR识别
    """
    if input_file is None:
        from config import INPUT_PDF
        input_file = INPUT_PDF
    
    print("="*60)
    print("📋 倾斜文本OCR识别系统")
    print("="*60)
    
    os.makedirs(output_folder, exist_ok=True)
    
    # 读取图像
    print("\n步骤1: 读取图纸...")
    if input_file.lower().endswith('.pdf'):
        if not HAS_PDF2IMAGE:
            # 尝试使用已有的PNG
            if os.path.exists('output/input_mask.png'):
                input_file = 'output/input_mask.png'
            else:
                print("❌ 需要 pdf2image 模块")
                return
        else:
            images = convert_from_path(input_file)
            img = np.array(images[0])
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    if not input_file.endswith('.pdf') or not HAS_PDF2IMAGE:
        img = cv2.imread(input_file if not input_file.endswith('.pdf') else 'output/input_mask.png')
    
    print(f"✅ 图像尺寸: {img.shape[1]}x{img.shape[0]}")
    
    # 加载OCR模型
    print("\n步骤2: 加载OCR模型...")
    from edocr2 import tools
    from edocr2.keras_ocr.recognition import Recognizer
    
    # 加载尺寸识别模型（通常能识别角度标注）
    dim_model = 'edocr2/models/recognizer_dimensions_2.keras'
    alphabet_dim = tools.ocr_pipelines.read_alphabet(dim_model)
    recognizer_dim = Recognizer(alphabet=alphabet_dim)
    recognizer_dim.model.load_weights(dim_model)
    print("✅ 模型已加载")
    
    # 读取检测到的区域
    print("\n步骤3: 读取检测区域...")
    regions_by_angle = {}
    
    with open(csv_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            angle = int(row['角度'])
            x = int(row['X坐标'])
            y = int(row['Y坐标'])
            w = int(row['宽度'])
            h = int(row['高度'])
            
            if angle not in regions_by_angle:
                regions_by_angle[angle] = []
            
            regions_by_angle[angle].append((x, y, w, h))
    
    print(f"✅ 共有 {sum(len(v) for v in regions_by_angle.values())} 个区域")
    
    # 重点识别45度倾斜的文本
    print("\n步骤4: 识别倾斜文本（重点：45°角度标注）...")
    
    target_angles = [45, 40, 50, 35, 55]  # 优先处理这些角度
    results = []
    
    for angle in target_angles:
        if angle not in regions_by_angle:
            continue
            
        regions = regions_by_angle[angle]
        print(f"\n   处理 {angle}° 方向的 {len(regions)} 个区域:")
        
        for idx, (x, y, w, h) in enumerate(regions):
            # 跳过太小的区域
            if w < 15 or h < 8 or w * h < 200:
                continue
            
            try:
                # 提取并旋转区域
                rotated_region = rotate_region(img, (x, y, w, h), angle)
                
                # 保存旋转后的区域用于调试
                debug_path = os.path.join(output_folder, f'region_{angle}deg_{idx}.png')
                cv2.imwrite(debug_path, rotated_region)
                
                # OCR识别
                # 转换为灰度
                if len(rotated_region.shape) == 3:
                    gray = cv2.cvtColor(rotated_region, cv2.COLOR_BGR2GRAY)
                else:
                    gray = rotated_region
                
                # 二值化
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                # 使用识别器
                # Recognizer.recognize 方法期望 RGB 图像
                h_img, w_img = binary.shape
                if h_img > 0 and w_img > 0:
                    # 转换为RGB
                    rgb_region = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
                    
                    # 使用recognize方法
                    text = recognizer_dim.recognize(image=rgb_region)
                    
                    if text and len(text.strip()) > 0:
                        print(f"      区域 {idx}: [{x}, {y}, {w}x{h}] -> '{text}'")
                        results.append({
                            'angle': angle,
                            'bbox': (x, y, w, h),
                            'text': text,
                            'debug_img': debug_path
                        })
                
            except Exception as e:
                print(f"      区域 {idx} 识别失败: {e}")
                continue
    
    # 保存结果
    print(f"\n步骤5: 保存识别结果...")
    result_csv = os.path.join(output_folder, 'ocr_results.csv')
    with open(result_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['角度', 'X坐标', 'Y坐标', '宽度', '高度', '识别文本', '调试图像'])
        
        for r in results:
            angle = r['angle']
            x, y, w, h = r['bbox']
            text = r['text']
            debug_img = r['debug_img']
            writer.writerow([angle, x, y, w, h, text, debug_img])
    
    print(f"✅ 结果已保存: {result_csv}")
    
    print("\n" + "="*60)
    print(f"📊 识别结果总结:")
    print("-" * 60)
    print(f"   总共识别出: {len(results)} 个文本")
    
    # 查找可能的角度标注
    angle_texts = [r for r in results if '°' in r['text'] or any(c.isdigit() for c in r['text'])]
    if angle_texts:
        print(f"\n   🎯 可能的角度标注:")
        for r in angle_texts:
            print(f"      - '{r['text']}' (倾斜{r['angle']}°) 位置:[{r['bbox'][0]}, {r['bbox'][1]}]")
    
    print("="*60)
    
    return results

if __name__ == '__main__':
    recognize_rotated_text()
