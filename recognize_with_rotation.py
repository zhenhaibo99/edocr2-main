"""
增强版图纸识别 - 支持多角度文本检测
这个版本会对图像进行多角度旋转来检测倾斜的文本
"""
import cv2
import numpy as np
import os

try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except ImportError:
    HAS_PDF2IMAGE = False

def rotate_image(image, angle):
    """
    旋转图像指定角度
    """
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), 
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(255, 255, 255))
    return rotated

def rotate_point_back(x, y, angle, img_shape):
    """
    将旋转后的坐标转换回原始坐标
    """
    h, w = img_shape[:2]
    center_x, center_y = w // 2, h // 2
    
    # 转换为弧度
    angle_rad = np.radians(-angle)  # 负角度因为要反向旋转
    
    # 平移到原点
    x_shifted = x - center_x
    y_shifted = y - center_y
    
    # 旋转
    x_rotated = x_shifted * np.cos(angle_rad) - y_shifted * np.sin(angle_rad)
    y_rotated = x_shifted * np.sin(angle_rad) + y_shifted * np.cos(angle_rad)
    
    # 平移回去
    x_original = x_rotated + center_x
    y_original = y_rotated + center_y
    
    return int(x_original), int(y_original)

def recognize_multi_angle(input_file, output_folder='output_multiangle'):
    """
    多角度识别图纸
    """
    print("="*60)
    print("📋 多角度机加工图纸识别系统")
    print("="*60)
    print(f"输入文件: {input_file}")
    print(f"输出目录: {output_folder}")
    print("="*60)
    
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    # 读取图像
    print("\n步骤1: 读取图纸文件...")
    if input_file.lower().endswith('.pdf'):
        if not HAS_PDF2IMAGE:
            print("❌ PDF文件需要 pdf2image 模块")
            print("   请先运行: pip install pdf2image")
            return
        images = convert_from_path(input_file)
        img = np.array(images[0])
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        print(f"✅ 完成 (PDF) - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
    else:
        img = cv2.imread(input_file)
        if img is None:
            print(f"❌ 无法读取图像: {input_file}")
            return
        print(f"✅ 完成 - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
    
    # 要测试的旋转角度
    angles_to_test = [0, 45, 90, 135, 180, 270]  # 可以检测多个方向的文本
    
    print(f"\n步骤2: 多角度检测（测试 {len(angles_to_test)} 个角度）...")
    
    all_results = []
    
    for angle in angles_to_test:
        print(f"   → 检测角度 {angle}°...")
        
        # 旋转图像
        if angle == 0:
            rotated_img = img.copy()
        else:
            rotated_img = rotate_image(img, angle)
        
        # 保存旋转后的图像用于调试
        debug_path = os.path.join(output_folder, f'rotated_{angle}.png')
        cv2.imwrite(debug_path, rotated_img)
        
        # 简单的文本检测（使用轮廓检测）
        gray = cv2.cvtColor(rotated_img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 形态学操作连接文字
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        
        # 查找轮廓
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 筛选可能的文本区域
        text_regions = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect_ratio = w / h if h > 0 else 0
            
            # 过滤条件：合理的宽高比和面积
            if (100 < area < 50000 and 
                0.2 < aspect_ratio < 20 and 
                w > 10 and h > 10):
                
                # 将坐标转换回原始图像
                if angle != 0:
                    x_orig, y_orig = rotate_point_back(x, y, angle, img.shape)
                    x_orig2, y_orig2 = rotate_point_back(x+w, y+h, angle, img.shape)
                    w_orig = abs(x_orig2 - x_orig)
                    h_orig = abs(y_orig2 - y_orig)
                else:
                    x_orig, y_orig, w_orig, h_orig = x, y, w, h
                
                text_regions.append({
                    'angle': angle,
                    'bbox': (x_orig, y_orig, w_orig, h_orig),
                    'area': area
                })
        
        print(f"      检测到 {len(text_regions)} 个潜在文本区域")
        all_results.extend(text_regions)
    
    print(f"\n✅ 总共检测到 {len(all_results)} 个文本区域")
    
    # 可视化所有检测结果
    print("\n步骤3: 生成可视化结果...")
    vis_img = img.copy()
    
    # 用不同颜色标记不同角度检测到的文本
    colors = {
        0: (0, 255, 0),      # 绿色 - 水平
        45: (255, 0, 0),     # 蓝色 - 45度
        90: (0, 0, 255),     # 红色 - 90度
        135: (255, 255, 0),  # 青色 - 135度
        180: (255, 0, 255),  # 品红 - 180度
        270: (0, 255, 255)   # 黄色 - 270度
    }
    
    for result in all_results:
        angle = result['angle']
        x, y, w, h = result['bbox']
        color = colors.get(angle, (128, 128, 128))
        cv2.rectangle(vis_img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(vis_img, f"{angle}°", (x, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    output_path = os.path.join(output_folder, 'detection_multiangle.png')
    cv2.imwrite(output_path, vis_img)
    print(f"✅ 可视化已保存: {output_path}")
    
    # 保存检测结果到CSV
    import csv
    csv_path = os.path.join(output_folder, 'detected_regions.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['角度', 'X坐标', 'Y坐标', '宽度', '高度', '面积'])
        for result in all_results:
            angle = result['angle']
            x, y, w, h = result['bbox']
            area = result['area']
            writer.writerow([angle, x, y, w, h, area])
    
    print(f"✅ 检测区域已保存: {csv_path}")
    
    print("\n" + "="*60)
    print("📊 检测结果统计:")
    print("-" * 60)
    for angle in angles_to_test:
        count = sum(1 for r in all_results if r['angle'] == angle)
        print(f"   {angle:3d}° 方向: {count:3d} 个区域")
    print("="*60)
    
    print("\n💡 提示:")
    print("   - 绿色框：水平文本（0°）")
    print("   - 蓝色框：45°倾斜文本")
    print("   - 红色框：垂直文本（90°）")
    print("   - 其他颜色：其他角度的文本")
    print("\n   查看 detection_multiangle.png 了解检测情况")
    print("="*60)

if __name__ == '__main__':
    from config import INPUT_PDF
    # 先尝试转换PDF，如果失败则使用已转换的PNG
    input_file = INPUT_PDF
    if not HAS_PDF2IMAGE and input_file.endswith('.pdf'):
        print("⚠️  pdf2image未安装，尝试使用output/input_mask.png...")
        if os.path.exists('output/input_mask.png'):
            input_file = 'output/input_mask.png'
        else:
            print("❌ 请先安装 pdf2image 或提供图像文件")
            print("   pip install pdf2image")
            exit(1)
    
    recognize_multi_angle(input_file)
