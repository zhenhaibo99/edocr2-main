"""
倾斜文本OCR识别系统
============================

本脚本专门用于识别工程图纸中倾斜放置的文本，特别是45度角度标注。

核心功能
--------
1. 倾斜文本旋转矫正
   - 提取倾斜文本区域
   - 旋转至水平方向
   - 避免边界裁剪

2. OCR识别
   - 使用keras-ocr尺寸识别模型
   - 专门识别角度标注（如"45°"、"30°"等）
   - 自适应二值化处理

3. 结果过滤和保存
   - 过滤过小的区域
   - 标注可能的角度数值
   - 保存调试图像

应用场景
--------
- 工程图纸角度标注识别
- 倾斜放置的尺寸标注
- 45度方向的文字说明
- 旋转视图中的文本

工作流程
--------
Step 1: 读取图纸文件（PDF或图像）
Step 2: 加载OCR识别模型（keras-ocr尺寸模型）
Step 3: 读取检测区域（从multiangle结果CSV）
Step 4: 提取并旋转倾斜文本区域
  ├─ 扩展边界（避免裁剪）
  ├─ 旋转至水平
  ├─ 裁剪中心区域
  └─ OCR识别
Step 5: 保存识别结果和调试图像

算法原理
--------
1. 区域提取与扩展
   - 在原始区域周围添加padding
   - padding大小为区域最大边长
   - 确保旋转后不会裁剪文本

2. 坐标变换
   - 计算区域在扩展图像中的相对中心点
   - 以该中心点为轴旋转
   - 旋转角度为负值（反向旋转到水平）

3. OCR识别
   - 灰度化 → Otsu二值化
   - 转换为RGB格式（模型要求）
   - 使用keras-ocr识别器

输入
----
- input_file: PDF或图像文件路径（从config.py读取）
- csv_file: 检测区域CSV文件（来自recognize_multiangle.py）
  格式：角度,X坐标,Y坐标,宽度,高度,面积

输出
----
output_rotated_ocr/
  ├── ocr_results.csv        # OCR识别结果
  └── region_*deg_*.png      # 旋转后的文本区域图像（调试用）

重点处理角度
----------
45°, 40°, 50°, 35°, 55° - 常见的角度标注方向

过滤条件
--------
- 宽度 ≥ 15像素
- 高度 ≥ 8像素
- 面积 ≥ 200像素

使用示例
--------
python recognize_rotated_ocr.py

前置要求
--------
1. 已运行recognize_multiangle.py生成检测区域CSV
2. 已有keras-ocr尺寸识别模型

注意事项
--------
1. 本脚本依赖recognize_multiangle.py的输出
2. 只处理特定角度范围（35-55度）的文本
3. 旋转可能引入边缘模糊，影响识别准确度
4. 过小的区域会被自动跳过

作者：AI辅助开发
日期：2026-01-01
版本：1.0
"""

# ============================================================
# 第一部分：导入依赖库
# ============================================================
import cv2                       # OpenCV图像处理库
import numpy as np               # 数值计算
import os                        # 文件和目录操作
import csv                       # CSV文件读写

# 尝试导入PDF处理库（可选依赖）
try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except ImportError:
    HAS_PDF2IMAGE = False

# ============================================================
# 第二部分：区域旋转函数
# ============================================================

def rotate_region(image, bbox, angle):
    """
    提取并旋转指定区域，使倾斜文本变为水平
    
    功能说明
    --------
    这是本脚本的核心函数，实现倾斜文本的矫正。
    与简单旋转不同，这个函数会：
    1. 扩展区域边界（避免旋转后裁剪）
    2. 以区域中心为轴旋转
    3. 裁剪出有效区域
    
    算法步骤
    --------
    1. 计算padding：max(w, h)
       - 确保旋转后文本不被裁剪
    
    2. 扩展区域边界
       x_start = x - padding
       x_end = x + w + padding
       同样处理y坐标
    
    3. 提取扩展后的区域
    
    4. 计算新的中心点
       center_x = x - x_start + w // 2
       center_y = y - y_start + h // 2
    
    5. 以该中心点旋转（角度取负）
       - 负角度将倾斜文本旋转到水平
    
    6. 裁剪中心区域
       - 移除多余的padding
    
    参数
    ----
    image : numpy.ndarray
        原始图像
    bbox : tuple
        边界框 (x, y, width, height)
    angle : float
        文本倾斜角度（度）
    
    返回
    ----
    numpy.ndarray
        旋转后的水平文本区域图像
    
    示例
    ----
    >>> # 45度倾斜的文本区域
    >>> rotated = rotate_region(img, (100, 200, 50, 20), 45)
    >>> cv2.imwrite('horizontal_text.png', rotated)
    
    注意事项
    --------
    - padding越大，旋转后裁剪越安全，但占用内存更多
    - 如果区域接近图像边界，paddingmax()可能会被限制
    - 旋转使用白色填充，适合白背景图纸
    """
    x, y, w, h = bbox
    
    # ====================
    # 1. 计算padding
    # ====================
    # 使用区域最大边长作为padding，确保旋转后不裁剪
    padding = max(w, h)
    
    # ====================
    # 2. 扩展区域边界
    # ====================
    x_start = max(0, x - padding)                 # 左边界（不超出图像）
    y_start = max(0, y - padding)                 # 上边界
    x_end = min(image.shape[1], x + w + padding)  # 右边界
    y_end = min(image.shape[0], y + h + padding)  # 下边界
    
    # ====================
    # 3. 提取扩展区域
    # ====================
    region = image[y_start:y_end, x_start:x_end].copy()
    
    # ====================
    # 4. 计算新的中心点
    # ====================
    # 原始区域中心在扩展区域中的相对坐标
    center_x = x - x_start + w // 2
    center_y = y - y_start + h // 2
    
    # ====================
    # 5. 旋转区域
    # ====================
    h_r, w_r = region.shape[:2]
    # 生成旋转矩阵（负角度将倾斜文本旋转到水平）
    M = cv2.getRotationMatrix2D((center_x, center_y), -angle, 1.0)
    # 执行旋转
    rotated = cv2.warpAffine(
        region, M, (w_r, h_r),
        flags=cv2.INTER_LINEAR,               # 双线性插值
        borderMode=cv2.BORDER_CONSTANT,       # 常数填充
        borderValue=(255, 255, 255)           # 白色背景
    )
    
    # ====================
    # 6. 裁剪中心区域
    # ====================
    # 移除多余的padding，保留有效文本区域
    margin = padding // 2
    final = rotated[margin:margin+h+w, margin:margin+w+h]
    
    return final

# ============================================================
# 第三部分：倾斜文本OCR识别主函数
# ============================================================

def recognize_rotated_text(input_file=None, 
                          csv_file='output_multiangle/detected_regions.csv',
                          output_folder='output_rotated_ocr'):
    """
    对检测到的倾斜文本进行OCR识别
    
    功能说明
    --------
    这是本脚本的主要功能函数，实现以下流程：
    1. 读取图纸文件
    2. 加载OCR识别模型（keras-ocr尺寸模型）
    3. 读取检测区域CSV文件（来自recognize_multiangle.py）
    4. 对每个倾斜区域进行旋转矫正和OCR识别
    5. 保存识别结果和调试图像
    
    算法流程
    --------
    Step 1: 读取图纸
      - PDF → 转换为图像
      - 图像 → 直接读取
      - 如果pdf2image未安装，尝试使用已转换的PNG
    
    Step 2: 加载OCR模型
      - 使用edocr2/models/recognizer_dimensions_2.keras
      - 这个模型专门训练用于识别尺寸标注
      - 也能较好识别角度标注（如"45°"）
    
    Step 3: 读取检测区域
      - 从CSV文件读取多角度检测的结果
      - 按角度分组存储
    
    Step 4: 识别倾斜文本
      For each angle in [45, 40, 50, 35, 55]:
        For each region at that angle:
          ├─ 过滤太小的区域
          ├─ 提取并旋转区域（rotate_region）
          ├─ 保存旋转后的图像（调试用）
          ├─ 灰度化 + Otsu二值化
          ├─ 转换为RGB（模型要求）
          ├─ OCR识别
          └─ 保存非空结果
    
    Step 5: 保存结果
      - 保存识别结果到CSV
      - 打印统计信息
      - 标注可能的角度数值
    
    参数
    ----
    input_file : str, optional
        输入PDF或图像文件路径
        如果为None，从config.py读取INPUT_PDF
    csv_file : str, optional
        检测区域CSV文件路径
        默认：'output_multiangle/detected_regions.csv'
    output_folder : str, optional
        输出目录
        默认：'output_rotated_ocr'
    
    输出文件
    --------
    output_rotated_ocr/
      ├── ocr_results.csv           # OCR识别结果
      └── region_*deg_*.png         # 旋转后的区域图像（调试）
    
    OCR结果CSV格式
    -------------
    角度,X坐标,Y坐标,宽度,高度,识别文本,调试图像
    45,1070,1582,44,12,"30°",region_45deg_5.png
    
    重点处理角度
    ----------
    [45, 40, 50, 35, 55] - 这些角度最常出现角度标注
    
    过滤条件
    --------
    - width >= 15像素
    - height >= 8像素
    - area >= 200像素
    
    返回
    ----
    list of dict
        识别结果列表，每个元素包含：
        - angle: 倾斜角度
        - bbox: 边界框(x,y,w,h)
        - text: 识别的文本
        - debug_img: 调试图像路径
    
    异常处理
    --------
    - PDF转换失败：尝试使用output/input_mask.png
    - OCR识别失败：跳过该区域，继续处理
    - 空文本结果：不保存到结果中
    
    注意事项
    --------
    1. 必须先运行recognize_multiangle.py生成检测区域CSV
    2. 需要keras-ocr尺寸识别模型文件
    3. 识别准确度取决于图像质量和模型训练数据
    """
    # 如果未指定输入文件，从配置文件读取
    if input_file is None:
        from config import INPUT_PDF
        input_file = INPUT_PDF
    
    print("="*60)
    print("[OK] 倾斜文本OCR识别系统")
    print("="*60)
    
    # 创建输出目录
    os.makedirs(output_folder, exist_ok=True)
    
    # ============================================================
    # 步骤1：读取图纸文件
    # ============================================================
    print("\n步骤1: 读取图纸...")
    
    # 处理PDF文件
    if input_file.lower().endswith('.pdf'):
        if not HAS_PDF2IMAGE:
            # pdf2image未安装，尝试使用已转换的PNG
            if os.path.exists('output_keras_ocr/input_mask.png'):
                input_file = 'output_keras_ocr/input_mask.png'
                print("[警告] pdf2image未安装，使用已转换的PNG")
            else:
                print("[错误] 需要 pdf2image 模块")
                print("   安装命令: pip install pdf2image")
                return
        else:
            # 将PDF转换为图像
            images = convert_from_path(input_file)
            img = np.array(images[0])
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    # 处理图像文件或PDF转换失败的情况
    if not input_file.endswith('.pdf') or not HAS_PDF2IMAGE:
        img = cv2.imread(input_file if not input_file.endswith('.pdf') else 'output_keras_ocr/input_mask.png')
    
    print(f"[OK] 图像尺寸: {img.shape[1]}x{img.shape[0]}")
    
    # ============================================================
    # 步骤2：加载OCR识别模型
    # ============================================================
    print("\n步骤2: 加载OCR模型...")
    
    # 导入edocr2库
    from edocr2 import tools
    from edocr2.keras_ocr.recognition import Recognizer
    
    # 加载尺寸识别模型
    # 这个模型专门训练用于识别工程尺寸标注，也能识别角度标注
    dim_model = 'edocr2/models/recognizer_dimensions_2.keras'
    
    # 读取模型的字符表（支持的字符集）
    alphabet_dim = tools.ocr_pipelines.read_alphabet(dim_model)
    
    # 创建识别器对象
    recognizer_dim = Recognizer(alphabet=alphabet_dim)
    
    # 加载模型权重
    recognizer_dim.model.load_weights(dim_model)
    
    print("[OK] 模型已加载")
    
    # ============================================================
    # 步骤3：读取检测区域
    # ============================================================
    print("\n步骤3: 读取检测区域...")
    
    # 按角度分组存储检测区域
    regions_by_angle = {}  # {angle: [(x, y, w, h), ...]}
    
    # 读取CSV文件（来自recognize_multiangle.py的输出）
    with open(csv_file, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 解析CSV行数据
            angle = int(row['角度'])      # 倾斜角度
            x = int(row['X坐标'])      # X坐标
            y = int(row['Y坐标'])      # Y坐标
            w = int(row['宽度'])        # 宽度
            h = int(row['高度'])        # 高度
            
            # 按角度分组
            if angle not in regions_by_angle:
                regions_by_angle[angle] = []
            
            regions_by_angle[angle].append((x, y, w, h))
    
    total_regions = sum(len(v) for v in regions_by_angle.values())
    print(f"[OK] 共有 {total_regions} 个区域")
    
    # ============================================================
    # 步骤4：识别倾斜文本（核心处理逻辑）
    # ============================================================
    print("\n步骤4: 识别倾斜文本（重点：45°角度标注）...")
    
    # 定义重点处理的角度范围
    # 这些角度最常出现在工程图纸的角度标注中
    target_angles = [45, 40, 50, 35, 55]
    
    results = []  # 存储识别结果
    
    # 遍历每个目标角度
    for angle in target_angles:
        # 跳过未检测到的角度
        if angle not in regions_by_angle:
            continue
        
        regions = regions_by_angle[angle]
        print(f"\n   处理 {angle}° 方向的 {len(regions)} 个区域:")
        
        # 遍历该角度下的每个区域
        for idx, (x, y, w, h) in enumerate(regions):
            # ====================
            # 4.1 过滤过小的区域
            # ====================
            # 跳过太小的区域（可能是噪声或无法识别）
            if w < 15 or h < 8 or w * h < 200:
                continue
            
            try:
                # ====================
                # 4.2 提取并旋转区域
                # ====================
                # 使用rotate_region函数将倾斜文本旋转到水平
                rotated_region = rotate_region(img, (x, y, w, h), angle)
                
                # 保存旋转后的区域图像（用于调试和验证）
                debug_path = os.path.join(output_folder, f'region_{angle}deg_{idx}.png')
                cv2.imwrite(debug_path, rotated_region)
                
                # ====================
                # 4.3 图像预处理
                # ====================
                # 转换为灰度图
                if len(rotated_region.shape) == 3:
                    gray = cv2.cvtColor(rotated_region, cv2.COLOR_BGR2GRAY)
                else:
                    gray = rotated_region
                
                # Otsu自适应二值化（分离文本和背景）
                _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                
                # ====================
                # 4.4 OCR识别
                # ====================
                # 检查图像尺寸有效性
                h_img, w_img = binary.shape
                if h_img > 0 and w_img > 0:
                    # 转换为RGB格式（keras-ocr模型要求）
                    rgb_region = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
                    
                    # 使用识别器进行OCR
                    text = recognizer_dim.recognize(image=rgb_region)
                    
                    # ====================
                    # 4.5 保存有效结果
                    # ====================
                    # 只保存非空文本结果
                    if text and len(text.strip()) > 0:
                        print(f"      区域 {idx}: [{x}, {y}, {w}x{h}] -> '{text}'")
                        results.append({
                            'angle': angle,                  # 倾斜角度
                            'bbox': (x, y, w, h),            # 边界框
                            'text': text,                    # 识别文本
                            'debug_img': debug_path          # 调试图像路径
                        })
                
            except Exception as e:
                # 捕获识别过程中的异常，继续处理其他区域
                print(f"      区域 {idx} 识别失败: {e}")
                continue
    
    # ============================================================
    # 步骤5：保存识别结果
    # ============================================================
    print(f"\n步骤5: 保存识别结果...")
    
    # 保存结果到CSV文件
    result_csv = os.path.join(output_folder, 'ocr_results.csv')
    with open(result_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        
        # 写入表头
        writer.writerow(['角度', 'X坐标', 'Y坐标', '宽度', '高度', '识别文本', '调试图像'])
        
        # 写入每个识别结果
        for r in results:
            angle = r['angle']
            x, y, w, h = r['bbox']
            text = r['text']
            debug_img = r['debug_img']
            writer.writerow([angle, x, y, w, h, text, debug_img])
    
    print(f"[OK] 结果已保存: {result_csv}")
    
    # ============================================================
    # 打印统计信息
    # ============================================================
    print("\n" + "="*60)
    print(f"[OK] 识别结果总结:")
    print("-" * 60)
    print(f"   总共识别出: {len(results)} 个文本")
    
    # ============================================================
    # 标注可能的角度数值
    # ============================================================
    # 查找包含度数符号°或数字的文本（可能是角度标注）
    angle_texts = [r for r in results if '°' in r['text'] or any(c.isdigit() for c in r['text'])]
    
    if angle_texts:
        print(f"\n   [提示] 可能的角度标注:")
        for r in angle_texts:
            text = r['text']
            angle = r['angle']
            x, y = r['bbox'][0], r['bbox'][1]
            print(f"      - '{text}' (倾斜{angle}°) 位置:[{x}, {y}]")
    
    print("="*60)
    
    # 返回识别结果列表
    return results

# ============================================================
# 第四部分：主程序入口
# ============================================================

if __name__ == '__main__':
    # 运行倾斜文本OCR识别
    recognize_rotated_text()