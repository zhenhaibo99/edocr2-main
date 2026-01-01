"""
多角度文本检测系统
============================

本脚本通过对图像进行多角度旋转，检测各个方向的文本区域。

核心功能
--------
1. 多角度旋转检测
   - 对图像旋转0°、45°、90°、135°、180°、270°
   - 在每个角度下检测文本区域
   - 将检测结果坐标转换回原始图像坐标系

2. 文本区域检测
   - 使用Otsu自适应阈值二值化
   - 形态学膨胀连接文字
   - 轮廓检测定位文本区域
   - 过滤噪声和非文本区域

3. 结果可视化
   - 不同角度用不同颜色标记
   - 在检测框上标注角度信息
   - 生成统计报告

应用场景
--------
- 工程图纸：包含水平、垂直、倾斜的尺寸标注
- 机械图纸：旋转放置的零件视图
- 复杂布局：文本方向不统一的文档

检测角度说明
----------
0°   - 水平文本（正常阅读方向）
45°  - 右上倾斜文本
90°  - 顺时针旋转90°（竖排文本）
135° - 右下倾斜文本
180° - 倒置文本
270° - 逆时针旋转90°（竖排文本）

算法原理
--------
1. 图像旋转
   对原图进行多角度旋转，使倾斜的文本变为水平
   
2. 二值化处理
   使用Otsu算法自动确定阈值，分离文本和背景
   
3. 形态学处理
   水平膨胀连接相邻的字符，形成文本块
   
4. 轮廓检测
   查找连通区域，筛选符合文本特征的区域
   
5. 坐标转换
   将旋转图像中的检测框坐标转换回原图坐标

输入
----
INPUT_PDF: PDF文件路径或图像文件路径（从config.py读取）

输出
----
output_multiangle/
  ├── detection_multiangle.png  # 可视化标注结果
  ├── detected_regions.csv      # 检测区域数据
  └── rotated_*.png             # 各角度旋转图像（调试用）

使用示例
--------
python recognize_multiangle.py

注意事项
--------
1. 本脚本只检测文本位置，不识别文本内容
2. 适合作为OCR的预处理步骤，定位文本位置
3. 需要调整过滤参数以适应不同图纸
4. 多角度检测可能产生重叠区域

技术参数
--------
- 形态学核：15x3像素（适合水平文本）
- 面积范围：100-50000像素
- 宽高比：0.2-20
- 最小尺寸：10x10像素

作者：AI辅助开发
日期：2026-01-01
版本：1.0
"""

# ============================================================
# 第一部分：导入依赖库
# ============================================================
import cv2                       # OpenCV图像处理库
import numpy as np               # 数值计算（矩阵运算、三角函数）
import os                        # 文件和目录操作
import csv                       # CSV文件读写

# 尝试导入PDF处理库（可选依赖）
try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except ImportError:
    HAS_PDF2IMAGE = False        # 如果未安装，将使用图像文件作为替代

# ============================================================
# 第二部分：图像旋转和坐标转换函数
# ============================================================

def rotate_image(image, angle):
    """
    旋转图像指定角度
    
    功能说明
    --------
    以图像中心为旋转中心，顺时针旋转图像。
    旋转后的空白区域填充白色，以适应白色背景的图纸。
    
    参数
    ----
    image : numpy.ndarray
        输入图像（BGR格式）
    angle : float
        旋转角度（度）
        正值：顺时针旋转
        负值：逆时针旋转
    
    返回
    ----
    numpy.ndarray
        旋转后的图像，尺寸与原图相同
    
    实现细节
    --------
    - 使用cv2.getRotationMatrix2D生成旋转矩阵
    - 使用cv2.warpAffine执行仿射变换
    - 插值方法：INTER_LINEAR（双线性插值）
    - 边界处理：BORDER_CONSTANT（常数填充）
    - 填充颜色：(255,255,255)白色
    
    示例
    ----
    >>> img = cv2.imread('drawing.png')
    >>> rotated = rotate_image(img, 45)  # 顺时针旋转45度
    >>> cv2.imwrite('rotated_45.png', rotated)
    """
    h, w = image.shape[:2]                    # 获取图像宽高
    center = (w // 2, h // 2)                 # 计算图像中心点
    
    # 生成旋转矩阵：中心点、角度、缩放比例
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # 执行仿射变换
    rotated = cv2.warpAffine(
        image, M, (w, h),                     # 输入图像、变换矩阵、输出尺寸
        flags=cv2.INTER_LINEAR,               # 双线性插值（平滑结果）
        borderMode=cv2.BORDER_CONSTANT,       # 边界用常数填充
        borderValue=(255, 255, 255)           # 填充白色（适应白背景图纸）
    )
    return rotated

def rotate_point_back(x, y, angle, img_shape):
    """
    将旋转后图像中的坐标转换回原始图像坐标
    
    功能说明
    --------
    当我们在旋转后的图像中检测到文本位置时，
    需要将这个位置转换回原始图像的坐标系。
    使用逆旋转矩阵进行坐标变换。
    
    数学原理
    --------
    1. 将坐标平移到原点（减去图像中心）
    2. 应用逆旋转矩阵（角度取负）
       x' = x*cos(-θ) - y*sin(-θ)
       y' = x*sin(-θ) + y*cos(-θ)
    3. 平移回图像中心（加上图像中心）
    
    参数
    ----
    x, y : int
        旋转后图像中的坐标
    angle : float
        原始旋转角度（度）
    img_shape : tuple
        原始图像的形状 (height, width, channels)
    
    返回
    ----
    tuple of int
        (x_original, y_original) 原始图像中的坐标
    
    示例
    ----
    >>> # 图像被旋转45度后，检测到位置(100, 200)
    >>> x_orig, y_orig = rotate_point_back(100, 200, 45, img.shape)
    >>> print(f"原始位置: ({x_orig}, {y_orig})")
    """
    h, w = img_shape[:2]
    center_x, center_y = w // 2, h // 2
    
    # 转换为弧度（负角度因为要反向旋转）
    angle_rad = np.radians(-angle)
    
    # 步骤1：平移到原点
    x_shifted = x - center_x
    y_shifted = y - center_y
    
    # 步骤2：应用逆旋转矩阵
    x_rotated = x_shifted * np.cos(angle_rad) - y_shifted * np.sin(angle_rad)
    y_rotated = x_shifted * np.sin(angle_rad) + y_shifted * np.cos(angle_rad)
    
    # 步骤3：平移回图像中心
    x_original = x_rotated + center_x
    y_original = y_rotated + center_y
    
    return int(x_original), int(y_original)

# ============================================================
# 第三部分：多角度文本检测主函数
# ============================================================

def recognize_multi_angle(input_file, output_folder='output_multiangle'):
    """
    多角度识别图纸中的文本区域
    
    功能说明
    --------
    这是本脚本的核心函数，实现以下功能：
    1. 读取PDF或图像文件
    2. 对图像进行多角度旋转（0°, 45°, 90°, 135°, 180°, 270°）
    3. 在每个角度下检测文本区域
    4. 将检测结果转换回原图坐标
    5. 生成可视化结果和CSV数据
    
    算法流程
    --------
    Step 1: 读取输入文件
      - PDF → 转换为图像（第一页）
      - 图像 → 直接读取
    
    Step 2: 多角度检测
      For each angle in [0, 45, 90, 135, 180, 270]:
        ├─ 旋转图像
        ├─ 灰度化 + Otsu二值化
        ├─ 形态学膨胀（连接文字）
        ├─ 轮廓检测
        ├─ 过滤噪声（面积、宽高比）
        └─ 坐标转换回原图
    
    Step 3: 可视化和保存
      - 用不同颜色标记不同角度的检测结果
      - 保存可视化图像
      - 保存CSV数据
      - 打印统计信息
    
    参数
    ----
    input_file : str
        输入文件路径（PDF或图像）
    output_folder : str, optional
        输出目录，默认'output_multiangle'
    
    输出文件
    --------
    output_multiangle/
      ├── detection_multiangle.png  # 带标注的可视化结果
      ├── detected_regions.csv      # 检测区域数据
      └── rotated_*.png             # 各角度旋转图像（调试用）
    
    过滤条件
    --------
    面积：100 < area < 50000 像素
    宽高比：0.2 < ratio < 20
    最小尺寸：width > 10 且 height > 10
    
    颜色编码
    --------
    绿色 (0,255,0)   - 0°   水平文本
    蓝色 (255,0,0)   - 45°  右上倾斜
    红色 (0,0,255)   - 90°  垂直文本
    青色 (255,255,0) - 135° 右下倾斜
    品红 (255,0,255) - 180° 倒置文本
    黄色 (0,255,255) - 270° 垂直文本
    
    返回
    ----
    None
    
    注意事项
    --------
    - 本函数只检测位置，不识别内容
    - 可能产生重叠检测（同一文本被多个角度检测到）
    - 需要根据实际图纸调整过滤参数
    """
    print("="*60)
    print("[OK] 多角度机加工图纸识别系统")
    print("="*60)
    print(f"输入文件: {input_file}")
    print(f"输出目录: {output_folder}")
    print("="*60)
    
    # ============================================================
    # 步骤1：读取输入文件
    # ============================================================
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    print("\n步骤1: 读取图纸文件...")
    
    # 处理PDF文件
    if input_file.lower().endswith('.pdf'):
        if not HAS_PDF2IMAGE:
            print("[错误] PDF文件需要 pdf2image 模块")
            print("   请先运行: pip install pdf2image")
            return
        # 将PDF第一页转换为图像
        images = convert_from_path(input_file)
        img = np.array(images[0])
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)  # RGB转BGR（OpenCV格式）
        print(f"[OK] 完成 (PDF) - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
    # 处理图像文件
    else:
        img = cv2.imread(input_file)
        if img is None:
            print(f"[错误] 无法读取图像: {input_file}")
            return
        print(f"[OK] 完成 - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
    
    # ============================================================
    # 步骤2：多角度文本检测
    # ============================================================
    # 定义要测试的旋转角度
    angles_to_test = [0, 45, 90, 135, 180, 270]  # 6个主要方向
    
    print(f"\n步骤2: 多角度检测（测试 {len(angles_to_test)} 个角度）...")
    
    all_results = []  # 存储所有角度的检测结果
    
    # 遍历每个角度
    for angle in angles_to_test:
        print(f"   -> 检测角度 {angle}°...")
        
        # ====================
        # 2.1 旋转图像
        # ====================
        if angle == 0:
            rotated_img = img.copy()  # 0°不需要旋转
        else:
            rotated_img = rotate_image(img, angle)  # 旋转图像
        
        # 保存旋转后的图像（供调试使用）
        debug_path = os.path.join(output_folder, f'rotated_{angle}.png')
        cv2.imwrite(debug_path, rotated_img)
        
        # ====================
        # 2.2 二值化处理
        # ====================
        # 灰度化
        gray = cv2.cvtColor(rotated_img, cv2.COLOR_BGR2GRAY)
        
        # Otsu自适应阈值二倽化（黑底白字）
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # ====================
        # 2.3 形态学处理
        # ====================
        # 创建水平矩形核（15x3像素，适合连接水平文本）
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        
        # 膨胀操作：连接相邻的字符，形成文本块
        dilated = cv2.dilate(binary, kernel, iterations=1)
        
        # ====================
        # 2.4 轮廓检测
        # ====================
        # 查找外部轮廓
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # ====================
        # 2.5 筛选文本区域
        # ====================
        text_regions = []  # 存储当前角度检测到的文本区域
        
        for cnt in contours:
            # 获取轮廓的外接矩形
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h                          # 计算面积
            aspect_ratio = w / h if h > 0 else 0  # 计算宽高比
            
            # 过滤条件：筛选合理的文本区域
            # 1. 面积在100-50000之间（过滤噪点和过大区域）
            # 2. 宽高比在0.2-20之间（过滤过细或过宽的线条）
            # 3. 宽高至少为10像素（过滤小噪点）
            if (100 < area < 50000 and 
                0.2 < aspect_ratio < 20 and 
                w > 10 and h > 10):
                
                # ====================
                # 2.6 坐标转换
                # ====================
                # 将旋转图像中的坐标转换回原始图像坐标
                if angle != 0:
                    # 转换左上角和右下角坐标
                    x_orig, y_orig = rotate_point_back(x, y, angle, img.shape)
                    x_orig2, y_orig2 = rotate_point_back(x+w, y+h, angle, img.shape)
                    # 计算原图中的宽高
                    w_orig = abs(x_orig2 - x_orig)
                    h_orig = abs(y_orig2 - y_orig)
                else:
                    # 0°无需转换
                    x_orig, y_orig, w_orig, h_orig = x, y, w, h
                
                # 保存检测结果
                text_regions.append({
                    'angle': angle,                              # 检测角度
                    'bbox': (x_orig, y_orig, w_orig, h_orig),    # 原图坐标
                    'area': area                                 # 区域面积
                })
        
        print(f"      检测到 {len(text_regions)} 个潜在文本区域")
        all_results.extend(text_regions)  # 添加到总结果
    
    print(f"\n[OK] 总共检测到 {len(all_results)} 个文本区域")
    
    # ============================================================
    # 步骤3：可视化和结果保存
    # ============================================================
    print("\n步骤3: 生成可视化结果...")
    vis_img = img.copy()  # 复制原图用于标注
    
    # 定义不同角度对应的颜色（BGR格式）
    colors = {
        0: (0, 255, 0),      # 绿色 - 水平文本（0度）
        45: (255, 0, 0),     # 蓝色 - 45度倾斜
        90: (0, 0, 255),     # 红色 - 垂直文本（90度）
        135: (255, 255, 0),  # 青色 - 135度倾斜
        180: (255, 0, 255),  # 品红 - 倒置文本（180度）
        270: (0, 255, 255)   # 黄色 - 垂直文本（270度）
    }
    
    # 在图像上绘制所有检测框
    for result in all_results:
        angle = result['angle']
        x, y, w, h = result['bbox']
        color = colors.get(angle, (128, 128, 128))  # 获取对应颜色，默认灰色
        
        # 绘制矩形框
        cv2.rectangle(vis_img, (x, y), (x+w, y+h), color, 2)
        
        # 在框上方标注角度
        cv2.putText(vis_img, f"{angle}°", (x, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # 保存可视化图像
    output_path = os.path.join(output_folder, 'detection_multiangle.png')
    cv2.imwrite(output_path, vis_img)
    print(f"[OK] 可视化已保存: {output_path}")
    
    # ============================================================
    # 保存检测结果到CSV
    # ============================================================
    csv_path = os.path.join(output_folder, 'detected_regions.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        # 写入表头
        writer.writerow(['角度', 'X坐标', 'Y坐标', '宽度', '高度', '面积'])
        # 写入每个检测区域的数据
        for result in all_results:
            angle = result['angle']
            x, y, w, h = result['bbox']
            area = result['area']
            writer.writerow([angle, x, y, w, h, area])
    
    print(f"[OK] 检测区域已保存: {csv_path}")
    
    # ============================================================
    # 打印统计信息
    # ============================================================
    print("\n" + "="*60)
    print("[OK] 检测结果统计:")
    print("-" * 60)
    for angle in angles_to_test:
        count = sum(1 for r in all_results if r['angle'] == angle)
        print(f"   {angle:3d}° 方向: {count:3d} 个区域")
    print("="*60)
    
    # ============================================================
    # 打印使用提示
    # ============================================================
    print("\n[提示]:")
    print("   - 绿色框：水平文本（0°）")
    print("   - 蓝色框：45°倾斜文本")
    print("   - 红色框：垂直文本（90°）")
    print("   - 其他颜色：其他角度的文本")
    print("\n   查看 detection_multiangle.png 了解检测情况")
    print("="*60)

# ============================================================
# 第四部分：主程序入口
# ============================================================

if __name__ == '__main__':
    # 从配置文件导入输入PDF路径
    from config import INPUT_PDF
    
    # 设置输入文件
    input_file = INPUT_PDF
    
    # 处理pdf2image未安装的情况
    if not HAS_PDF2IMAGE and input_file.endswith('.pdf'):
        print("[警告] pdf2image未安装，尝试使用output/input_mask.png...")
        
        # 尝试使用已转换的PNG图像作为替代
        if os.path.exists('output_keras_ocr/input_mask.png'):
            input_file = 'output_keras_ocr/input_mask.png'
            print("[OK] 将使用已转换的PNG图像")
        else:
            print("[错误] 请先安装 pdf2image 或提供图像文件")
            print("   安装命令: pip install pdf2image")
            exit(1)
    
    # 运行多角度识别
    recognize_multi_angle(input_file)
