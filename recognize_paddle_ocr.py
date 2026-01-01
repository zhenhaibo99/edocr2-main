"""
PaddleOCR 工程图纸识别脚本
============================

本脚本使用百度 PaddleOCR 引擎识别工程图纸中的文字信息。
相比 Keras-OCR，PaddleOCR 的优势在于：

技术特点:
- 支持中英文混合识别（全字符集）
- 支持任意角度旋转文本检测（内置角度分类器）
- 自动检测文字方向（0°, 90°, 180°, 270°）
- 高精度文字定位（基于DB++检测算法）
- 识别精度高（基于SVTR识别算法）

适用场景:
- 含有中文标注的工程图纸
- 倾斜或旋转的文字标注
- 竖向排列的文字
- 标题栏、技术要求等中文内容

识别流程:
1. 读取PDF/图片文件并转换为图像
2. 初始化PaddleOCR引擎（启用角度分类）
3. 检测文字区域（边界框定位）
4. 识别文字内容（OCR识别）
5. 计算角度和置信度
6. 保存结果为CSV和可视化图像

使用方法:
    python recognize_paddle_ocr.py

输入配置:
    在 config.py 中设置 INPUT_PDF 变量

输出文件:
    output_paddle_ocr/paddleocr_result.png  - 可视化标注图像
    output_paddle_ocr/paddleocr_result.csv  - 完整识别结果
    output_paddle_ocr/input_image.png       - PDF转换的图像

CSV格式:
    文本, 置信度, X坐标, Y坐标, 角度, 左上X, 左上Y, 右下X, 右下Y

依赖项:
    - PaddleOCR 2.7.3: OCR识别引擎
    - PaddlePaddle 2.6.2: 深度学习框架
    - OpenCV: 图像处理
    - pdf2image: PDF转换（需要Poppler）
    - Pandas: 数据处理

注意事项:
    - 首次运行会自动下载模型文件（约140MB）
    - 设置了环境变量避免protobuf版本冲突
    - 禁用了MKL-DNN优化以提高稳定性
    - CPU模式运行（可修改为GPU加速）
"""

# ============================================================================
# 环境变量设置（必须在导入PaddlePaddle之前设置）
# ============================================================================
import os
# 禁用 MKL-DNN 优化以避免 OneDnn 相关错误
# MKL-DNN是Intel的深度学习加速库，但在某些环境下会导致冲突
os.environ['FLAGS_use_mkldnn'] = '0'

# 解决protobuf版本冲突问题
# TensorFlow 2.20 需要 protobuf >= 5.28
# PaddlePaddle 2.6.2 需要 protobuf <= 3.20.2
# 使用纯Python实现的protobuf解析器（稍慢但兼容所有版本）
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

# ============================================================================
# 导入依赖库
# ============================================================================
import cv2                              # OpenCV: 图像处理和可视化
import numpy as np                      # NumPy: 数组运算
from pdf2image import convert_from_path # PDF转图像（需要Poppler工具）
from paddleocr import PaddleOCR         # PaddleOCR: OCR识别引擎
import pandas as pd                     # Pandas: 数据处理和CSV保存
from pathlib import Path                # 路径处理

# ============================================================================
# 辅助函数
# ============================================================================

def pdf_to_image(pdf_path):
    """
    将PDF文件转换为图像
    
    功能说明:
    - 使用pdf2image库将PDF第一页转换为图像
    - 默认DPI=200，确保足够的识别精度
    - 转换颜色空间从RGB到BGR（OpenCV格式）
    
    参数:
        pdf_path (str): PDF文件路径
    
    返回:
        numpy.ndarray: OpenCV格式的图像数组 (H, W, 3)
    
    注意:
        需要安装Poppler工具才能使用pdf2image
    """
    print(f"正在转换PDF: {pdf_path}")
    # convert_from_path返回PIL图像列表，取第一页
    images = convert_from_path(pdf_path, dpi=200)
    
    # 转换为OpenCV格式
    # PIL使用RGB，OpenCV使用BGR，需要转换颜色空间
    image = np.array(images[0])
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    print(f"图像尺寸: {image.shape}")
    return image

def recognize_with_paddleocr(image_path, output_dir='output_paddle_ocr'):
    """
    使用PaddleOCR识别图像中的文字
    
    功能说明:
    - 支持PDF和图片文件输入
    - 自动检测文字方向（启用角度分类器）
    - 识别中英文混合文本
    - 生成带标注的可视化图像
    - 保存详细的CSV结果文件
    - 统计文字角度、语言分布等信息
    
    参数:
        image_path (str): 输入文件路径（支持PDF、JPG、PNG等）
        output_dir (str): 输出目录路径，默认为'output_paddle_ocr'
    
    返回:
        tuple: (results_data, vis_image)
            - results_data: 识别结果列表，每项包含文本、坐标、角度等信息
            - vis_image: 标注后的可视化图像
    
    输出文件:
        - paddleocr_result.png: 可视化标注图像
        - paddleocr_result.csv: CSV格式的识别结果
        - input_image.png: PDF转换后的图像（仅PDF输入时）
    """
    # 创建输出目录（如不存在）
    os.makedirs(output_dir, exist_ok=True)
    
    # ========================================================================
    # 步骤1: 读取输入图像
    # ========================================================================
    # 判断输入文件类型：PDF需要先转换，图片直接读取
    if image_path.lower().endswith('.pdf'):
        image = pdf_to_image(image_path)
        # 保存转换后的图像供后续查看
        cv2.imwrite(os.path.join(output_dir, 'input_image.png'), image)
    else:
        # 直接读取图片文件
        image = cv2.imread(image_path)
    
    # ========================================================================
    # 步骤2: 初始化PaddleOCR引擎
    # ========================================================================
    print("\n初始化PaddleOCR...")
    print("- 使用中英文混合模型")
    print("- 启用方向分类器（支持旋转文本）")
    print("- 使用GPU加速（如果可用）")
    
    # 初始化PaddleOCR
    # 参数说明:
    # - use_angle_cls=True: 启用方向分类器，可以检测0°/90°/180°/270°方向的文字
    # - lang='ch': 使用中英文混合模型（支持6000+汉字和英文字母数字）
    # - use_gpu=False: 暂时使用CPU（等安装CUDA 11.8后再启用GPU）
    # - show_log=False: 减少终端日志输出，保持界面整洁
    # - enable_mkldnn=False: 禁用MKL-DNN优化，避免兼容性问题
    ocr = PaddleOCR(
        use_angle_cls=True,  # 启用角度分类（重要！用于识别旋转文字）
        lang='ch',           # 中英文混合模型
        use_gpu=False,       # CPU模式（安装CUDA 11.8后改为True）
        show_log=False,      # 减少日志输出
        enable_mkldnn=False  # 禁用MKL-DNN优化
    )
    
    # ========================================================================
    # 步骤3: 执行OCR识别
    # ========================================================================
    print("\n开始识别...")
    # 执行OCR识别
    # result格式: [[[box], (text, confidence)], ...]
    # - box: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] 文字区域的四个角点坐标
    # - text: 识别出的文本内容
    # - confidence: 识别置信度（0-1之间，越接近1越准确）
    # cls=True表示启用角度分类
    result = ocr.ocr(image, cls=True)
    
    # 检查是否有识别结果
    if not result or not result[0]:
        print("未检测到任何文本")
        return
    
    print(f"\n识别完成！共检测到 {len(result[0])} 个文本区域")
    
    # ========================================================================
    # 步骤4: 解析和处理识别结果
    # ========================================================================
    results_data = []      # 存储结构化结果
    vis_image = image.copy()  # 复制图像用于可视化标注
    
    # 遍历每个识别结果
    for idx, line in enumerate(result[0]):
        box = line[0]        # 四个角点坐标
        text_info = line[1]  # (text, confidence) 元组
        text = text_info[0]       # 文本内容
        confidence = text_info[1]  # 置信度
        
        # 计算文字区域的中心点坐标
        box_array = np.array(box)
        center_x = int(np.mean(box_array[:, 0]))  # X坐标平均值
        center_y = int(np.mean(box_array[:, 1]))  # Y坐标平均值
        
        # 计算文字的旋转角度
        # 使用前两个点（左上和右上）计算角度
        dx = box[1][0] - box[0][0]  # X方向距离
        dy = box[1][1] - box[0][1]  # Y方向距离
        angle = np.degrees(np.arctan2(dy, dx))  # 弧度转角度
        
        # 存储结构化数据
        results_data.append({
            '文本': text,
            '置信度': f"{confidence:.3f}",  # 保留3位小数
            'X坐标': center_x,
            'Y坐标': center_y,
            '角度': f"{angle:.1f}°",  # 保留1位小数并添加度符号
            '左上X': int(box[0][0]),
            '左上Y': int(box[0][1]),
            '右下X': int(box[2][0]),
            '右下Y': int(box[2][1])
        })
        
        # ====================================================================
        # 步骤5: 在图像上绘制识别结果（用于可视化）
        # ====================================================================
        # 绘制边界框（绿色多边形）
        pts = np.array(box, np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(vis_image, [pts], True, (0, 255, 0), 2)  # 绿色，线宽2
        
        # 准备文本标签（文本内容+置信度）
        # 如果文本太长，截取前10个字符并添加省略号
        label = f"{text[:10]}...{confidence:.2f}" if len(text) > 10 else f"{text} {confidence:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # 绘制红色背景矩形（让白色文字更清晰）
        cv2.rectangle(vis_image, 
                     (int(box[0][0]), int(box[0][1]) - label_size[1] - 10),
                     (int(box[0][0]) + label_size[0], int(box[0][1])),
                     (0, 0, 255), -1)  # 红色填充
        
        # 在背景上绘制白色文字标签
        cv2.putText(vis_image, label, 
                   (int(box[0][0]), int(box[0][1]) - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # ========================================================================
    # 步骤6: 保存识别结果
    # ========================================================================
    # 保存可视化图像（带标注的图片）
    vis_path = os.path.join(output_dir, 'paddleocr_result.png')
    cv2.imwrite(vis_path, vis_image)
    print(f"\n可视化结果已保存到: {vis_path}")
    
    # 保存CSV结果（结构化数据）
    df = pd.DataFrame(results_data)
    csv_path = os.path.join(output_dir, 'paddleocr_result.csv')
    # encoding='utf-8-sig' 确保Excel能正确显示中文
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"CSV结果已保存到: {csv_path}")
    
    # ========================================================================
    # 步骤7: 统计和分析识别结果
    # ========================================================================
    print("\n=== 识别统计 ===")
    print(f"总文本数: {len(results_data)}")
    
    # 统计不同角度的文本
    # 将所有角度归一化到 -90° 到 90° 范围
    angles = []
    for item in results_data:
        angle_str = item['角度'].replace('°', '')
        angle = float(angle_str)
        # 归一化角度（-90 到 90 度范围）
        while angle > 90:
            angle -= 180
        while angle < -90:
            angle += 180
        angles.append(angle)
    
    # 分类统计：
    # - 水平文本: -10° 到 10° 之间
    # - 垂直文本: 80° 到 90° 或 -80° 到 -90° 之间
    # - 倾斜文本: 其他角度
    horizontal_count = sum(1 for a in angles if -10 <= a <= 10)
    vertical_count = sum(1 for a in angles if 80 <= abs(a) <= 90)
    tilted_count = sum(1 for a in angles if 10 < abs(a) < 80)
    
    print(f"水平文本 (±10°): {horizontal_count}")
    print(f"垂直文本 (80-90°): {vertical_count}")
    print(f"倾斜文本 (10-80°): {tilted_count}")
    
    # 统计语言分布
    # 检测是否包含中文字符（Unicode范围 U+4E00 到 U+9FFF）
    chinese_count = sum(1 for item in results_data 
                       if any('\u4e00' <= c <= '\u9fff' for c in item['文本']))
    english_count = len(results_data) - chinese_count
    
    print(f"\n包含中文: {chinese_count}")
    print(f"纯英文/数字: {english_count}")
    
    # ========================================================================
    # 步骤8: 显示识别结果示例
    # ========================================================================
    print("\n=== 识别结果示例（前10个）===")
    for i, item in enumerate(results_data[:10]):
        # 格式化输出：文本（左对齐30字符）+ 置信度 + 角度 + 位置
        print(f"{i+1}. 文本: {item['文本']:<30} "
              f"置信度: {item['置信度']} "
              f"角度: {item['角度']} "
              f"位置: ({item['X坐标']}, {item['Y坐标']})")
    
    if len(results_data) > 10:
        print(f"... 还有 {len(results_data) - 10} 个结果，详见CSV文件")
    
    return results_data, vis_image

# ============================================================================
# 主程序入口
# ============================================================================

def main():
    """
    主函数：执行PaddleOCR识别流程
    
    功能流程:
    1. 从config.py读取输入文件路径
    2. 检查文件是否存在
    3. 调用recognize_with_paddleocr执行识别
    4. 显示识别结果和文件位置
    5. 提供结果对比建议
    
    异常处理:
    - 文件不存在时提示错误
    - 识别过程异常时打印详细错误堆栈
    """
    from config import INPUT_PDF
    
    # 输入文件路径（从config.py读取）
    input_file = INPUT_PDF
    
    # 检查文件是否存在
    if not os.path.exists(input_file):
        print(f"错误: 找不到输入文件 {input_file}")
        return
    
    # 打印程序信息
    print("=" * 60)
    print("PaddleOCR 工程图纸识别")
    print("=" * 60)
    print(f"输入文件: {input_file}")
    print(f"输出目录: output_paddle_ocr/")
    print()
    
    try:
        # 执行识别
        results, vis_image = recognize_with_paddleocr(input_file)
        
        # 显示完成信息
        print("\n" + "=" * 60)
        print("识别完成！")
        print("=" * 60)
        print("\n查看结果:")
        print("1. 可视化图像: output_paddle_ocr/paddleocr_result.png")
        print("2. CSV数据: output_paddle_ocr/paddleocr_result.csv")
        print("\n对比建议:")
        print("- 与 output_keras_ocr/dimension_results.csv 对比尺寸标注识别")
        print("- 与 output_keras_ocr/table_results.csv 对比表格文本识别")
        print("- 特别关注倾斜角度的文本是否被正确识别")
        
    except Exception as e:
        # 捕获并显示详细错误信息
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

# 脚本直接运行时执行main函数
if __name__ == '__main__':
    main()
