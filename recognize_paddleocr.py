"""
使用PaddleOCR识别工程图纸
支持中英文混合识别和任意角度旋转文本检测
"""
import os
# 禁用 OneDnn 优化以避免错误
os.environ['FLAGS_use_mkldnn'] = '0'
# 解决protobuf版本冲突: TensorFlow 2.20需要>=5.28, PaddlePaddle需要<=3.20.2
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import cv2
import numpy as np
from pdf2image import convert_from_path
from paddleocr import PaddleOCR
import pandas as pd
from pathlib import Path

def pdf_to_image(pdf_path):
    """将PDF转换为图像"""
    print(f"正在转换PDF: {pdf_path}")
    images = convert_from_path(pdf_path, dpi=200)
    # 转换为OpenCV格式
    image = np.array(images[0])
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    print(f"图像尺寸: {image.shape}")
    return image

def recognize_with_paddleocr(image_path, output_dir='output_paddleocr'):
    """
    使用PaddleOCR识别图像
    
    参数:
        image_path: 输入图像路径（支持PDF和图像）
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 判断是PDF还是图像
    if image_path.lower().endswith('.pdf'):
        image = pdf_to_image(image_path)
        # 保存转换后的图像
        cv2.imwrite(os.path.join(output_dir, 'input_image.png'), image)
    else:
        image = cv2.imread(image_path)
    
    print("\n初始化PaddleOCR...")
    print("- 使用中英文混合模型")
    print("- 启用方向分类器（支持旋转文本）")
    print("- 使用GPU加速（如果可用）")
    
    # 初始化PaddleOCR
    # use_angle_cls=True: 启用方向分类器，可以检测和识别旋转的文本
    # lang='ch': 使用中英文混合模型
    # use_gpu=False: 如果没有GPU，使用CPU
    # enable_mkldnn=False: 禁用MKL-DNN优化以避免错误
    ocr = PaddleOCR(
        use_angle_cls=True,  # 启用角度分类
        lang='ch',           # 中英文混合
        use_gpu=False,       # 根据实际情况设置
        show_log=False,      # 减少日志输出
        enable_mkldnn=False  # 禁用MKL-DNN
    )
    
    print("\n开始识别...")
    # 执行OCR识别
    # result格式: [[[box], (text, confidence)], ...]
    # box: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] 四个角点
    # text: 识别的文本
    # confidence: 置信度
    result = ocr.ocr(image, cls=True)
    
    if not result or not result[0]:
        print("未检测到任何文本")
        return
    
    print(f"\n识别完成！共检测到 {len(result[0])} 个文本区域")
    
    # 解析结果
    results_data = []
    vis_image = image.copy()
    
    for idx, line in enumerate(result[0]):
        box = line[0]  # 四个角点
        text_info = line[1]  # (text, confidence)
        text = text_info[0]
        confidence = text_info[1]
        
        # 计算中心点
        box_array = np.array(box)
        center_x = int(np.mean(box_array[:, 0]))
        center_y = int(np.mean(box_array[:, 1]))
        
        # 计算旋转角度（基于前两个点）
        dx = box[1][0] - box[0][0]
        dy = box[1][1] - box[0][1]
        angle = np.degrees(np.arctan2(dy, dx))
        
        results_data.append({
            '文本': text,
            '置信度': f"{confidence:.3f}",
            'X坐标': center_x,
            'Y坐标': center_y,
            '角度': f"{angle:.1f}°",
            '左上X': int(box[0][0]),
            '左上Y': int(box[0][1]),
            '右下X': int(box[2][0]),
            '右下Y': int(box[2][1])
        })
        
        # 在图像上绘制结果
        # 绘制边界框（绿色）
        pts = np.array(box, np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(vis_image, [pts], True, (0, 255, 0), 2)
        
        # 添加文本标签
        # 使用红色背景，白色文字
        label = f"{text[:10]}...{confidence:.2f}" if len(text) > 10 else f"{text} {confidence:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # 绘制背景矩形
        cv2.rectangle(vis_image, 
                     (int(box[0][0]), int(box[0][1]) - label_size[1] - 10),
                     (int(box[0][0]) + label_size[0], int(box[0][1])),
                     (0, 0, 255), -1)
        
        # 绘制文字
        cv2.putText(vis_image, label, 
                   (int(box[0][0]), int(box[0][1]) - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # 保存可视化结果
    vis_path = os.path.join(output_dir, 'paddleocr_result.png')
    cv2.imwrite(vis_path, vis_image)
    print(f"\n可视化结果已保存到: {vis_path}")
    
    # 保存CSV结果
    df = pd.DataFrame(results_data)
    csv_path = os.path.join(output_dir, 'paddleocr_result.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"CSV结果已保存到: {csv_path}")
    
    # 打印统计信息
    print("\n=== 识别统计 ===")
    print(f"总文本数: {len(results_data)}")
    
    # 统计不同角度的文本
    angles = []
    for item in results_data:
        angle_str = item['角度'].replace('°', '')
        angle = float(angle_str)
        # 归一化角度到 -90 到 90 度范围
        while angle > 90:
            angle -= 180
        while angle < -90:
            angle += 180
        angles.append(angle)
    
    horizontal_count = sum(1 for a in angles if -10 <= a <= 10)
    vertical_count = sum(1 for a in angles if 80 <= abs(a) <= 90)
    tilted_count = sum(1 for a in angles if 10 < abs(a) < 80)
    
    print(f"水平文本 (±10°): {horizontal_count}")
    print(f"垂直文本 (80-90°): {vertical_count}")
    print(f"倾斜文本 (10-80°): {tilted_count}")
    
    # 统计中文和英文
    chinese_count = sum(1 for item in results_data if any('\u4e00' <= c <= '\u9fff' for c in item['文本']))
    english_count = len(results_data) - chinese_count
    print(f"\n包含中文: {chinese_count}")
    print(f"纯英文/数字: {english_count}")
    
    # 打印前10个识别结果示例
    print("\n=== 识别结果示例（前10个）===")
    for i, item in enumerate(results_data[:10]):
        print(f"{i+1}. 文本: {item['文本']:<30} 置信度: {item['置信度']} 角度: {item['角度']} 位置: ({item['X坐标']}, {item['Y坐标']})")
    
    if len(results_data) > 10:
        print(f"... 还有 {len(results_data) - 10} 个结果，详见CSV文件")
    
    return results_data, vis_image

def main():
    """主函数"""
    from config import INPUT_PDF
    # 输入文件
    input_file = INPUT_PDF
    
    if not os.path.exists(input_file):
        print(f"错误: 找不到输入文件 {input_file}")
        return
    
    print("=" * 60)
    print("PaddleOCR 工程图纸识别")
    print("=" * 60)
    print(f"输入文件: {input_file}")
    print(f"输出目录: output_paddleocr/")
    print()
    
    try:
        # 执行识别
        results, vis_image = recognize_with_paddleocr(input_file)
        
        print("\n" + "=" * 60)
        print("识别完成！")
        print("=" * 60)
        print("\n查看结果:")
        print("1. 可视化图像: output_paddleocr/paddleocr_result.png")
        print("2. CSV数据: output_paddleocr/paddleocr_result.csv")
        print("\n对比建议:")
        print("- 与 output/dimension_results.csv 对比尺寸标注识别")
        print("- 与 output/table_results.csv 对比表格文本识别")
        print("- 特别关注倾斜角度的文本是否被正确识别")
        
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
