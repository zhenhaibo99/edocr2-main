"""
识别单个PDF图纸的简单脚本
使用方法: python recognize_input.py
"""
import cv2
import numpy as np
from edocr2 import tools
from pdf2image import convert_from_path
import time
from config import INPUT_PDF, OUTPUT_DIR

# 配置
file_path = INPUT_PDF
output_folder = OUTPUT_DIR
language = 'eng'

print("="*60)
print("📋 机加工图纸识别系统")
print("="*60)
print(f"输入文件: {file_path}")
print(f"输出目录: {output_folder}")
print("="*60 + "\n")

# 1. 读取文件 (支持PDF和图片)
print("步骤1/5: 读取图纸文件...")
start_time = time.time()

try:
    if file_path.lower().endswith('.pdf'):
        # 尝试读取PDF
        try:
            img = convert_from_path(file_path)
            img = np.array(img[0])
            print(f"✅ 完成 (PDF) - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
        except Exception as pdf_err:
            print(f"⚠️  PDF读取失败: {pdf_err}")
            print("提示: 需要安装Poppler工具。请参考以下方案:")
            print("  1. 安装Poppler: 运行 'choco install poppler' (需要Chocolatey)")
            print("  2. 或下载: https://github.com/oschwartz10612/poppler-windows/releases")
            print("  3. 或将PDF转换为JPG/PNG后，修改脚本中的 file_path")
            print("\n尝试查找同名图片文件...")
            
            # 尝试查找同名的图片文件
            import os
            base_name = os.path.splitext(file_path)[0]
            for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.PNG']:
                alt_path = base_name + ext
                if os.path.exists(alt_path):
                    print(f"✅ 找到图片文件: {alt_path}")
                    img = cv2.imread(alt_path)
                    print(f"✅ 完成 (图片) - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
                    break
            else:
                raise Exception("未找到可用的图纸文件，请先转换PDF为图片或安装Poppler")
    else:
        # 直接读取图片
        img = cv2.imread(file_path)
        if img is None:
            raise Exception(f"无法读取图片文件: {file_path}")
        print(f"✅ 完成 (图片) - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
except Exception as e:
    print(f"\n❌ 错误: {e}")
    print("\n请执行以下操作之一:")
    print("  1. 安装Poppler工具（Windows）:")
    print("     下载: https://github.com/oschwartz10612/poppler-windows/releases")
    print("     解压后将 bin 目录添加到系统PATH")
    print("  2. 将PDF转换为JPG格式后再运行")
    print("  3. 修改脚本中的 file_path 指向图片文件")
    exit(1)

# 2. 图层分割
print("\n步骤2/5: 图层分割 (检测边框、表格、GD&T、尺寸区域)...")
segm_start = time.time()
img_boxes, frame, gdt_boxes, tables, dim_boxes = tools.layer_segm.segment_img(
    img, 
    autoframe=True, 
    frame_thres=0.85,
    GDT_thres=0.02, 
    binary_thres=127
)
segm_time = time.time() - segm_start
print(f"✅ 完成 ({segm_time:.2f}秒)")
print(f"   - 检测到边框: {'是' if frame else '否'}")
print(f"   - GD&T框数量: {len(gdt_boxes)}")
print(f"   - 表格数量: {len(tables)}")
print(f"   - 尺寸区域: {len(dim_boxes)}")

# 3. 加载模型
print("\n步骤3/5: 加载识别模型...")
model_start = time.time()

from edocr2.keras_ocr.recognition import Recognizer
from edocr2.keras_ocr.detection import Detector

# GD&T识别模型
recognizer_gdt = None
if gdt_boxes:
    gdt_model = 'edocr2/models/recognizer_gdts.keras'
    recognizer_gdt = Recognizer(alphabet=tools.ocr_pipelines.read_alphabet(gdt_model))
    recognizer_gdt.model.load_weights(gdt_model)
    print("   ✓ GD&T识别模型已加载")

# 尺寸识别模型
dim_model = 'edocr2/models/recognizer_dimensions_2.keras'
alphabet_dim = tools.ocr_pipelines.read_alphabet(dim_model)
recognizer_dim = Recognizer(alphabet=alphabet_dim)
recognizer_dim.model.load_weights(dim_model)
print("   ✓ 尺寸识别模型已加载")

# 文字检测器
detector = Detector()
print("   ✓ 文字检测器已加载")

# 模型预热
dummy_image = np.zeros((1, 1, 3), dtype=np.float32)
if recognizer_gdt:
    _ = recognizer_gdt.recognize(dummy_image)
_ = recognizer_dim.recognize(dummy_image)
dummy_image = np.zeros((32, 32, 3), dtype=np.float32)
_ = detector.detect([dummy_image])

model_time = time.time() - model_start
print(f"✅ 完成 ({model_time:.2f}秒)")

# 4. OCR识别
print("\n步骤4/5: 执行OCR识别...")
process_img = img.copy()

# 4.1 表格OCR
print("   → 识别表格...")
table_start = time.time()
table_results, updated_tables, process_img = tools.ocr_pipelines.ocr_tables(
    tables, process_img, language
)
table_time = time.time() - table_start
print(f"   ✓ 表格识别完成 ({table_time:.2f}秒) - 识别到 {len(table_results)} 个表格")

# 4.2 GD&T OCR
print("   → 识别GD&T特征控制框...")
gdt_start = time.time()
gdt_results, updated_gdt_boxes, process_img = tools.ocr_pipelines.ocr_gdt(
    process_img, gdt_boxes, recognizer_gdt
)
gdt_time = time.time() - gdt_start
print(f"   ✓ GD&T识别完成 ({gdt_time:.2f}秒) - 识别到 {len(gdt_results)} 个GD&T")

# 4.3 尺寸OCR
print("   → 识别尺寸标注...")
if frame:
    process_img = process_img[frame.y : frame.y + frame.h, frame.x : frame.x + frame.w]

dim_start = time.time()
dimensions, other_info, process_img, _ = tools.ocr_pipelines.ocr_dimensions(
    process_img,
    detector,
    recognizer_dim,
    alphabet_dim,
    frame,
    dim_boxes,
    max_img_size=2048,
    cluster_thres=15,
    backg_save=False
)
dim_time = time.time() - dim_start
print(f"   ✓ 尺寸识别完成 ({dim_time:.2f}秒) - 识别到 {len(dimensions)} 个尺寸")
print(f"   ✓ 其他信息 - 识别到 {len(other_info)} 项")

# 5. 保存结果
print("\n步骤5/5: 保存结果...")
import os
os.makedirs(output_folder, exist_ok=True)

# 生成可视化mask
mask_img = tools.output_tools.mask_img(
    img, updated_gdt_boxes, updated_tables, dimensions, frame, other_info
)
mask_path = os.path.join(output_folder, 'input_mask.png')
cv2.imwrite(mask_path, mask_img)
print(f"   ✓ 可视化图像已保存: {mask_path}")

# 处理并保存原始输出
table_results, gdt_results, dimensions, other_info = tools.output_tools.process_raw_output(
    output_folder, table_results, gdt_results, dimensions, other_info, save=True
)
print(f"   ✓ 识别结果已保存到: {output_folder}/")

# 总结
total_time = time.time() - start_time
print("\n" + "="*60)
print("✅ 识别完成！")
print("="*60)
print(f"总耗时: {total_time:.2f}秒")
print(f"  - 图层分割: {segm_time:.2f}秒")
print(f"  - 模型加载: {model_time:.2f}秒")
print(f"  - 表格识别: {table_time:.2f}秒")
print(f"  - GD&T识别: {gdt_time:.2f}秒")
print(f"  - 尺寸识别: {dim_time:.2f}秒")
print("="*60)

# 显示识别摘要
print("\n📊 识别结果摘要:")
print("-" * 60)

if table_results:
    print(f"\n📋 表格信息 ({len(table_results)}个):")
    for i, table in enumerate(table_results[:3], 1):  # 只显示前3个
        # 适应两种格式: 字典格式和列表格式
        if table and isinstance(table[0], dict):
            texts = [item['text'] for item in table]
        elif table and isinstance(table[0], list):
            texts = [item[0] for item in table]  # item[0]是text
        else:
            texts = []
        print(f"   表格{i}: {' | '.join(texts[:5])}{'...' if len(texts) > 5 else ''}")

if gdt_results:
    print(f"\n🎯 GD&T特征 ({len(gdt_results)}个):")
    for i, gdt in enumerate(gdt_results[:5], 1):  # 只显示前5个
        print(f"   {i}. {gdt}")

if dimensions:
    print(f"\n📏 尺寸标注 ({len(dimensions)}个):")
    for i, dim in enumerate(dimensions[:10], 1):  # 只显示前10个
        print(f"   {i}. {dim}")

if other_info:
    print(f"\n📝 其他信息 ({len(other_info)}个):")
    for i, info in enumerate(other_info[:10], 1):
        print(f"   {i}. {info}")

print("\n" + "="*60)
print(f"💾 详细结果文件:")
print(f"   - 可视化: {output_folder}/input_mask.png")
if table_results:
    print(f"   - 表格数据: {output_folder}/table_results.csv")
if gdt_results:
    print(f"   - GD&T数据: {output_folder}/gdt_results.csv")
if dimensions:
    print(f"   - 尺寸数据: {output_folder}/dimension_results.csv")
if other_info:
    print(f"   - 其他信息: {output_folder}/other_info.csv")
if not (table_results or gdt_results or dimensions or other_info):
    print(f"   ⚠️  没有识别到有效内容,仅生成了可视化图像")
print("="*60)
