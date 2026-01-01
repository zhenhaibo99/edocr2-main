"""  
Keras-OCR 工程图纸识别脚本
============================

本脚本使用 keras-ocr 模型识别机加工程图纸中的文字信息。
主要功能包括:尺寸标注、GD&T符号、表格文本的识别。

技术特点:
- 使用定制的 keras-ocr 模型，专门针对工程图纸优化
- 支持 38-39 个字符集(数字、字母、工程符号)
- 不支持中文识别(如需中文请使用 recognize_paddle_ocr.py)
- 不支持倾斜文本识别(如需倾斜文本请使用 recognize_combined.py)

识别流程:
1. 读取PDF/图片文件
2. 图层分割(检测边框、表格、GD&T、尺寸区域)
3. 加载专用识别模型(GD&T模型、尺寸模型)
4. 执行OCR识别(表格->GD&T->尺寸)
5. 保存结果为CSV和可视化图像

使用方法:
    python recognize_keras_ocr.py

输入配置:
    在 config.py 中设置 INPUT_PDF 变量

输出文件:
    output_keras_ocr/input_mask.png          - 可视化标注图像
    output_keras_ocr/table_results.csv       - 表格识别结果
    output_keras_ocr/gdt_results.csv         - GD&T符号结果
    output_keras_ocr/dimension_results.csv   - 尺寸标注结果
    output_keras_ocr/other_info.csv          - 其他文本信息

依赖项:
    - OpenCV: 图像处理
    - pdf2image: PDF转换(需要Poppler)
    - keras-ocr: OCR识别引擎
    - edocr2.tools: 自定义工具包

注意事项:
    - 需要安装 Poppler 才能读取PDF文件
    - 首次运行会下载模型文件(约100MB)
    - 建议图像分辨率在 150-300 DPI 之间
"""

# ============================================================================
# 导入依赖库
# ============================================================================
import cv2                              # OpenCV: 图像处理
import numpy as np                      # NumPy: 数组运算
from edocr2 import tools                # 自定义工具: 图层分割、OCR流程、输出处理
from pdf2image import convert_from_path # PDF转图像(需要Poppler工具)
import time                             # 计时
from config import INPUT_PDF, OUTPUT_DIR # 从config.py导入配置

# ============================================================================
# 全局配置
# ============================================================================
file_path = INPUT_PDF          # 输入PDF/图片文件路径(从config.py读取)
output_folder = OUTPUT_DIR     # 输出目录(从config.py读取)
language = 'eng'               # OCR语言设置(keras-ocr仅支持英文)

# ============================================================================
# 主程序开始
# ============================================================================
print("="*60)
print("机加工图纸识别系统 (Keras-OCR)")
print("="*60)
print(f"输入文件: {file_path}")
print(f"输出目录: {output_folder}")
print("="*60 + "\n")

# ============================================================================
# 步骤1: 读取图纸文件
# ============================================================================
# 支持PDF和图片格式(JPG、PNG等)
# PDF需要Poppler工具支持,如果失败会尝试查找同名图片文件
print("步骤1/5: 读取图纸文件...")
start_time = time.time()

try:
    if file_path.lower().endswith('.pdf'):
        # PDF文件处理流程
        try:
            # 使用pdf2image库转换PDF为图像
            # convert_from_path返回PIL图像列表,取第一页
            img = convert_from_path(file_path)
            img = np.array(img[0])  # 转换为NumPy数组
            print(f"[OK] 完成 (PDF) - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
        except Exception as pdf_err:
            # PDF读取失败,提供解决方案
            print(f"[警告] PDF读取失败: {pdf_err}")
            print("提示: 需要安装Poppler工具。请参考以下方案:")
            print("  1. 安装Poppler: 运行 'choco install poppler' (需要Chocolatey)")
            print("  2. 或下载: https://github.com/oschwartz10612/poppler-windows/releases")
            print("  3. 或将PDF转换为JPG/PNG后，修改脚本中的 file_path")
            print("\n尝试查找同名图片文件...")
            
            # 尝试自动查找同名的图片文件
            import os
            base_name = os.path.splitext(file_path)[0]  # 去除扩展名
            for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.PNG']:
                alt_path = base_name + ext
                if os.path.exists(alt_path):
                    print(f"[OK] 找到图片文件: {alt_path}")
                    img = cv2.imread(alt_path)
                    print(f"[OK] 完成 (图片) - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
                    break
            else:
                raise Exception("未找到可用的图纸文件，请先转换PDF为图片或安装Poppler")
    else:
        # 图片文件直接读取
        img = cv2.imread(file_path)
        if img is None:
            raise Exception(f"无法读取图片文件: {file_path}")
        print(f"[OK] 完成 (图片) - 图像尺寸: {img.shape[1]}x{img.shape[0]}")
except Exception as e:
    # 读取失败,显示详细错误信息和解决方案
    print(f"\n[错误] {e}")
    print("\n请执行以下操作之一:")
    print("  1. 安装Poppler工具（Windows）:")
    print("     下载: https://github.com/oschwartz10612/poppler-windows/releases")
    print("     解压后将 bin 目录添加到系统PATH")
    print("  2. 将PDF转换为JPG格式后再运行")
    print("  3. 修改脚本中的 file_path 指向图片文件")
    exit(1)

# ============================================================================
# 步骤2: 图层分割
# ============================================================================
# 使用图像处理算法自动分割图纸的不同层级:
# - 边框检测: 找到图纸的主要内容区域
# - 表格检测: 识别标题栏、参数表等表格区域
# - GD&T检测: 定位几何公差与形位公差符号框
# - 尺寸检测: 找到尺寸标注的候选区域
print("\n步骤2/5: 图层分割 (检测边框、表格、GD&T、尺寸区域)...")
segm_start = time.time()
img_boxes, frame, gdt_boxes, tables, dim_boxes = tools.layer_segm.segment_img(
    img,                  # 输入图像
    autoframe=True,       # 自动检测图纸边框
    frame_thres=0.85,     # 边框检测阈值(面积比)
    GDT_thres=0.02,       # GD&T框检测阈值(面积比)
    binary_thres=127      # 二值化阈值
)
segm_time = time.time() - segm_start
print(f"[OK] 完成 ({segm_time:.2f}秒)")
print(f"   - 检测到边框: {'是' if frame else '否'}")
print(f"   - GD&T框数量: {len(gdt_boxes)}")
print(f"   - 表格数量: {len(tables)}")
print(f"   - 尺寸区域: {len(dim_boxes)}")

# ============================================================================
# 步骤3: 加载识别模型
# ============================================================================
# 加载三个核心组件:
# 1. GD&T识别器: 专门识别几何公差符号(39个字符集)
# 2. 尺寸识别器: 识别数字、单位、公差等(38个字符集)
# 3. 文字检测器: CRAFT检测器,定位图像中的文字区域
print("\n步骤3/5: 加载识别模型...")
model_start = time.time()

from edocr2.keras_ocr.recognition import Recognizer  # 文字识别器
from edocr2.keras_ocr.detection import Detector      # 文字检测器

# 加载GD&T识别模型(仅在检测到GD&T框时加载)
recognizer_gdt = None
if gdt_boxes:
    gdt_model = 'edocr2/models/recognizer_gdts.keras'  # GD&T模型路径
    recognizer_gdt = Recognizer(alphabet=tools.ocr_pipelines.read_alphabet(gdt_model))
    recognizer_gdt.model.load_weights(gdt_model)      # 加载模型权重
    print("   [OK] GD&T识别模型已加载")

# 加载尺寸识别模型(必须加载)
dim_model = 'edocr2/models/recognizer_dimensions_2.keras'  # 尺寸模型路径
alphabet_dim = tools.ocr_pipelines.read_alphabet(dim_model) # 读取字符集
recognizer_dim = Recognizer(alphabet=alphabet_dim)
recognizer_dim.model.load_weights(dim_model)              # 加载模型权重
print("   [OK] 尺寸识别模型已加载")

# 加载文字检测器(CRAFT)
detector = Detector()
print("   [OK] 文字检测器已加载")

# 模型预热(首次推理较慢,预热后可提速)
dummy_image = np.zeros((1, 1, 3), dtype=np.float32)  # 创建虚拟图像
if recognizer_gdt:
    _ = recognizer_gdt.recognize(dummy_image)         # GD&T识别器预热
_ = recognizer_dim.recognize(dummy_image)             # 尺寸识别器预热
dummy_image = np.zeros((32, 32, 3), dtype=np.float32)
_ = detector.detect([dummy_image])                    # 检测器预热

model_time = time.time() - model_start
print(f"[OK] 完成 ({model_time:.2f}秒)")

# ============================================================================
# 步骤4: 执行OCR识别
# ============================================================================
# 按优先级顺序识别三类内容:
# 1. 表格 -> 标题栏、参数表等结构化信息
# 2. GD&T -> 几何公差符号
# 3. 尺寸 -> 长度、角度、孔径等尺寸标注
print("\n步骤4/5: 执行OCR识别...")
process_img = img.copy()  # 复制图像用于处理(保留原图)

# 4.1 表格OCR识别
# 使用Tesseract引擎识别表格中的文字
print("   [进行中] 识别表格...")
table_start = time.time()
table_results, updated_tables, process_img = tools.ocr_pipelines.ocr_tables(
    tables, process_img, language
)
table_time = time.time() - table_start
print(f"   [OK] 表格识别完成 ({table_time:.2f}秒) - 识别到 {len(table_results)} 个表格")

# 4.2 GD&T OCR识别
# 使用GD&T专用模型识别几何公差符号
print("   [进行中] 识别GD&T特征控制框...")
gdt_start = time.time()
gdt_results, updated_gdt_boxes, process_img = tools.ocr_pipelines.ocr_gdt(
    process_img, gdt_boxes, recognizer_gdt
)
gdt_time = time.time() - gdt_start
print(f"   [OK] GD&T识别完成 ({gdt_time:.2f}秒) - 识别到 {len(gdt_results)} 个GD&T")

# 4.3 尺寸OCR识别
# 使用尺寸专用模型识别数字、单位、公差
print("   [进行中] 识别尺寸标注...")
# 如果检测到边框,裁剪到边框内部(去除外围无关内容)
if frame:
    process_img = process_img[frame.y : frame.y + frame.h, frame.x : frame.x + frame.w]

dim_start = time.time()
dimensions, other_info, process_img, _ = tools.ocr_pipelines.ocr_dimensions(
    process_img,           # 输入图像
    detector,              # 文字检测器
    recognizer_dim,        # 尺寸识别器
    alphabet_dim,          # 字符集
    frame,                 # 边框信息
    dim_boxes,             # 预检测的尺寸区域
    max_img_size=2048,     # 最大图像尺寸(超过会缩放)
    cluster_thres=15,      # 聚类阈值(合并相近文字)
    backg_save=False       # 是否保存背景图像
)
dim_time = time.time() - dim_start
print(f"   [OK] 尺寸识别完成 ({dim_time:.2f}秒) - 识别到 {len(dimensions)} 个尺寸")
print(f"   [OK] 其他信息 - 识别到 {len(other_info)} 项")

# ============================================================================
# 步骤5: 保存结果
# ============================================================================
# 生成两类输出:
# 1. 可视化图像: 在原图上标注识别结果
# 2. CSV文件: 结构化存储识别数据
print("\n步骤5/5: 保存结果...")
import os
os.makedirs(output_folder, exist_ok=True)  # 创建输出目录(如不存在)

# 生成可视化标注图像
# 在原图上绘制边框标注所有识别的文字区域
mask_img = tools.output_tools.mask_img(
    img, updated_gdt_boxes, updated_tables, dimensions, frame, other_info
)
mask_path = os.path.join(output_folder, 'input_mask.png')
cv2.imwrite(mask_path, mask_img)
print(f"   [OK] 可视化图像已保存: {mask_path}")

# 处理并保存识别结果为CSV文件
# process_raw_output会清洗数据、格式化并保存为CSV
table_results, gdt_results, dimensions, other_info = tools.output_tools.process_raw_output(
    output_folder, table_results, gdt_results, dimensions, other_info, save=True
)
print(f"   [OK] 识别结果已保存到: {output_folder}/")

# 总结
total_time = time.time() - start_time
print("\n" + "="*60)
print("[完成] 识别完成！")
print("="*60)
print(f"总耗时: {total_time:.2f}秒")
print(f"  - 图层分割: {segm_time:.2f}秒")
print(f"  - 模型加载: {model_time:.2f}秒")
print(f"  - 表格识别: {table_time:.2f}秒")
print(f"  - GD&T识别: {gdt_time:.2f}秒")
print(f"  - 尺寸识别: {dim_time:.2f}秒")
print("="*60)

# 显示识别摘要
print("\n[摘要] 识别结果摘要:")
print("-" * 60)

if table_results:
    print(f"\n[表格] 表格信息 ({len(table_results)}个):")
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
    print(f"\n[GD&T] GD&T特征 ({len(gdt_results)}个):")
    for i, gdt in enumerate(gdt_results[:5], 1):  # 只显示前5个
        print(f"   {i}. {gdt}")

if dimensions:
    print(f"\n[尺寸] 尺寸标注 ({len(dimensions)}个):")
    for i, dim in enumerate(dimensions[:10], 1):  # 只显示前10个
        print(f"   {i}. {dim}")

if other_info:
    print(f"\n[其他] 其他信息 ({len(other_info)}个):")
    for i, info in enumerate(other_info[:10], 1):
        print(f"   {i}. {info}")

print("\n" + "="*60)
print(f"[文件] 详细结果文件:")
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
    print(f"   [警告] 没有识别到有效内容,仅生成了可视化图像")
print("="*60)
