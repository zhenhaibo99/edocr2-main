# ============================================================
# 工程图纸OCR识别完整测试脚本
# ============================================================
"""
文件名：test_drawing.py
功能：单张工程图纸的完整OCR识别流程测试

主要功能
--------
1. 图层分割：自动分离图框、标题栏、尺寸标注、文字等
2. 表格识别：使用Tesseract识别标题栏中的表格信息
3. GD&T识别：使用keras-ocr识别几何公差符号
4. 尺寸标注识别：使用keras-ocr识别数字、公差等
5. LLM辅助（可选）：使用Qwen或GPT进行高级信息提取

技术栈
------
- OpenCV：图像处理和图层分割
- pdf2image：PDF转图像
- keras-ocr：文本检测和识别
- Tesseract：表格文字识别
- Qwen2-VL-7B / GPT-4o（可选）：LLM辅助识别

输入
----
- 工程图纸（JPG/PNG/PDF格式）
- 支持单页PDF或图像文件

输出
----
- 可视化图像：标注识别结果的彩色图像
- 处理后的数据：表格信息、GD&T符号、尺寸标注
- LLM分析结果（可选）：制造工艺建议、质量检测要点

使用场景
--------
- 测试单张图纸的识别效果
- 调试OCR管道的各个步骤
- 验证LLM辅助功能
- 演示完整识别流程

注意事项
--------
- 需要TensorFlow GPU支持（可选，但推荐）
- LLM功能默认关闭（需要大显存和API密钥）
- 处理时间取决于图像大小和GPU性能

作者：edocr2项目组
日期：2024
"""

# ============================================================
# 导入依赖库
# ============================================================
import cv2, time, os
import numpy as np
from edocr2 import tools
from pdf2image import convert_from_path

# ============================================================
# 配置参数
# ============================================================
# 测试图纸路径（支持JPG/PNG/PDF）
file_path = 'tests/test_samples/Candle_holder.jpg'
# Tesseract识别语言
language = 'eng'

# ============================================================
# 步骤1: 加载图像文件
# ============================================================
# 支持PDF和图像格式
if file_path.endswith('.pdf') or file_path.endswith(".PDF"):
    # ------------------------------------------------------------
    # PDF处理流程
    # ------------------------------------------------------------
    # 1. 使用pdf2image转换PDF为图像（取第一页）
    img = convert_from_path(file_path)
    img = np.array(img[0])
    
    # 2. 二值化处理：提高对比度
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, img = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    img = cv2.merge([img, img, img])  # 转回3通道
else:
    # ------------------------------------------------------------
    # 图像文件直接加载
    # ------------------------------------------------------------
    img = cv2.imread(file_path)

# 提取文件名（用于保存结果）
filename = os.path.splitext(os.path.basename(file_path))[0]
output_path = os.path.join('.', filename)


# ============================================================
# 步骤2: 图层分割
# ============================================================
# 功能：将工程图纸分离为不同的图层
# - img_boxes: 文本框列表
# - frame: 图框位置
# - gdt_boxes: GD&T符号位置
# - tables: 标题栏表格位置
# - dim_boxes: 尺寸标注候选区域
#
# 参数说明：
# - autoframe=True: 自动检测图框
# - frame_thres=0.7: 图框检测阈值
# - GDT_thres=0.02: GD&T符号检测阈值
# - binary_thres=127: 二值化阈值
#region ############ Segmentation Task ####################

img_boxes, frame, gdt_boxes, tables, dim_boxes  = tools.layer_segm.segment_img(img, autoframe = True, frame_thres=0.7, GDT_thres = 0.02, binary_thres=127)

#endregion

# ============================================================
# 步骤3: 加载OCR识别模型
# ============================================================
#region ######## Set Session ##############################
start_time = time.time()

# 导入TensorFlow和keras-ocr模块
import tensorflow as tf
from edocr2.keras_ocr.recognition import Recognizer
from edocr2.keras_ocr.detection import Detector

# ------------------------------------------------------------
# GPU配置：启用显存动态增长
# ------------------------------------------------------------
# 避免TensorFlow一次性占用所有显存
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# ------------------------------------------------------------
# 指定模型路径
# ------------------------------------------------------------
# GD&T几何公差符号识别模型
gdt_model = 'edocr2/models/recognizer_gdts.keras'
# 尺寸标注识别模型
dim_model = 'edocr2/models/recognizer_dimensions_2.keras'
# 文字检测器模型（可选自定义，None表示使用默认模型）
detector_model = None #'edocr2/models/detector_12_46.keras'

# ------------------------------------------------------------
# 加载GD&T识别器（仅在检测到GD&T符号时加载）
# ------------------------------------------------------------
recognizer_gdt = None
if gdt_boxes:
    recognizer_gdt = Recognizer(alphabet=tools.ocr_pipelines.read_alphabet(gdt_model))
    recognizer_gdt.model.load_weights(gdt_model)

# ------------------------------------------------------------
# 加载尺寸识别器（必须加载）
# ------------------------------------------------------------
alphabet_dim = tools.ocr_pipelines.read_alphabet(dim_model)
recognizer_dim = Recognizer(alphabet=alphabet_dim)
recognizer_dim.model.load_weights(dim_model)

# ------------------------------------------------------------
# 加载文字检测器
# ------------------------------------------------------------
detector = Detector()
if detector_model:
    detector.model.load_weights(detector_model)

end_time = time.time()   
print(f"\033[1;33m模型加载耗时: {end_time - start_time:.6f} 秒\033[0m")
#endregion

# ============================================================
# 步骤4: OCR识别 - 表格信息
# ============================================================
# 功能：识别标题栏中的表格文字（如零件名称、材料、比例等）
# 技术：使用Tesseract OCR引擎
#region ############ OCR Tables ###########################
process_img = img.copy()
table_results, updated_tables, process_img= tools.ocr_pipelines.ocr_tables(tables, process_img, language)

#endregion

# ============================================================
# 步骤5: OCR识别 - GD&T几何公差符号
# ============================================================
# 功能：识别形位公差符号（如平行度、垂直度、位置度等）
# 技术：使用keras-ocr专用模型
#region ############ OCR GD&T #############################

gdt_results, updated_gdt_boxes, process_img = tools.ocr_pipelines.ocr_gdt(process_img, gdt_boxes, recognizer_gdt)

#endregion

# ============================================================
# 步骤6: OCR识别 - 尺寸标注
# ============================================================
# 功能：识别图纸中的尺寸标注（数字、公差等）
# 技术：keras-ocr（检测+识别）+ Tesseract（补充识别）
# 参数说明：
# - cluster_thres=20: 文本框聚类阈值
# - max_img_size=1048: 最大处理图像尺寸
# - backg_save=False: 不保存背景图像
#region ############ OCR Dimensions #######################
# 裁剪图框内区域（只识别图纸主体部分）
if frame:
    process_img = process_img[frame.y : frame.y + frame.h, frame.x : frame.x + frame.w]
process_img_ = process_img.copy()  # 保存副本（用于后续LLM处理）

# 执行尺寸标注识别
dimensions, other_info, process_img, dim_tess = tools.ocr_pipelines.ocr_dimensions(process_img, detector, recognizer_dim, alphabet_dim, frame, dim_boxes, cluster_thres=20, max_img_size=1048, language=language, backg_save=False)

#endregion

# ============================================================
# 步骤7: LLM辅助识别 - 表格信息提取（可选）
# ============================================================
# 功能：使用Qwen2-VL大模型提取表格中的特定信息
# 优势：比传统OCR更智能，可以理解语义和上下文
# 注意：需要约12GB显存，默认关闭
#region ############# Qwen for tables #####################

qwen = False  # 是否启用Qwen（需要大显存）
if qwen:
    # 加载Qwen2-VL-7B视觉语言模型
    model, processor = tools.llm_tools.load_VL(model_name = "Qwen/Qwen2-VL-7B-Instruct")
    device = "cuda:1"  # 指定GPU设备
    
    # 定义要提取的信息类型
    query = ['Tolerance', 'material', 'Surface finish', 'weight']
    
    # 使用LLM提取表格信息
    llm_tab_qwen = tools.llm_tools.llm_table(tables, llm = (model, processor), img = img, device = device, query=query)
    print(llm_tab_qwen)
#endregion

# ============================================================
# 步骤8: 结果输出和可视化
# ============================================================
#region ########### Output ################################

# 生成可视化图像（在原图上绘制识别结果）
mask_img = tools.output_tools.mask_img(img, updated_gdt_boxes, updated_tables, dimensions, frame, other_info)

# 处理原始输出（格式化、保存）
table_results, gdt_results, dimensions, other_info = tools.output_tools.process_raw_output(output_path, table_results, gdt_results, dimensions, other_info, save=False)

#endregion

# ============================================================
# 步骤9: 准备LLM高级分析所需的图像
# ============================================================
# 提取标题栏图像（包含零件信息）
for b in tables[0]:
    infoblock_img = img[b.y : b.y + b.h, b.x : b.x + b.w][:]

# 将图像转换为base64编码（用于GPT API）
infoblock_img = tools.llm_tools.convert_img(infoblock_img)  # 标题栏
drw_img = tools.llm_tools.convert_img(process_img_)         # 图纸主体

# 功能开关（默认关闭，需要OpenAI API密钥）
manuf = False    # 制造工艺分析
quality = False  # 质量控制分析

# ============================================================
# 步骤10: LLM高级分析 - 制造工艺建议（可选）
# ============================================================
# 功能：使用GPT-4o分析零件的制造工艺
# 输入：标题栏图像 + 图纸主体
# 输出：Python字典 {工艺名称: 简短描述}
# 注意：需要OpenAI API密钥和网络连接
#region ########## Manufacturability ################
if manuf:
    messages = [
            {"role": "system",
                "content": [{"type": "text", "text": '''You are a specialized OCR system capable of reading mechanical drawings.'''},],
            },
            {"role": "user",
                "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{infoblock_img}", "detail": "high"}},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{drw_img}", "detail": "high"}},
                            {"type": "text", "text": '''You are getting the inforamtion block of the drawing in the first image, and the views of the part in the second. 
                            I need you to tell me a PYTHON DICTIONARY with the manufacturing processes (keys) and short description (values)  that are best for this part.'''},],
            }]

    answer = tools.llm_tools.ask_gpt(messages)
    print('制造工艺分析结果: \n', answer)
#endregion

# ============================================================
# 步骤11: LLM高级分析 - 质量控制要点（可选）
# ============================================================
# 功能：使用GPT-4o分析零件的质量检测要点
# 输入：标题栏图像 + 图纸主体
# 输出：Python列表 [需要检测的尺寸和公差]
# 注意：需要OpenAI API密钥和网络连接
#region ######### Quality Control Check ##############
if quality:
    messages = [
            {"role": "system",
                "content": [{"type": "text", "text": '''You are a specialized OCR system capable of reading mechanical drawings.'''},],
            },
            {"role": "user",
                "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{infoblock_img}", "detail": "high"}},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{drw_img}", "detail": "high"}},
                            {"type": "text", "text": '''You are getting the inforamtion block of the drawing in the first image, and the views of the part in the second. 
                            I need you to tell me IN A PYTHON LIST ONLY WHICH MEASUREMENTS -NUMERICAL VALUE AND TOLERANCE-  needs to be checked in the quality control process'''},],
            }]

    answer = tools.llm_tools.ask_gpt(messages)
    print('质量控制分析结果: \n', answer)
#endregion

# ============================================================
# 步骤12: 显示结果（可选）
# ============================================================
# 取消注释以下代码可以保存和显示结果图像
#cv2.imwrite('liu.png', mask_img)
#cv2.imshow('Mask Image', mask_img)
#cv2.waitKey(0)
#cv2.destroyAllWindows()

# ============================================================
# 测试完成
# ============================================================
print('\n图纸OCR识别测试完成！')
print(f'识别到 {len(dimensions)} 个尺寸标注')
print(f'识别到 {len(other_info)} 个其他文字信息')
print(f'识别到 {len(gdt_results)} 个GD&T符号')
print(f'识别到 {len(table_results)} 个表格信息')