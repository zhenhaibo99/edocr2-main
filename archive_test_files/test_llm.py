"""
LLM辅助OCR识别测试脚本
============================

本脚本用于测试大语言模型（LLM）在工程图纸尺寸识别中的辅助效果。

核心思路
--------
传统OCR只能识别文字内容，但无法理解语义。LLM可以：
1. 理解图纸上下文，推断模糊文字的真实含义
2. 自动纠正OCR识别错误（如："8"误识别为"B"）
3. 提取结构化信息（如：将"长度：100mm"解析为{"type": "length", "value": 100, "unit": "mm"}）
4. 补全缺失信息（如：根据图纸比例推算未标注的尺寸）

测试方案
--------
本脚本对比三种识别方法：
1. **edocr2 + Qwen**：使用edocr2预处理 + Qwen2-VL-7B提取尺寸
2. **edocr2 + GPT-4o**：使用edocr2预处理 + GPT-4o提取尺寸
3. **纯GPT-4o**：不做预处理，直接用GPT-4o识别原图

工作流程
--------
步骤1：edocr2预处理（去除无关元素）
  - 图层分割：检测边框、表格、GD&T框
  - 表格识别：识别表格内容
  - GD&T识别：识别几何公差符号
  - 图像裁剪：裁剪到主要内容区域

步骤2：LLM处理（智能提取尺寸）
  - 将预处理后的图像编码为base64
  - 调用LLM API（Qwen或GPT-4o）
  - 提供提示词："请从这张工程图纸中提取所有尺寸标注"
  - 解析LLM返回的结构化结果

步骤3：结果对比
  - 比较三种方法的识别结果
  - 分析准确率、召回率、错误类型
  - 保存对比报告到llm_result.txt

技术依赖
--------
- **Qwen2-VL-7B**：阿里云开源的多模态大模型（需本地部署，GPU加速）
- **GPT-4o**：OpenAI的视觉语言模型（需API密钥）
- **edocr2.tools**：底层OCR工具库

输出格式
--------
llm_result.txt示例：
```
drawing1 Qwen dimensions:
  长度: 100mm  宽度: 50mm  高度: 30mm

drawing1 GPT dimensions:
  100mm; 50mm; 30mm; R5; M6

drawing1 Raw GPT dimensions:
  100; 50; 30; 5; 6
```

使用场景
--------
- 研究LLM辅助OCR的效果
- 对比不同LLM的识别能力
- 评估预处理对LLM识别的影响

注意事项
--------
- Qwen模型需要约14GB显存，建议RTX 3090或更高GPU
- GPT-4o需要配置OpenAI API密钥（可能产生费用）
- 本脚本是实验性功能，不建议用于生产环境

作者：实验性开发
状态：测试归档
日期：2024年前
"""

from edocr2 import tools
import cv2, os

# ============================================================
# 全局配置
# ============================================================
language = 'eng'                          # Tesseract识别语言
folder_path = 'tests/test_samples/'      # 测试图纸文件夹
output_keras_ocr = 'llm_result.txt'      # 输出结果文件
imgs = []                                 # 存储预处理后的图像
llm_dim_gpt, llm_dim_qwen = None, None   # LLM识别结果

# 控制开关：选择要运行的测试
qwen = False        # 是否测试Qwen模型（需要本地部署）
edocr_gpt = True    # 是否测试edocr2+GPT-4o组合
raw_gpt = False     # 是否测试纯GPT-4o（无预处理）

# ============================================================
# 步骤1：edocr2预处理（去除无关元素）
# ============================================================
#region ############ PreVL process ####################
# 遍历文件夹中的所有图纸文件
for file in os.listdir(folder_path):
    if file.endswith(".jpg") or file.endswith(".png"):
        # 读取图像文件
        img = cv2.imread(os.path.join(folder_path, file))
        
        # ------------------------------------------------------------
        # 1.1 图层分割：检测边框、表格、GD&T框、尺寸区域
        # ------------------------------------------------------------
        img_boxes, frame, gdt_boxes, tables, dim_boxes = tools.layer_segm.segment_img(
            img, 
            autoframe=True,       # 自动检测图纸边框
            frame_thres=0.7,      # 边框检测阈值（图像面积的70%）
            GDT_thres=0.02,       # GD&T框面积阈值（图像面积的2%）
            binary_thres=127      # 二值化阈值（0-255）
        )
        process_img = img.copy()

        # ------------------------------------------------------------
        # 1.2 表格识别：识别并去除表格内容
        # ------------------------------------------------------------
        # 使用Tesseract OCR识别表格中的文字
        table_results, updated_tables, process_img = tools.ocr_pipelines.ocr_tables(
            tables,        # 检测到的表格区域列表
            process_img,   # 待处理图像
            language       # 识别语言（英文）
        )
        
        # ------------------------------------------------------------
        # 1.3 GD&T识别：识别并去除GD&T几何公差符号
        # ------------------------------------------------------------
        recognizer_gdt = None
        # 如果检测到GD&T框，加载GD&T识别模型
        if gdt_boxes:
            from edocr2.keras_ocr.recognition import Recognizer
            gdt_model = 'edocr2/models/recognizer_gdts.keras'
            recognizer_gdt = Recognizer(alphabet=tools.ocr_pipelines.read_alphabet(gdt_model))
            recognizer_gdt.model.load_weights(gdt_model)
        
        # 执行GD&T识别
        gdt_results, updated_gdt_boxes, process_img = tools.ocr_pipelines.ocr_gdt(
            process_img,       # 待处理图像
            gdt_boxes,         # 检测到的GD&T框列表
            recognizer_gdt     # GD&T识别模型
        )

        # ------------------------------------------------------------
        # 1.4 图像裁剪：裁剪到主要内容区域（去除边框外的空白）
        # ------------------------------------------------------------
        if frame:
            # 裁剪到边框内部区域
            process_img = process_img[frame.y : frame.y + frame.h, frame.x : frame.x + frame.w]
        
        # 保存预处理后的图像，供后续LLM处理
        imgs.append(process_img)
#endregion

# ============================================================
# 步骤2：LLM处理（智能提取尺寸）
# ============================================================
#region ############ Testing edocr2 (Qwen) and edocr2 (GPT4o)
# 遍历所有预处理后的图像
for i in range(len(imgs)):
    file = os.listdir(folder_path)[i]
    filename = os.path.splitext(os.path.basename(file))[0]
    process_img = imgs[i]
    
    # ============================================================
    # 方法1：edocr2 + Qwen2-VL-7B
    # ============================================================
    # Qwen是阿里云开源的多模态大模型，需要本地部署
    if qwen:
        # 指定GPU设备（cuda:0 或 cuda:1）
        device = "cuda:1"
        
        # 加载Qwen2-VL-7B模型和处理器
        # 首次运行会自动下载模型（约14GB）
        model, processor = tools.llm_tools.load_VL(model_name="Qwen/Qwen2-VL-7B-Instruct")
        
        # 调用LLM提取尺寸标注
        # scale=0.33：将图像缩放到原始大小的33%（节省显存和推理时间）
        llm_dim_qwen = tools.llm_tools.llm_dim(
            (model, processor),  # 模型元组
            process_img,         # 预处理后的图像
            device,              # GPU设备
            scale=0.33           # 图像缩放比例
        )
        
        # 保存Qwen识别结果到文件
        with open(output_keras_ocr, 'a') as file:
            file.write(f'{filename} Qwen dimensions:\n')
            file.write("  ".join(str(item) for item in llm_dim_qwen))
            file.write('\n')

    # ============================================================
    # 方法2：edocr2 + GPT-4o
    # ============================================================
    # GPT-4o是OpenAI的视觉语言模型，通过API调用（需要密钥）
    if edocr_gpt:
        # 调用GPT-4o提取尺寸标注
        # 自动将图像编码为base64并发送到OpenAI API
        llm_dim_gpt = tools.llm_tools.gpt4_dim(process_img)
        
        # 保存GPT-4o识别结果到文件
        with open(output_keras_ocr, 'a') as file:
            file.write(f'{filename} GPT dimensions:\n')
            file.write("; ".join(str(item) for item in llm_dim_gpt))
            file.write('\n')

#endregion

# ============================================================
# 步骤3：纯GPT-4o测试（无预处理对比组）
# ============================================================
#region ###########RawGPT #############################
# 这是对比实验：直接用GPT-4o识别原始图像（不做任何预处理）
# 目的：评估edocr2预处理对LLM识别效果的影响
if raw_gpt:
    # 重新遍历文件夹中的所有图纸
    for file in os.listdir(folder_path):
        if file.endswith(".jpg") or file.endswith(".png"):
            # 读取原始图像（未经预处理）
            img = cv2.imread(os.path.join(folder_path, file))
            filename = os.path.splitext(os.path.basename(file))[0]
            
            # 直接用GPT-4o识别原始图像
            # 没有图层分割、没有去除表格/GD&T、没有裁剪
            llm_dim_gpt = tools.llm_tools.gpt4_dim(img)
            
            # 保存纯GPT-4o识别结果到文件
            with open(output_keras_ocr, 'a') as file:
                file.write(f'{filename} Raw GPT dimensions:\n')
                file.write("; ".join(str(item) for item in llm_dim_gpt))
                file.write('\n')
#endregion

# ============================================================
# 脚本执行完成
# ============================================================
# 结果已保存到 llm_result.txt
# 
# 预期效果对比：
# 1. edocr2 + LLM：识别更准确，因为去除了干扰元素
# 2. 纯LLM：可能识别到表格、标题栏等无关文字
# 
# 模型选择建议：
# - Qwen2-VL-7B：免费，但需要GPU部署，适合批量处理
# - GPT-4o：按次付费，使用方便，适合小批量测试
# 
# 下一步优化方向：
# 1. 添加提示词工程（prompt engineering）提高准确率
# 2. 结合LLM的语义理解能力自动纠正OCR错误
# 3. 让LLM输出结构化JSON格式的尺寸数据
# 4. 使用LLM理解工程图纸的装配关系和公差配合