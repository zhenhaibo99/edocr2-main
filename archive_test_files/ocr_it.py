"""
工程图纸OCR识别核心函数库（早期版本）
============================

本文件是项目早期开发的OCR识别函数库，提供了底层的OCR调用接口。

功能说明
--------
- 提供三个主要函数：ocr_drawing（单图识别）、ocr_one_drawing（单图完整流程）、ocr_folder（批量识别）
- 实现了完整的OCR流程：图层分割 → 表格识别 → GD&T识别 → 尺寸识别
- 支持PDF和图像文件输入
- 可配置各种识别参数和输出选项

历史地位
--------
这是项目的第一代OCR接口，后来被以下脚本取代：
- recognize_keras_ocr.py：专注于keras-ocr识别流程
- recognize_paddle_ocr.py：专注于PaddleOCR识别流程
- recognize_combined.py：智能合并两种OCR结果

为什么被替代？
-----------
1. 新脚本结构更清晰，每个脚本职责单一
2. 新脚本添加了缓存机制，避免重复识别
3. 新脚本有详细的中文注释和进度提示
4. recognize_combined.py实现了智能合并策略

保留价值
--------
- 作为参考实现，展示了完整的OCR调用流程
- 包含详细的参数配置示例
- 可用于理解底层OCR工具的使用方法

注意事项
--------
- 此文件仅供参考，不建议直接使用
- 新项目请使用recognize_combined.py
- 如需底层调用，请参考edocr2/tools/ocr_pipelines.py

作者：早期开发版本
状态：已归档
日期：2024年前
"""

import cv2, string, os, time
import numpy as np
from edocr2 import tools
from pdf2image import convert_from_path

def ocr_drawing(file_path, recognizer_gdt, dimension_tuple, #Must have
                autoframe = True, language = 'eng', binary_thres= 127, frame_thres = 0.85, #general
                GDT_thres = 0.02, #GD&Ts
                cluster_thres= 15, max_char = 15, max_img_size=2048, #Dimensions
                output_path='.', save_mask=False, save_raw_output=False, backg_save=False #Output
                ):
    """
    单张工程图纸OCR识别函数
    
    功能描述
    --------
    对单张工程图纸执行完整的OCR识别流程，包括：
    1. 图层分割（检测边框、表格、GD&T框、尺寸区域）
    2. 表格文本识别（使用Tesseract）
    3. GD&T符号识别（使用keras-ocr专用模型）
    4. 尺寸标注识别（使用keras-ocr专用模型）
    5. 结果保存和可视化
    
    参数说明
    --------
    必需参数：
        file_path : str
            输入文件路径（支持PDF或图像文件）
        recognizer_gdt : Recognizer
            GD&T符号识别器（keras-ocr模型）
        dimension_tuple : tuple
            尺寸识别元组 (detector, recognizer, alphabet)
            - detector: 文字检测器
            - recognizer: 尺寸识别器
            - alphabet: 字符集
    
    通用参数：
        autoframe : bool, default=True
            是否自动检测图纸边框
        language : str, default='eng'
            Tesseract识别语言（'eng'=英文, 'chi_sim'=简体中文）
        binary_thres : int, default=127
            二值化阈值（0-255），用于检测矩形轮廓
        frame_thres : float, default=0.85
            边框阈值（图像面积百分比0-1）
    
    GD&T参数：
        GDT_thres : float, default=0.02
            GD&T框面积阈值（图像面积百分比）
            超过此值的矩形簇不被视为GD&T框
    
    尺寸识别参数：
        cluster_thres : int, default=15
            文本聚类距离阈值（像素）
            距离小于此值的文本视为同一文本框
        max_char : int, default=15
            最大字符数限制
            超过此值的文本归类为"其他信息"而非"尺寸"
        max_img_size : int, default=2048
            图像块最大尺寸（像素）
            更大=更准确但更慢
    
    输出参数：
        output_path : str, default='.'
            输出目录路径
        save_mask : bool, default=False
            是否保存可视化标注图像
        save_raw_output : bool, default=False
            是否保存原始OCR结果（CSV格式）
        backg_save : bool, default=False
            是否保存去除文本后的背景图（用于合成训练数据）
    
    返回值
    ------
    results : dict
        识别结果字典
        - 'tab': 表格识别结果列表
        - 'gdts': GD&T识别结果列表
        - 'dim': 尺寸标注结果列表
        - 'other': 其他信息结果列表
    times : list
        各步骤耗时列表 [分割时间, 表格时间, GD&T时间, 尺寸时间, 保存时间]
    updated_tables : list
        更新后的表格位置列表
    img : ndarray
        原始图像
    process_img : ndarray
        处理后的图像
    
    使用示例
    --------
    >>> from edocr2.keras_ocr.recognition import Recognizer
    >>> from edocr2.keras_ocr.detection import Detector
    >>> 
    >>> # 加载模型
    >>> recognizer_gdt = Recognizer(alphabet=...)
    >>> recognizer_gdt.model.load_weights('models/recognizer_gdts.keras')
    >>> recognizer_dim = Recognizer(alphabet=...)
    >>> detector = Detector()
    >>> 
    >>> # 执行识别
    >>> results, times, _, _, _ = ocr_drawing(
    ...     file_path='drawing.pdf',
    ...     recognizer_gdt=recognizer_gdt,
    ...     dimension_tuple=(detector, recognizer_dim, alphabet),
    ...     save_mask=True,
    ...     save_raw_output=True
    ... )
    """
    
    # ============================================================
    # 步骤1: 读取文件
    # ============================================================
    # 支持PDF和图像文件两种输入格式
    if file_path.endswith('.pdf') or file_path.endswith(".PDF"):
        # PDF文件：使用pdf2image转换为图像（取第一页）
        img = convert_from_path(file_path)
        img = np.array(img[0])
    else:
        # 图像文件：直接读取
        img = cv2.imread(file_path)

    # ============================================================
    # 步骤2: 图层分割
    # ============================================================
    # 将图纸分解为不同的元素：边框、GD&T框、表格、尺寸区域
    times = []
    start_time = time.time()
    _, frame, gdt_boxes, tables, dim_boxes = tools.layer_segm.segment_img(
        img, 
        autoframe=autoframe,      # 是否自动检测边框
        frame_thres=frame_thres,  # 边框检测阈值
        GDT_thres=GDT_thres,      # GD&T框面积阈值
        binary_thres=binary_thres # 二值化阈值
    )
    end_time = time.time()
    times.append(end_time-start_time)
    print('Segmentation Done')
    
    # ============================================================
    # 步骤3: 表格文本识别
    # ============================================================
    # 使用Tesseract OCR识别表格中的文本
    process_img = img.copy()
    table_results, updated_tables, process_img = tools.ocr_pipelines.ocr_tables(
        tables, 
        process_img, 
        language=language  # 识别语言（如'eng'或'chi_sim'）
    )
    end_time = time.time()
    times.append(end_time-sum(times)-start_time)
    print('Prediction on Tables Done')
    
    # ============================================================
    # 步骤4: GD&T符号识别
    # ============================================================
    # 使用专用的keras-ocr模型识别几何公差符号
    gdt_results, updated_gdt_boxes, process_img = tools.ocr_pipelines.ocr_gdt(
        process_img, 
        gdt_boxes,
        recognizer=recognizer_gdt  # GD&T识别模型
    )
    end_time = time.time()
    times.append(end_time-sum(times)-start_time)
    print('Prediction on GD&T Done')
    
    # ============================================================
    # 步骤5: 尺寸标注识别
    # ============================================================
    # 如果检测到边框，裁剪到边框内部区域
    if frame:
        process_img = process_img[frame.y : frame.y + frame.h, frame.x : frame.x + frame.w]
    
    # 使用keras-ocr检测和识别尺寸标注
    dimensions, other_info, process_img, _ = tools.ocr_pipelines.ocr_dimensions(
        process_img, 
        dimension_tuple[0],  # detector: 文字检测器
        dimension_tuple[1],  # recognizer: 尺寸识别器
        dimension_tuple[2],  # alphabet: 字符集
        frame,               # 边框信息
        dim_boxes,           # 预检测的尺寸区域
        max_img_size=max_img_size,      # 图像块最大尺寸
        cluster_thres=cluster_thres,    # 文本聚类阈值
        backg_save=backg_save           # 是否保存背景
    )
    end_time = time.time()
    times.append(end_time-sum(times)-start_time)
    print('Prediction on dimensions and extra information Done')
    
    # ============================================================
    # 步骤6: 结果保存
    # ============================================================
    # 创建输出目录
    if save_mask or save_raw_output:
        filename = os.path.splitext(os.path.basename(file_path))[0]
        output_path = os.path.join(output_path, filename)
        os.makedirs(output_path, exist_ok=True)

    # 保存可视化标注图像
    if save_mask:
        mask_img = tools.output_tools.mask_img(
            img, 
            updated_gdt_boxes,  # GD&T框位置
            updated_tables,      # 表格位置
            dimensions,          # 尺寸标注
            frame,               # 边框
            other_info           # 其他信息
        )
        cv2.imwrite(os.path.join(output_path, filename + '_mask.png'), mask_img)
        print('Mask saved')

    # 保存原始OCR结果为CSV
    table_results, gdt_results, dimensions, other_info = tools.output_tools.process_raw_output(
        output_path, 
        table_results, 
        gdt_results, 
        dimensions, 
        other_info, 
        save=save_raw_output
    )
    end_time = time.time()
    times.append(end_time-sum(times)-start_time)
    print('Raw output saved')

    # 返回结果
    return {
        'tab': table_results,      # 表格识别结果
        'gdts': gdt_results,       # GD&T识别结果
        'dim': dimensions,         # 尺寸标注结果
        'other': other_info        # 其他信息结果
    }, times, updated_tables, img, process_img


def ocr_one_drawing(file_path = '/home/javvi51/edocr2/tests/test_samples/4132864.jpg'):
    """
    单张图纸完整识别流程（含模型加载）
    
    功能描述
    --------
    这是一个完整的示例函数，展示了从模型加载到识别完成的全流程：
    1. 加载GD&T识别模型
    2. 加载尺寸识别模型
    3. 加载文字检测器
    4. 模型预热（首次推理较慢）
    5. 执行OCR识别
    6. 打印详细的时间报告
    
    参数
    ----
    file_path : str, default='/home/javvi51/edocr2/tests/test_samples/4132864.jpg'
        输入图纸文件路径
    
    返回值
    ------
    None
        直接打印识别结果和时间统计
    
    使用示例
    --------
    >>> ocr_one_drawing('my_drawing.pdf')
    Session Timing Report:
    Loading session:           2.345 s
    ----------------------
    Drawing segmentation:      0.123 s
    Table prediction:          0.456 s
    GD&T prediction:           0.234 s
    Dimension & other info:    1.234 s
    Saving & processing:       0.089 s
    ----------------------
    OCR in my_drawing.pdf: 2.136 s
    ----------------------
    Total time:                4.481 s
    """

    # ============================================================
    # 步骤1: 加载识别模型
    # ============================================================
    start_time = time.time()
    from edocr2.keras_ocr.recognition import Recognizer
    from edocr2.keras_ocr.detection import Detector

    # 加载GD&T几何公差符号识别模型
    gdt_model = 'edocr2/models/recognizer_gdts.keras'
    recognizer_gdt = Recognizer(alphabet=tools.ocr_pipelines.read_alphabet(gdt_model))
    recognizer_gdt.model.load_weights(gdt_model)

    # 加载尺寸标注识别模型
    dim_model = 'edocr2/models/recognizer_dimensions_2.keras'
    alphabet_dim = tools.ocr_pipelines.read_alphabet(dim_model)
    recognizer_dim = Recognizer(alphabet=alphabet_dim)
    recognizer_dim.model.load_weights(dim_model)

    # 加载文字检测器（CRAFT）
    detector = Detector()
    #detector.model.load_weights('edocr2/models/detector_8_31.keras')  # 可选：自定义检测器

    # ============================================================
    # 步骤2: 模型预热
    # ============================================================
    # 使用虚拟图像进行首次推理，避免实际识别时的冷启动延迟
    dummy_image = np.zeros((1, 1, 3), dtype=np.float32)
    _ = recognizer_gdt.recognize(dummy_image)
    _ = recognizer_dim.recognize(dummy_image)
    dummy_image = np.zeros((32, 32, 3), dtype=np.float32)
    _ = detector.detect([dummy_image])
    end_time = time.time()

    # ============================================================
    # 步骤3: 配置识别参数
    # ============================================================

    kwargs = {
        # ============================================================
        # 通用参数
        # ============================================================
        'file_path': file_path,           # 必需：图像或PDF文件路径
        'binary_thres': 127,              # 二值化阈值（0-255），用于检测轮廓
        'language': 'eng',                # Tesseract识别语言（eng=英文）
        'autoframe': False,               # 是否自动检测边框
        'frame_thres': 0.95,              # 边框阈值（图像面积的百分比）
        
        # ============================================================
        # GD&T几何公差参数
        # ============================================================
        'recognizer_gdt': recognizer_gdt, # 必需：GD&T识别模型
        'GDT_thres': 0.02,                # GD&T框面积阈值（图像面积的百分比）
        
        # ============================================================
        # 尺寸标注参数
        # ============================================================
        'dimension_tuple': (detector, recognizer_dim, alphabet_dim), # 必需：(检测器, 识别器, 字符集)
        'cluster_thres': 20,              # 文本聚类距离阈值（像素）
        'max_char': 15,                   # 最大字符数限制（超过视为其他信息）
        'max_img_size': 2048,             # 图像块最大尺寸（更大=更准确但更慢）
        
        # ============================================================
        # 输出参数
        # ============================================================
        'backg_save': False,              # 是否保存去除文本后的背景图
        'output_path': '.',               # 输出目录
        'save_mask': True,                # 是否保存可视化标注图像
        'save_raw_output': True,          # 是否保存原始OCR结果（CSV）
    }
    
    # ============================================================
    # 步骤4: 执行OCR识别
    # ============================================================
    results, times, _ = ocr_drawing(**kwargs)
    final_time = time.time()
    
    # ============================================================
    # 步骤5: 打印详细时间报告
    # ============================================================
    print(
    "Session Timing Report:\n"
    "Loading session:           {:.3f} s\n"
    "----------------------\n"
    "Drawing segmentation:      {:.3f} s\n"
    "Table prediction:          {:.3f} s\n"
    "GD&T prediction:           {:.3f} s\n"
    "Dimension & other info:    {:.3f} s\n"
    "Saving & processing:       {:.3f} s\n"
    "----------------------\n"
    "OCR in {}: {:.3f} s\n"
    "----------------------\n"
    "Total time:                {:.3f} s\n"
    .format(end_time - start_time, times[0], times[1], times[2], times[3], times[4], os.path.basename(file_path), sum(times), final_time - start_time)
)


def ocr_folder(folder_path = '/home/javvi51/edocr2/tests/test_samples/Washers'):
    """
    批量识别整个文件夹中的工程图纸
    
    功能描述
    --------
    这个函数用于批量处理多个图纸文件：
    1. 一次性加载所有模型（避免重复加载）
    2. 遍历文件夹中的所有图纸文件
    3. 逐个执行OCR识别
    4. 汇总所有识别结果和时间统计
    
    优势
    ----
    - 模型只加载一次，提高批处理效率
    - 自动处理文件夹中的所有文件
    - 提供详细的时间统计和进度报告
    
    参数
    ----
    folder_path : str, default='/home/javvi51/edocr2/tests/test_samples/Washers'
        包含图纸文件的文件夹路径
    
    返回值
    ------
    results : dict
        所有文件的识别结果字典
        格式：{filename: {'tab': [...], 'gdts': [...], 'dim': [...], 'other': [...]}}
    
    使用示例
    --------
    >>> results = ocr_folder('tests/drawings/')
    Session Timing Report:
    Loading session:           2.345 s
    ----------------------
    OCR in drawing1.pdf: 2.136 s
    OCR in drawing2.pdf: 1.987 s
    OCR in drawing3.pdf: 2.234 s
    ----------------------
    Total time:           8.702 s
    
    注意事项
    --------
    - 文件夹中应只包含图纸文件（PDF或图像）
    - 所有文件使用相同的识别参数
    - 如需为不同文件设置不同参数，请使用ocr_one_drawing()
    """
    
    # ============================================================
    # 步骤1: 加载识别模型
    # ============================================================
    start_time = time.time()
    from edocr2.keras_ocr.recognition import Recognizer
    from edocr2.keras_ocr.detection import Detector

    # 加载GD&T识别模型
    gdt_model = 'edocr2/models/recognizer_gdts.keras'
    recognizer_gdt = Recognizer(alphabet=tools.ocr_pipelines.read_alphabet(gdt_model))
    recognizer_gdt.model.load_weights(gdt_model)

    # 加载尺寸识别模型
    dim_model = 'edocr2/models/recognizer_dimensions_2.keras'
    alphabet_dim = tools.ocr_pipelines.read_alphabet(dim_model)
    recognizer_dim = Recognizer(alphabet=alphabet_dim)
    recognizer_dim.model.load_weights(dim_model)

    # 加载文字检测器
    detector = Detector()
    #detector.model.load_weights('path/to/custom/detector')  # 可选：自定义检测器

    # ============================================================
    # 步骤2: 模型预热
    # ============================================================
    # 使用虚拟图像进行首次推理
    dummy_image = np.zeros((1, 1, 3), dtype=np.float32)
    _ = recognizer_gdt.recognize(dummy_image)
    _ = recognizer_dim.recognize(dummy_image)
    dummy_image = np.zeros((32, 32, 3), dtype=np.float32)
    _ = detector.detect([dummy_image])
    end_time = time.time()

    # ============================================================
    # 步骤3: 获取文件夹中的所有文件
    # ============================================================
    file_paths = [
        os.path.join(folder_path, filename) 
        for filename in os.listdir(folder_path) 
        if os.path.isfile(os.path.join(folder_path, filename))
    ]
    times = []      # 记录每个文件的识别时间
    results = {}    # 存储所有文件的识别结果
    
    # ============================================================
    # 步骤4: 逐个处理文件
    # ============================================================
    for file_path in file_paths:
        # 为当前文件配置识别参数
        kwargs = {
            # ============================================================
            # 通用参数
            # ============================================================
            'file_path': file_path,           # 当前处理的文件路径
            'binary_thres': 127,              # 二值化阈值（0-255）
            'language': 'eng',                # Tesseract识别语言
            'autoframe': False,               # 是否自动检测边框
            'frame_thres': 0.9,               # 边框阈值
            
            # ============================================================
            # GD&T几何公差参数
            # ============================================================
            'recognizer_gdt': recognizer_gdt, # GD&T识别模型
            'GDT_thres': 0.02,                # GD&T框面积阈值
            
            # ============================================================
            # 尺寸标注参数
            # ============================================================
            'dimension_tuple': (detector, recognizer_dim, alphabet_dim),
            'cluster_thres': 20,              # 文本聚类距离阈值
            'max_char': 15,                   # 最大字符数限制
            'max_img_size': 1024,             # 图像块最大尺寸（批量处理用较小值）
            
            # ============================================================
            # 输出参数
            # ============================================================
            'backg_save': False,              # 不保存背景图
            'output_path': 'batch_output/',   # 批量输出目录
            'save_mask': True,                # 保存可视化标注图像
            'save_raw_output': True,          # 保存原始OCR结果
        }
        
        # 执行OCR识别
        results_, times_, _ = ocr_drawing(**kwargs)
        
        # 保存当前文件的结果
        results[os.path.basename(file_path)] = results_
        times.append(sum(times_))
        
        # 打印当前文件的识别统计
        
        # 打印当前文件的识别统计
        print(
            "OCR in {}:\n"
            "Drawing segmentation:      {:.3f} s\n"
            "Table prediction:          {:.3f} s\n"
            "GD&T prediction:           {:.3f} s\n"
            "Dimension & other info:    {:.3f} s\n"
            "Saving & processing:       {:.3f} s\n"
            "----------------------\n"
            "Total time:                {:.3f} s\n"
            .format(os.path.basename(file_path),times_[0], times_[1], times_[2], times_[3], times_[4], sum(times_)))

    # ============================================================
    # 步骤5: 打印总体统计报告
    # ============================================================
    final_time = time.time()
    print(
    "Session Timing Report:\n"
    "Loading session:           {:.3f} s\n"
    "----------------------\n"
    .format(end_time - start_time))
    
    # 打印每个文件的识别时间
    for i in range(len(file_paths)):
        print("OCR in {}: {:.3f} s".format(os.path.basename(file_paths[i]), times[i]))
    
    print(
        "----------------------\n"
        "Total time:           {:.3f} s\n"
        .format(final_time - start_time))
    
    return results
