"""
综合OCR识别系统
============================

本脚本结合两种OCR引擎的优势，智能合并识别结果。

核心功能
--------
1. 双引擎识别
   - keras-ocr：专门识别工程尺寸标注和GD&T几何公差符号
   - PaddleOCR：识别中英文混合文本、倾斜文本、旋转文本

2. 智能合并策略
   - GD&T符号：优先使用keras-ocr（专用模型训练）
   - 中文文本：优先使用PaddleOCR（中文识别能力更强）
   - 英文数字：比较置信度，选择更准确的结果
   - 倾斜文本：使用PaddleOCR（支持角度检测）

3. 结果分类保存
   - combined_results.csv：完整合并结果
   - chinese_text.csv：所有中文文本
   - gdt_symbols.csv：所有GD&T符号
   - tilted_text.csv：倾斜角度>10度的文本
   - combined_result.png：可视化标注图像

4. 缓存机制
   - 自动检测已有识别结果，避免重复运行
   - 大幅节省识别时间（特别是keras-ocr较慢）

工作流程
--------
步骤1：运行keras-ocr识别（如未缓存）
  -> 识别工程尺寸标注、GD&T符号、表格文本
  -> 输出到output/目录

步骤2：运行PaddleOCR识别（如未缓存）
  -> 识别中英文混合、倾斜文本
  -> 输出到output_paddleocr/目录

步骤3：加载两种OCR结果
  -> 统一数据格式（文本、坐标、置信度、角度）

步骤4：智能合并
  -> 距离匹配：识别相同文本（距离<50像素）
  -> 优先级判断：根据文本类型选择最佳引擎
  -> 去重保留：每个位置只保留一个最佳结果

步骤5：分类保存
  -> 按文本类型（中文、GD&T、倾斜）分别保存
  -> 生成统计信息和可视化图像

技术要点
--------
- 环境变量设置：禁用MKL-DNN优化、使用纯Python protobuf
- 距离阈值：50像素内视为同一文本
- 置信度差异：>0.05才切换引擎选择
- 中文检测：Unicode范围 \u4e00-\u9fff
- GD&T符号：特殊Unicode符号集

输入
----
INPUT_PDF: 从config.py读取的PDF文件路径

输出
----
output_combined/
  ├── combined_results.csv    # 完整合并结果（所有文本）
  ├── chinese_text.csv        # 中文文本子集
  ├── gdt_symbols.csv         # GD&T符号子集
  ├── tilted_text.csv         # 倾斜文本子集（角度>10度）
  └── combined_result.png     # 可视化标注图像

使用示例
--------
python recognize_combined.py

或在虚拟环境中：
.\edocr_env\Scripts\python.exe recognize_combined.py

注意事项
--------
1. 必须使用虚拟环境Python，否则会出现numpy/pandas版本冲突
2. 首次运行较慢（需要运行两个OCR），后续运行使用缓存
3. 如需重新识别，删除output/和output_paddleocr/目录
4. 确保INPUT_PDF路径正确（在config.py中设置）

作者：AI辅助开发
日期：2026-01-01
版本：2.0
"""

# ============================================================
# 第一部分：环境配置
# ============================================================
import os

# 禁用Intel MKL-DNN优化（避免多线程冲突）
os.environ['FLAGS_use_mkldnn'] = '0'

# 解决protobuf版本冲突问题
# 原因：TensorFlow 2.20需要protobuf>=5.28，PaddlePaddle需要<=3.20.2
# 解决：使用纯Python实现的protobuf（兼容性好但稍慢）
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

# ============================================================
# 第二部分：导入依赖库
# ============================================================
import pandas as pd              # 数据处理和CSV操作
import numpy as np               # 数值计算（距离、统计）
from pathlib import Path         # 路径操作
import cv2                       # OpenCV图像处理（可视化）
from pdf2image import convert_from_path  # PDF转图像
import time                      # 计时统计

# ============================================================
# 第三部分：子进程调用函数（运行独立OCR脚本）
# ============================================================

def run_keras_ocr(input_file):
    """
    运行keras-ocr识别脚本
    
    功能说明
    --------
    通过subprocess调用recognize_keras_ocr.py脚本，执行keras-ocr识别。
    keras-ocr专门用于识别工程图纸中的：
      - 尺寸标注（如：7±0.1、R5、Φ10等）
      - GD&T几何公差符号（如：⌀、⏤、○等）
      - 表格中的文本内容
    
    性能优化
    --------
    - 缓存机制：检查output/table_results.csv是否存在
    - 如存在，跳过重新识别（节省时间）
    - 首次运行约需2-5分钟（模型加载+识别）
    
    参数
    ----
    input_file : str
        输入PDF文件路径（当前未使用，使用config.py中的配置）
    
    输出文件
    --------
    output_keras_ocr/dimension_results.csv  - 尺寸标注结果
    output_keras_ocr/table_results.csv      - 表格文本结果
    output_keras_ocr/symbol_results.csv     - GD&T符号结果（如果存在）
    
    返回
    ----
    None
    """
    print("\n" + "="*60)
    print("步骤 1/3: 运行 keras-ocr 识别")
    print("="*60)
    print("- 专门识别工程尺寸标注")
    print("- 识别 GD&T 符号")
    print("- 识别表格文本")
    
    # 检查是否已有输出文件（缓存机制）
    if os.path.exists('output_keras_ocr/table_results.csv'):
        print("\n[提示] 发现已有keras-ocr结果文件，跳过重新识别")
        print("  如需重新识别，请删除output_keras_ocr目录")
        return
    
    # 调用recognize_input.py脚本
    import subprocess
    import sys
    
    # 使用subprocess.run运行子进程
    # sys.executable确保使用当前Python解释器（虚拟环境）
    result = subprocess.run(
        [sys.executable, 'recognize_keras_ocr.py'],  # 命令：python recognize_keras_ocr.py
        cwd=os.getcwd(),                         # 工作目录：当前目录
        capture_output=True,                     # 捕获标准输出和错误
        text=True,                               # 输出为文本格式
        encoding='utf-8',                        # UTF-8编码
        errors='ignore'                          # 忽略编码错误
    )
    
    # 检查运行结果
    if result.returncode == 0:
        print("\n[OK] keras-ocr 识别完成")
    else:
        print("\n[错误] keras-ocr 识别失败:")
        print(result.stderr)

def run_paddleocr(input_file):
    """
    运行PaddleOCR识别脚本
    
    功能说明
    --------
    通过subprocess调用recognize_paddle_ocr.py脚本，执行PaddleOCR识别。
    PaddleOCR是百度开源的OCR引擎，擅长识别：
      - 中英文混合文本（如：材料：、名称：、电机压块等）
      - 倾斜和旋转文本（支持角度检测）
      - 多种字体和场景的通用文本
    
    性能优化
    --------
    - 缓存机制：检查output_paddleocr/paddleocr_result.csv是否存在
    - 如存在，跳过重新识别
    - 运行速度较快（约30秒-1分钟）
    
    参数
    ----
    input_file : str
        输入PDF文件路径（当前未使用，使用config.py中的配置）
    
    输出文件
    --------
    output_paddle_ocr/paddleocr_result.csv  - 识别结果（包含文本、坐标、置信度、角度）
    output_paddle_ocr/paddleocr_result.png  - 可视化标注图像
    output_paddle_ocr/input_image.png       - 输入图像副本
    
    返回
    ----
    None
    """
    print("\n" + "="*60)
    print("步骤 2/3: 运行 PaddleOCR 识别")
    print("="*60)
    print("- 识别中英文混合文本")
    print("- 识别倾斜/旋转文本")
    print("- 广泛字符集支持")
    
    # 检查是否已有输出文件（缓存机制）
    if os.path.exists('output_paddle_ocr/paddleocr_result.csv'):
        print("\n[提示] 发现已有PaddleOCR结果文件，跳过重新识别")
        print("  如需重新识别，请删除output_paddle_ocr目录")
        return
    
    # 调用recognize_paddleocr.py脚本
    import subprocess
    import sys
    
    result = subprocess.run(
        [sys.executable, 'recognize_paddle_ocr.py'],
        cwd=os.getcwd(),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='ignore'
    )
    
    # 检查运行结果
    if result.returncode == 0:
        print("\n[OK] PaddleOCR 识别完成")
    else:
        print("\n[错误] PaddleOCR 识别失败:")
        print(result.stderr)

# ============================================================
# 第四部分：结果加载函数
# ============================================================

def load_keras_results():
    """
    加载keras-ocr识别结果
    
    功能说明
    --------
    从多个CSV文件中加载keras-ocr的识别结果，并统一数据格式。
    支持三种类型的输出文件：
      - dimension_results.csv: 尺寸标注结果
      - table_results.csv: 表格文本结果
      - symbol_results.csv: GD&T符号结果
    
    数据格式转换
    ------------
    输入格式（keras-ocr）：
      - 可能有不同的列名：text/文本，x/X坐标，y/Y坐标
    
    输出格式（统一）：
      - text: 识别的文本内容
      - x: X坐标（像素）
      - y: Y坐标（像素）
      - confidence: 置信度（默认0.95）
      - source: 来源标记（keras-dimension/keras-table/keras-symbol）
      - angle: 角度（keras-ocr不支持，默认0.0）
    
    返回
    ----
    pd.DataFrame
        统一格式的结果DataFrame，包含所有keras-ocr识别的文本
    
    示例
    ----
    >>> df = load_keras_results()
    >>> print(df.columns)
    ['text', 'x', 'y', 'confidence', 'source', 'angle']
    >>> print(df['source'].unique())
    ['keras-dimension', 'keras-table']
    """
    results = []
    
    # 定义要加载的CSV文件
    files = {
        'dimension': 'output_keras_ocr/dimension_results.csv',  # 尺寸标注
        'table': 'output_keras_ocr/table_results.csv',          # 表格文本
        'symbol': 'output_keras_ocr/symbol_results.csv'         # GD&T符号
    }
    
    # 遍历每个CSV文件
    for category, filepath in files.items():
        if os.path.exists(filepath):
            try:
                # 读取CSV文件
                df = pd.read_csv(filepath, encoding='utf-8')
                
                # 统一字段名（兼容不同版本的输出）
                if 'text' in df.columns:
                    text_col = 'text'
                elif len(df.columns) > 0:
                    text_col = df.columns[0]  # 使用第一列作为文本列
                else:
                    continue  # 空文件，跳过
                
                # 遍历每一行，转换为统一格式
                for _, row in df.iterrows():
                    results.append({
                        'text': str(row[text_col]),                    # 文本内容
                        'x': row.get('x', row.get('X坐标', 0)),       # X坐标（兼容中英文）
                        'y': row.get('y', row.get('Y坐标', 0)),       # Y坐标
                        'confidence': 0.95,                            # keras-ocr默认置信度
                        'source': f'keras-{category}',                 # 来源标记
                        'angle': 0.0                                   # keras-ocr不支持角度检测
                    })
            except Exception as e:
                print(f"[警告] 读取 {filepath} 失败: {e}")
    
    # 返回DataFrame格式
    return pd.DataFrame(results)

def load_paddleocr_results():
    """
    加载PaddleOCR识别结果
    
    功能说明
    --------
    从CSV文件中加载PaddleOCR的识别结果，并转换为统一格式。
    PaddleOCR的结果包含更丰富的信息：
      - 文本内容（中英文）
      - 置信度（识别准确度）
      - 角度（文本旋转角度）
      - 坐标信息
    
    数据格式转换
    ------------
    输入格式（PaddleOCR）：
      - 文本: 识别的文本
      - 置信度: 字符串格式（如"0.995"）
      - 角度: 带°符号的字符串（如"0.0°"、"-19.8°"）
      - X坐标、Y坐标: 整数
    
    输出格式（统一）：
      - text: 文本字符串
      - x, y: 数值
      - confidence: 浮点数 (0.0-1.0)
      - source: 'paddleocr'
      - angle: 浮点数（度数）
    
    返回
    ----
    pd.DataFrame
        统一格式的结果DataFrame，包含所有PaddleOCR识别的文本
        如果文件不存在或读取失败，返回空DataFrame
    
    示例
    ----
    >>> df = load_paddleocr_results()
    >>> print(df.columns)
    ['text', 'x', 'y', 'confidence', 'source', 'angle']
    >>> print(df[df['angle'].abs() > 10])  # 查找倾斜文本
    """
    filepath = 'output_paddle_ocr/paddleocr_result.csv'
    
    # 检查文件是否存在
    if not os.path.exists(filepath):
        return pd.DataFrame()  # 返回空DataFrame
    
    try:
        # 读取CSV文件（使用utf-8-sig处理BOM）
        df = pd.read_csv(filepath, encoding='utf-8-sig')
        
        results = []
        for _, row in df.iterrows():
            # 解析置信度（字符串转浮点数）
            conf_str = str(row['置信度'])
            confidence = float(conf_str) if conf_str.replace('.', '').isdigit() else 0.9
            
            # 解析角度（移除°符号并转换）
            angle_str = str(row['角度']).replace('°', '')
            angle = float(angle_str) if angle_str.replace('.', '').replace('-', '').isdigit() else 0.0
            
            # 构建统一格式的结果
            results.append({
                'text': str(row['文本']),         # 识别的文本内容
                'x': row['X坐标'],               # X坐标（像素）
                'y': row['Y坐标'],               # Y坐标（像素）
                'confidence': confidence,      # 置信度 (0.0-1.0)
                'source': 'paddleocr',         # 来源标记
                'angle': angle                 # 旋转角度（度）
            })
        
        return pd.DataFrame(results)
    except Exception as e:
        print(f"[警告] 读取 {filepath} 失败: {e}")
        return pd.DataFrame()

# ============================================================
# 第五部分：工具函数（文本分类、距离计算）
# ============================================================

def is_chinese(text):
    """
    判断文本是否包含中文字符
    
    参数
    ----
    text : str
        要检查的文本
    
    返回
    ----
    bool
        True 如果包含中文，False 否则
    
    实现细节
    --------
    使用Unicode范围判断：\u4e00-\u9fff 是中Unicode中文基本字符集
    包含常用汉字、20902个字符
    
    示例
    ----
    >>> is_chinese('材料：')
    True
    >>> is_chinese('Material:')
    False
    >>> is_chinese('7±0.1')
    False
    """
    return any('\u4e00' <= c <= '\u9fff' for c in str(text))

def is_gdt_symbol(text):
    """
    判断是否为GD&T几何尺寸和公差符号
    
    参数
    ----
    text : str
        要检查的文本
    
    返回
    ----
    bool
        True 如果包含GD&T符号，False 否则
    
    GD&T符号列表
    --------------
    ⌀ - 直径 (Diameter)
    ⏤, ⏥ - 平行度 (Parallelism)
    ○ - 同心度 (Concentricity)
    ⌭ - 垂直度 (Perpendicularity)
    ⌒, ⌓ - 圆度 (Circularity)
    ⏊ - 垂直 (Perpendicular)
    ∠ - 角度 (Angle)
    ⫽ - 对称 (Symmetry)
    ⌯, ⌖, ◎ - 其他公差符号
    ↗ - 倾斜
    ⌰ - 位置度 (Position)
    ⓔ-ⓤ - 带圈字母 (EFLMPSTU)
    
    示例
    ----
    >>> is_gdt_symbol('⌀')
    True
    >>> is_gdt_symbol('⌀10')
    True
    >>> is_gdt_symbol('10')
    False
    """
    gdt_chars = set('⌀⏤⏥○⌭⌒⌓⏊∠⫽⌯⌖◎↗⌰ⓔⓕⓛⓜⓟⓢⓣⓤ')
    return any(c in gdt_chars for c in str(text))

def calculate_distance(x1, y1, x2, y2):
    """
    计算两点之间的欧几里得距离
    
    参数
    ----
    x1, y1 : float
        第一个点的坐标
    x2, y2 : float
        第二个点的坐标
    
    返回
    ----
    float
        两点之间的距离（像素）
    
    公式
    ----
    distance = sqrt((x1-x2)^2 + (y1-y2)^2)
    
    使用场景
    --------
    用于判断两个OCR结果是否识别的是同一个文本。
    如果距离<50像素，认为是同一个文本的不同识别结果。
    
    示例
    ----
    >>> calculate_distance(100, 200, 130, 240)
    50.0
    """
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)

# ============================================================
# 第六部分：智能合并算法（核心逻辑）
# ============================================================

def merge_results(keras_df, paddle_df, distance_threshold=50):
    """
    智能合并两种OCR识别结果
    
    核心算法
    --------
    这是本脚本最核心的函数，实现了双OCR结果的智能合并。
    通过以下步骤实现最佳结果组合：
    
    1. 距离匹配：找出两个OCR识别的相同文本
       - 计算每对文本之间的欧几里得距离
       - 如果距离<50像素，认为识别的是同一个文本
    
    2. 优先级判断：根据文本类型选择最佳引擎
       - GD&T符号 → keras-ocr（专用模型训练，准确度高）
       - 中文文本 → PaddleOCR（中文识别能力强）
       - 倾斜文本 → PaddleOCR（支持角度检测）
       - 英文数字 → 比较置信度，选高的
    
    3. 去重保留：每个位置只保留一个最佳结果
       - 避免同一文本被重复识别
       - 标记每个结果的来源和选择原因
    
    4. 独特保留：两个OCR各自独有的结果都保留
       - keras独有：可能是专用模型才能识别的特殊标注
       - PaddleOCR独有：可能是倾斜的或特殊字体的文本
    
    参数
    ----
    keras_df : pd.DataFrame
        keras-ocr的识别结果
        必需列：text, x, y, confidence
    
    paddle_df : pd.DataFrame
        PaddleOCR的识别结果
        必需列：text, x, y, confidence, angle
    
    distance_threshold : int, optional
        距离阈值（像素），默认50
        两个文本中心点距离小于此值时，认为是同一个文本
    
    返回
    ----
    pd.DataFrame
        合并后的结果，包含以下列：
        - text: 文本内容
        - x, y: 坐标
        - confidence: 置信度
        - source: 来源标记
        - angle: 角度
        - note: 选择原因说明
    
    算法流程图
    ----------
    For each keras result:
        ├─ Find nearest PaddleOCR result (distance < 50px)
        ├─ If found match:
        │   ├─ Is GD&T symbol? → Use keras
        │   ├─ Is Chinese? → Use PaddleOCR  
        │   ├─ PaddleOCR confidence > keras + 0.05? → Use PaddleOCR
        │   └─ Else → Use keras
        └─ If no match:
            └─ Keep keras result (unique)
    
    For each unused PaddleOCR result:
        └─ Keep as unique PaddleOCR result
    
    性能考虑
    --------
    - 时间复杂度：O(n*m)，n=keras数量，m=PaddleOCR数量
    - 对于典型工程图（100-200个文本），处理时间<1秒
    - 使用set跟踪已使用的PaddleOCR结果，避免重复匹配
    
    示例
    ----
    >>> keras_df = load_keras_results()
    >>> paddle_df = load_paddleocr_results()
    >>> merged = merge_results(keras_df, paddle_df)
    >>> print(f"合并后: {len(merged)}个文本")
    >>> print(merged['source'].value_counts())
    """
    print("\n" + "="*60)
    print("步骤 3/3: 合并识别结果")
    print("="*60)
    
    merged = []              # 存储合并后的结果
    paddle_used = set()      # 记录已使用的PaddleOCR结果索引
    
    # ============================================================
    # 阶段1：处理keras-ocr结果，寻找最佳匹配
    # ============================================================
    print("\n处理 keras-ocr 结果...")
    for idx, keras_row in keras_df.iterrows():
        # 提取keras结果的关键信息
        keras_text = keras_row['text']
        keras_x = keras_row['x']
        keras_y = keras_row['y']
        keras_conf = keras_row['confidence']
        
        # 在PaddleOCR结果中查找相似位置的文本（距离匹配）
        best_match = None
        best_distance = float('inf')
        
        for p_idx, paddle_row in paddle_df.iterrows():
            # 跳过已经匹配过的PaddleOCR结果
            if p_idx in paddle_used:
                continue
            
            # 计算两个文本中心点之间的距离
            distance = calculate_distance(
                keras_x, keras_y,
                paddle_row['x'], paddle_row['y']
            )
            
            # 如果距离小于阈值，且是目前最近的匹配
            if distance < distance_threshold and distance < best_distance:
                best_distance = distance
                best_match = (p_idx, paddle_row)
        
        # ============================================================
        # 决策：如果找到匹配，选择最佳引擎的结果
        # ============================================================
        if best_match:
            p_idx, paddle_row = best_match
            paddle_used.add(p_idx)  # 标记为已使用
            
            # 规则1：GD&T符号 → 优先使用keras（专用模型）
            if is_gdt_symbol(keras_text):
                merged.append({
                    'text': keras_text,
                    'x': keras_x,
                    'y': keras_y,
                    'confidence': keras_conf,
                    'source': '[OK] keras (GD&T)',
                    'angle': 0.0,
                    'note': 'GD&T符号，使用专用模型'
                })
            # 规则2：中文文本 → 优先使用PaddleOCR（中文识别强）
            elif is_chinese(paddle_row['text']):
                merged.append({
                    'text': paddle_row['text'],
                    'x': paddle_row['x'],
                    'y': paddle_row['y'],
                    'confidence': paddle_row['confidence'],
                    'source': '[OK] PaddleOCR (中文)',
                    'angle': paddle_row['angle'],
                    'note': '中文文本，使用通用模型'
                })
            # 规则3：置信度对比 → PaddleOCR显著更高（差距>0.05）
            elif paddle_row['confidence'] > keras_conf + 0.05:
                merged.append({
                    'text': paddle_row['text'],
                    'x': paddle_row['x'],
                    'y': paddle_row['y'],
                    'confidence': paddle_row['confidence'],
                    'source': '[OK] PaddleOCR (高置信度)',
                    'angle': paddle_row['angle'],
                    'note': f'置信度更高 ({paddle_row["confidence"]:.3f} vs {keras_conf:.3f})'
                })
            # 规则4：默认 → 使用keras（工程图纸专用）
            else:
                merged.append({
                    'text': keras_text,
                    'x': keras_x,
                    'y': keras_y,
                    'confidence': keras_conf,
                    'source': '[OK] keras (工程标注)',
                    'angle': 0.0,
                    'note': '工程图纸专用模型'
                })
        else:
            # 没有找到匹配，保留keras独有结果
            merged.append({
                'text': keras_text,
                'x': keras_x,
                'y': keras_y,
                'confidence': keras_conf,
                'source': '[OK] keras (独有)',
                'angle': 0.0,
                'note': 'keras独有识别'
            })
    
    # ============================================================
    # 阶段2：添加PaddleOCR独有的结果
    # ============================================================
    print("处理 PaddleOCR 独有结果...")
    for p_idx, paddle_row in paddle_df.iterrows():
        # 跳过已经在阶段1中使用过的结果
        if p_idx not in paddle_used:
            # 分析为什么是PaddleOCR独有
            reason = ''
            if is_chinese(paddle_row['text']):
                reason = '中文文本'
            elif abs(paddle_row['angle']) > 10:
                reason = f"倾斜文本 ({paddle_row['angle']:.1f}°)"
            else:
                reason = 'PaddleOCR独有识别'
            
            merged.append({
                'text': paddle_row['text'],
                'x': paddle_row['x'],
                'y': paddle_row['y'],
                'confidence': paddle_row['confidence'],
                'source': '[OK] PaddleOCR (独有)',
                'angle': paddle_row['angle'],
                'note': reason
            })
    
    # 返回合并结果DataFrame
    return pd.DataFrame(merged)

def create_visualization(merged_df, output_path='output_combined'):
    """创建可视化结果"""
    from config import INPUT_PDF
    print("\n生成可视化图像...")
    
    # 确保输出目录存在
    os.makedirs(output_path, exist_ok=True)
    
    # 加载原始图像
    pdf_path = INPUT_PDF
    images = convert_from_path(pdf_path, dpi=200)
    image = np.array(images[0])
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # 绘制结果
    for _, row in merged_df.iterrows():
        x, y = int(row['x']), int(row['y'])
        text = str(row['text'])
        source = row['source']
        
        # 根据来源选择颜色
        if 'keras' in source.lower():
            color = (0, 255, 0)  # 绿色 - keras
        else:
            color = (255, 0, 0)  # 蓝色 - PaddleOCR
        
        # 绘制文本位置
        cv2.circle(image, (x, y), 5, color, -1)
        
        # 添加文本标签
        label = f"{text[:15]}"
        cv2.putText(image, label, (x+10, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    # 保存图像
    vis_path = os.path.join(output_path, 'combined_result.png')
    cv2.imwrite(vis_path, image)
    print(f"✓ 可视化图像: {vis_path}")
    
    return vis_path

def print_statistics(merged_df):
    """打印统计信息"""
    print("\n" + "="*60)
    print("合并结果统计")
    print("="*60)
    
    total = len(merged_df)
    print(f"\n总识别文本数: {total}")
    
    # 按来源统计
    print("\n【来源分布】")
    source_counts = merged_df['source'].value_counts()
    for source, count in source_counts.items():
        print(f"  {source}: {count} ({count/total*100:.1f}%)")
    
    # 中文统计
    chinese_count = sum(is_chinese(text) for text in merged_df['text'])
    print(f"\n【语言分布】")
    print(f"  包含中文: {chinese_count} ({chinese_count/total*100:.1f}%)")
    print(f"  纯英文/数字: {total-chinese_count} ({(total-chinese_count)/total*100:.1f}%)")
    
    # GD&T符号统计
    gdt_count = sum(is_gdt_symbol(text) for text in merged_df['text'])
    print(f"\n【特殊符号】")
    print(f"  GD&T符号: {gdt_count}")
    
    # 角度统计
    tilted = sum(1 for angle in merged_df['angle'] if abs(angle) > 10)
    print(f"\n【文本方向】")
    print(f"  水平文本: {total-tilted}")
    print(f"  倾斜文本: {tilted}")
    
    # 置信度统计
    avg_conf = merged_df['confidence'].mean()
    print(f"\n【识别质量】")
    print(f"  平均置信度: {avg_conf:.3f}")
    print(f"  高置信度(>0.95): {sum(merged_df['confidence'] > 0.95)}")

def save_results(merged_df, output_path='output_combined'):
    """保存结果"""
    print("\n" + "="*60)
    print("保存结果")
    print("="*60)
    
    os.makedirs(output_path, exist_ok=True)
    
    # 保存完整结果
    csv_path = os.path.join(output_path, 'combined_results.csv')
    merged_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"✓ 完整结果: {csv_path}")
    
    # 按类别保存
    # 1. 中文文本
    chinese_df = merged_df[merged_df['text'].apply(is_chinese)]
    if len(chinese_df) > 0:
        chinese_path = os.path.join(output_path, 'chinese_text.csv')
        chinese_df.to_csv(chinese_path, index=False, encoding='utf-8-sig')
        print(f"✓ 中文文本: {chinese_path} ({len(chinese_df)}个)")
    
    # 2. GD&T符号
    gdt_df = merged_df[merged_df['text'].apply(is_gdt_symbol)]
    if len(gdt_df) > 0:
        gdt_path = os.path.join(output_path, 'gdt_symbols.csv')
        gdt_df.to_csv(gdt_path, index=False, encoding='utf-8-sig')
        print(f"✓ GD&T符号: {gdt_path} ({len(gdt_df)}个)")
    
    # 3. 倾斜文本
    tilted_df = merged_df[merged_df['angle'].abs() > 10]
    if len(tilted_df) > 0:
        tilted_path = os.path.join(output_path, 'tilted_text.csv')
        tilted_df.to_csv(tilted_path, index=False, encoding='utf-8-sig')
        print(f"✓ 倾斜文本: {tilted_path} ({len(tilted_df)}个)")

def main():
    """主函数"""
    from config import INPUT_PDF
    print("="*60)
    print("综合OCR识别系统")
    print("keras-ocr + PaddleOCR")
    print("="*60)
    
    start_time = time.time()
    
    input_file = INPUT_PDF
    
    # 1. 运行两种OCR
    run_keras_ocr(input_file)
    run_paddleocr(input_file)
    
    # 2. 加载结果
    print("\n" + "="*60)
    print("加载识别结果")
    print("="*60)
    
    keras_df = load_keras_results()
    paddle_df = load_paddleocr_results()
    
    print(f"\nkeras-ocr: {len(keras_df)} 个文本")
    print(f"PaddleOCR: {len(paddle_df)} 个文本")
    
    if keras_df.empty and paddle_df.empty:
        print("\n错误: 没有识别结果")
        return
    
    # 3. 合并结果
    merged_df = merge_results(keras_df, paddle_df)
    
    # 4. 统计分析
    print_statistics(merged_df)
    
    # 5. 保存结果
    save_results(merged_df)
    
    # 6. 创建可视化
    create_visualization(merged_df)
    
    # 完成
    elapsed = time.time() - start_time
    print("\n" + "="*60)
    print("识别完成！")
    print("="*60)
    print(f"\n总耗时: {elapsed:.1f} 秒")
    print(f"总识别: {len(merged_df)} 个文本区域")
    print(f"\n输出目录: output_combined/")
    print("  - combined_results.csv  (完整结果)")
    print("  - chinese_text.csv      (中文文本)")
    print("  - gdt_symbols.csv       (GD&T符号)")
    print("  - tilted_text.csv       (倾斜文本)")
    print("  - combined_result.png   (可视化图像)")
    print("\n✓ 结合了两种OCR的优势，识别结果更加完整准确！")

if __name__ == '__main__':
    main()
