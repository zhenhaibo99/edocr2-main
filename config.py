"""
全局配置文件
统一管理输入文件路径和其他配置项
"""

# 输入文件配置
# INPUT_PDF = 'tests/input.pdf'
INPUT_PDF = 'tests/01-30A-01-009-V00.pdf'
# 输出目录配置
OUTPUT_DIR = 'output'
OUTPUT_PADDLEOCR = 'output_paddleocr'
OUTPUT_COMBINED = 'output_combined'
OUTPUT_MULTIANGLE = 'output_multiangle'

# OCR配置
DPI = 200  # PDF转图像的DPI
LANGUAGE = 'eng'  # 语言设置

# 合并配置
DISTANCE_THRESHOLD = 50  # 相似位置判断阈值（像素）
CONFIDENCE_DIFF = 0.05   # 置信度差异阈值
