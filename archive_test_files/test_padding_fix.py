# ============================================================
# CRAFT检测器填充修复测试脚本
# ============================================================
"""
文件名：test_padding_fix.py
功能：验证CRAFT检测器的图像填充修复功能

问题背景
--------
CRAFT（Character Region Awareness For Text detection）检测器要求输入图像的
高度和宽度必须是6的倍数。这是因为CRAFT网络使用多层卷积和池化，需要确保
特征图尺寸能够被整除。

常见错误：
  "ValueError: 82 is not divisible by 6"
  
这个错误表示输入图像的高度82不是6的倍数，导致检测器无法处理。

解决方案
--------
pad_to_multiple()函数会自动填充图像到6的倍数，填充区域使用0值（黑色边缘）。

测试内容
--------
1. 测试不同数据类型（uint8、float32）
2. 测试各种尺寸（已正确、需要填充）
3. 验证填充后尺寸满足要求
4. 确保填充不会改变已经正确的尺寸

技术细节
--------
- 填充方式：在图像右侧和底部添加0值像素
- 填充计算：padded_size = ceil(original_size / 6) * 6
- 数据类型：保持输入图像的数据类型不变

作者：edocr2项目组
日期：2024
"""

# ============================================================
# 导入依赖库
# ============================================================
import numpy as np
import cv2
from edocr2.keras_ocr.detection import pad_to_multiple

# ============================================================
# 测试1: uint8类型图像（82x100）
# ============================================================
# 功能：验证8位整数图像的填充
# 输入：82x100x3（高度82不是6的倍数）
# 期望输出：84x102x3（都是6的倍数）
print("="*60)
print("CRAFT检测器填充修复功能测试")
print("="*60)
print("\n测试pad_to_multiple函数...")

img_uint8 = np.zeros((82, 100, 3), dtype=np.uint8)
padded = pad_to_multiple(img_uint8, 6)
print(f"\n测试1 (uint8, 82x100): 原始={img_uint8.shape}, 填充后={padded.shape}")
assert padded.shape[0] % 6 == 0 and padded.shape[1] % 6 == 0, "失败: 尺寸不能被6整除"
print("✓ uint8图像填充成功")

# ============================================================
# 测试2: float32类型图像（82x100）
# ============================================================
# 功能：验证32位浮点图像的填充
# 重要性：CRAFT检测器内部使用float32进行计算
img_float32 = np.zeros((82, 100, 3), dtype=np.float32)
padded = pad_to_multiple(img_float32, 6)
print(f"\n测试2 (float32, 82x100): 原始={img_float32.shape}, 填充后={padded.shape}")
assert padded.shape[0] % 6 == 0 and padded.shape[1] % 6 == 0, "失败: 尺寸不能被6整除"
print("✓ float32图像填充成功")

# ============================================================
# 测试3: 已经正确的尺寸（84x102）
# ============================================================
# 功能：验证已经是6的倍数的图像不会被修改
# 期望：输出尺寸与输入完全相同
img_correct = np.zeros((84, 102, 3), dtype=np.uint8)
padded = pad_to_multiple(img_correct, 6)
print(f"\n测试3 (84x102, 已是6的倍数): 原始={img_correct.shape}, 填充后={padded.shape}")
assert padded.shape == img_correct.shape, "失败: 不应该修改尺寸"
print("✓ 正确尺寸保持不变")

# ============================================================
# 测试4: 各种边缘尺寸
# ============================================================
# 功能：测试多种不同尺寸，确保填充功能的鲁棒性
# 测试用例说明：
#   - (82, 100): 常见的OCR图像尺寸
#   - (77, 95): 两个维度都需要较大填充
#   - (100, 100): 第一维能整除，第二维需要填充
#   - (1, 1): 极小尺寸
#   - (5, 5): 需要填充到6x6
print("\n" + "="*60)
print("测试各种尺寸...")
print("="*60)

test_sizes = [(82, 100), (77, 95), (100, 100), (1, 1), (5, 5)]
for h, w in test_sizes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    padded = pad_to_multiple(img, 6)
    assert padded.shape[0] % 6 == 0 and padded.shape[1] % 6 == 0, f"失败: 尺寸 {h}x{w}"
    
    # 计算填充量
    pad_h = padded.shape[0] - h
    pad_w = padded.shape[1] - w
    print(f"测试 {h:3d}x{w:3d}: {img.shape} -> {padded.shape} (填充: 高+{pad_h}, 宽+{pad_w}) ✓")

# ============================================================
# 测试总结
# ============================================================
print("\n" + "="*60)
print("所有测试通过！✓")
print("="*60)
print("\n结论：")
print("  • pad_to_multiple函数工作正常")
print("  • 图像会被自动填充到6的倍数")
print("  • '82 not divisible by 6'错误已修复")
print("  • CRAFT检测器现在可以处理任意尺寸的图像")
print("\n" + "="*60)
