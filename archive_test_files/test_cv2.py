# ============================================================
# OpenCV (cv2) 功能测试脚本
# ============================================================
"""
文件名：test_cv2.py
功能：测试OpenCV库的导入和基本功能

测试目的
--------
1. 验证cv2模块能否正确导入
2. 检查imread函数是否可用
3. 测试图像读取功能
4. 诊断OpenCV安装问题

常见问题
--------
问题1：ImportError: DLL load failed
  原因：缺少Visual C++ Redistributable
  解决：安装VC++ 2015-2019 Redistributable

问题2：cv2.imread not available
  原因：cv2模块不完整或版本不兼容
  解决：重新安装 pip install opencv-python

问题3：Image loaded: Failed
  原因：图像文件不存在或路径错误
  解决：检查文件路径和格式

技术背景
--------
OpenCV (Open Source Computer Vision Library) 是一个开源计算机视觉库。
本项目使用OpenCV进行：
  - 图像读取和保存
  - 图像预处理（灰度化、二值化）
  - 轮廓检测和形状识别
  - 图像分割和图层提取

测试流程
--------
1. 显示Python路径（前3个）
2. 尝试导入cv2模块
3. 检查imread函数是否存在
4. 读取测试图像
5. 输出诊断信息

作者：edocr2项目组
日期：2024
"""

# ============================================================
# 步骤1: 显示Python环境路径
# ============================================================
# 功能：显示Python模块搜索路径，用于诊断导入问题
# sys.path决定了Python从哪些目录查找模块
import sys
print("="*60)
print("OpenCV (cv2) 功能测试")
print("="*60)
print("\nPython模块搜索路径（前3个）:")
for i, path in enumerate(sys.path[:3], 1):
    print(f"  {i}. {path}")

# ============================================================
# 步骤2: 测试cv2导入和功能
# ============================================================
# 使用try-except捕获所有可能的错误
try:
    # ------------------------------------------------------------
    # 2.1 导入cv2模块
    # ------------------------------------------------------------
    print("\n" + "-"*60)
    print("测试1: 导入cv2模块")
    print("-"*60)
    import cv2
    print(f"✓ cv2模块导入成功")
    print(f"  模块类型: {type(cv2)}")
    print(f"  OpenCV版本: {cv2.__version__ if hasattr(cv2, '__version__') else '未知'}")
    
    # ------------------------------------------------------------
    # 2.2 检查imread函数
    # ------------------------------------------------------------
    print("\n" + "-"*60)
    print("测试2: 检查imread函数")
    print("-"*60)
    print(f"imread函数存在: {hasattr(cv2, 'imread')}")
    
    if hasattr(cv2, 'imread'):
        # ------------------------------------------------------------
        # 2.3 测试图像读取
        # ------------------------------------------------------------
        print("\n" + "-"*60)
        print("测试3: 读取测试图像")
        print("-"*60)
        
        # 尝试读取测试图像
        test_image_path = 'output_keras_ocr/input_mask.png'
        print(f"尝试读取: {test_image_path}")
        
        img = cv2.imread(test_image_path)
        
        if img is not None:
            print(f"✓ 图像读取成功")
            print(f"  图像尺寸: {img.shape}")
            print(f"  数据类型: {img.dtype}")
            print(f"  像素范围: [{img.min()}, {img.max()}]")
        else:
            print(f"✗ 图像读取失败")
            print(f"  可能原因：")
            print(f"    1. 文件不存在")
            print(f"    2. 文件格式不支持")
            print(f"    3. 路径错误")
    else:
        # ------------------------------------------------------------
        # 2.4 诊断：imread不可用
        # ------------------------------------------------------------
        print("✗ cv2.imread函数不可用")
        print("\n可用的cv2函数（前20个）:")
        available_attrs = [x for x in dir(cv2) if not x.startswith('_')][:20]
        for i, attr in enumerate(available_attrs, 1):
            print(f"  {i}. {attr}")
        
        print("\n建议：")
        print("  1. 重新安装OpenCV: pip uninstall opencv-python")
        print("                       pip install opencv-python")
        print("  2. 检查是否安装了opencv-python-headless")
        print("  3. 尝试其他版本: pip install opencv-python==4.6.0.66")

except Exception as e:
    # ------------------------------------------------------------
    # 2.5 错误处理
    # ------------------------------------------------------------
    print("\n" + "="*60)
    print("错误: OpenCV导入或使用失败")
    print("="*60)
    print(f"错误类型: {type(e).__name__}")
    print(f"错误信息: {e}")
    print("\n详细错误堆栈:")
    import traceback
    traceback.print_exc()
    
    print("\n常见解决方案:")
    print("  1. 安装OpenCV: pip install opencv-python")
    print("  2. 安装VC++ Redistributable (Windows)")
    print("  3. 检查Python版本兼容性")
    print("  4. 尝试在虚拟环境中重新安装")

# ============================================================
# 测试完成
# ============================================================
print("\n" + "="*60)
print("测试完成")
print("="*60)
