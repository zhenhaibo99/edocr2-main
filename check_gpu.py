# ============================================================
# GPU加速检测脚本
# ============================================================
"""
检查当前环境是否启用GPU加速

检测内容：
1. TensorFlow GPU支持
2. PaddlePaddle GPU支持
3. CUDA可用性
4. GPU设备信息
"""

print("="*60)
print("GPU加速状态检测")
print("="*60)

# ============================================================
# 1. 检测TensorFlow GPU支持（keras-ocr使用）
# ============================================================
print("\n[1] TensorFlow GPU检测")
print("-"*60)
try:
    import tensorflow as tf
    print(f"✓ TensorFlow版本: {tf.__version__}")
    
    # 检测GPU设备
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ 检测到 {len(gpus)} 个GPU设备:")
        for i, gpu in enumerate(gpus):
            print(f"  - GPU {i}: {gpu.name}")
            # 检查内存增长设置
            try:
                memory_growth = tf.config.experimental.get_memory_growth(gpu)
                print(f"    内存动态增长: {'启用' if memory_growth else '禁用'}")
            except:
                print(f"    内存动态增长: 未知")
        
        # 测试GPU计算
        print("\n  测试GPU计算能力...")
        with tf.device('/GPU:0'):
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
            b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
            c = tf.matmul(a, b)
        print(f"  ✓ GPU计算测试通过")
        print(f"\n>>> TensorFlow 正在使用 GPU 加速 <<<")
    else:
        print("✗ 未检测到GPU设备")
        print("  TensorFlow将使用CPU运行")
        print("\n>>> TensorFlow 使用 CPU 模式 <<<")
        
    # 检查CUDA和cuDNN
    print(f"\nCUDA可用: {tf.test.is_built_with_cuda()}")
    if tf.test.is_built_with_cuda():
        print(f"GPU可用: {tf.test.is_gpu_available(cuda_only=False, min_cuda_compute_capability=None) if hasattr(tf.test, 'is_gpu_available') else '需要手动测试'}")
        
except ImportError:
    print("✗ TensorFlow未安装")
except Exception as e:
    print(f"✗ 检测失败: {e}")

# ============================================================
# 2. 检测PaddlePaddle GPU支持（PaddleOCR使用）
# ============================================================
print("\n" + "="*60)
print("[2] PaddlePaddle GPU检测")
print("-"*60)
try:
    import paddle
    print(f"✓ PaddlePaddle版本: {paddle.__version__}")
    
    # 检查CUDA是否可用
    if paddle.is_compiled_with_cuda():
        print("✓ PaddlePaddle编译时启用了CUDA支持")
        
        # 检查GPU数量
        gpu_count = paddle.device.cuda.device_count()
        if gpu_count > 0:
            print(f"✓ 检测到 {gpu_count} 个GPU设备")
            
            # 显示GPU信息
            for i in range(gpu_count):
                gpu_name = paddle.device.cuda.get_device_name(i)
                print(f"  - GPU {i}: {gpu_name}")
            
            # 测试GPU计算
            print("\n  测试GPU计算能力...")
            paddle.set_device('gpu:0')
            x = paddle.to_tensor([1.0, 2.0, 3.0])
            y = paddle.to_tensor([4.0, 5.0, 6.0])
            z = x + y
            print(f"  ✓ GPU计算测试通过")
            print(f"\n>>> PaddlePaddle 正在使用 GPU 加速 <<<")
        else:
            print("✗ 未检测到GPU设备")
            print("  PaddlePaddle将使用CPU运行")
            print("\n>>> PaddlePaddle 使用 CPU 模式 <<<")
    else:
        print("✗ PaddlePaddle未启用CUDA支持")
        print("  当前安装的是CPU版本")
        print("  安装GPU版本: pip install paddlepaddle-gpu")
        print("\n>>> PaddlePaddle 使用 CPU 模式 <<<")
        
except ImportError:
    print("✗ PaddlePaddle未安装")
except Exception as e:
    print(f"✗ 检测失败: {e}")

# ============================================================
# 3. 检测CUDA环境
# ============================================================
print("\n" + "="*60)
print("[3] CUDA环境检测")
print("-"*60)
import os
cuda_path = os.environ.get('CUDA_PATH') or os.environ.get('CUDA_HOME')
if cuda_path:
    print(f"✓ CUDA路径: {cuda_path}")
else:
    print("✗ CUDA环境变量未设置")

cudnn_path = os.environ.get('CUDNN_PATH')
if cudnn_path:
    print(f"✓ cuDNN路径: {cudnn_path}")
else:
    print("  cuDNN环境变量未设置（可能不需要）")

# ============================================================
# 4. 总结和建议
# ============================================================
print("\n" + "="*60)
print("总结")
print("="*60)

try:
    tf_has_gpu = len(tf.config.list_physical_devices('GPU')) > 0
except:
    tf_has_gpu = False

try:
    paddle_has_gpu = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
except:
    paddle_has_gpu = False

if tf_has_gpu and paddle_has_gpu:
    print("\n✓✓✓ 完美！两个框架都在使用GPU加速 ✓✓✓")
    print("\n您的OCR识别速度将会非常快！")
elif tf_has_gpu or paddle_has_gpu:
    print("\n⚠ 部分GPU加速启用")
    if tf_has_gpu:
        print("  - keras-ocr (TensorFlow): 使用GPU ✓")
    else:
        print("  - keras-ocr (TensorFlow): 使用CPU ✗")
    if paddle_has_gpu:
        print("  - PaddleOCR (PaddlePaddle): 使用GPU ✓")
    else:
        print("  - PaddleOCR (PaddlePaddle): 使用CPU ✗")
    print("\n建议安装对应的GPU版本以获得最佳性能。")
else:
    print("\n✗✗✗ 当前完全使用CPU模式 ✗✗✗")
    print("\nOCR识别会比较慢，建议：")
    print("1. 安装NVIDIA GPU驱动")
    print("2. 安装CUDA Toolkit (11.2+)")
    print("3. 安装cuDNN (8.1+)")
    print("4. 安装GPU版本的深度学习框架：")
    print("   pip install tensorflow-gpu")
    print("   pip install paddlepaddle-gpu")

print("\n" + "="*60)
