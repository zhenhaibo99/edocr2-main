# CUDA库文件配置说明

## 当前状态
- ✓ GPU驱动已安装：CUDA 12.9 (Driver 576.57)
- ✓ PaddlePaddle GPU：正常工作
- ✗ TensorFlow GPU：需要CUDA 11.0-11.8的库文件

## 缺少的DLL文件
TensorFlow 2.10.1需要以下CUDA 11.x的DLL文件：
- cudart64_110.dll
- cublas64_11.dll
- cublasLt64_11.dll
- cufft64_10.dll
- curand64_10.dll
- cusolver64_11.dll
- cusparse64_11.dll
- cudnn64_8.dll

## 解决方案

### 方案1：安装CUDA 11.8 Toolkit（推荐）

1. 下载CUDA 11.8
   https://developer.nvidia.com/cuda-11-8-0-download-archive
   
2. 选择：Windows -> x86_64 -> 10 -> exe(local)

3. 安装时选择"自定义"，只安装：
   - CUDA Runtime Libraries
   - CUDA Development Libraries
   - 不需要安装驱动（已有CUDA 12.9驱动）

4. 安装完成后，DLL会自动添加到PATH

### 方案2：手动复制DLL文件

1. 从CUDA 11.8安装包中提取DLL
2. 复制到系统目录或虚拟环境的DLLs目录
3. 添加到PATH环境变量

### 方案3：使用CPU模式（当前方案）

如果不需要TensorFlow GPU加速：
- keras-ocr使用CPU（速度较慢但能用）
- PaddleOCR使用GPU（已启用，速度很快）
- 这样也能工作，只是keras-ocr会慢一些

## 建议

### 如果您经常使用OCR：
推荐安装CUDA 11.8，获得完整GPU加速

### 如果只是偶尔使用：
当前配置已经足够：
- PaddleOCR (GPU) 处理中文和倾斜文本
- keras-ocr (CPU) 处理工程符号
- 大部分性能瓶颈在PaddleOCR，它已经用GPU了

## 下一步操作

如果选择完整GPU加速：
```powershell
# 下载并安装CUDA 11.8
# https://developer.nvidia.com/cuda-11-8-0-download-archive

# 安装后验证
python check_gpu.py
```

如果保持当前配置：
```powershell
# 修改PaddleOCR配置启用GPU
# 编辑 recognize_paddle_ocr.py
# 将 use_gpu=False 改为 use_gpu=True
```
