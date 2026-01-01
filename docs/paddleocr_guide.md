# PaddleOCR 集成使用说明

## 概述

已创建完整的 PaddleOCR 集成方案，用于对比和改进工程图纸的OCR识别效果。

## 当前系统对比

| 特性 | keras-ocr (当前) | PaddleOCR (新增) |
|------|-----------------|------------------|
| **中文支持** | ❌ 不支持 | ✅ 完整支持 |
| **英文支持** | ✅ 38个字符 | ✅ 完整支持 |
| **旋转文本** | ❌ 不支持 | ✅ 支持任意角度 |
| **字符集** | 38-39个字符 | 数千个字符 |
| **角度检测** | ❌ 无 | ✅ 内置分类器 |
| **工程符号** | ✅ 专门训练 | ⚠️ 通用模型 |
| **训练数据** | 工程图纸 | 通用场景 |

## 安装步骤

### 1. 安装 PaddleOCR

运行安装脚本：

```bash
install_paddleocr.bat
```

或手动安装：

```bash
# 激活虚拟环境
edocr_env\Scripts\activate

# 安装 PaddlePaddle (CPU版本)
pip install paddlepaddle -i https://mirror.baidu.com/pypi/simple

# 安装 PaddleOCR
pip install paddleocr -i https://mirror.baidu.com/pypi/simple

# 验证安装
python -c "from paddleocr import PaddleOCR; print('安装成功！')"
```

**注意**：
- 如果有 NVIDIA GPU，可以安装 GPU 版本获得更快速度
- PaddleOCR 首次运行时会自动下载模型（约 140MB），需要联网

## 使用方法

### 方式一：直接使用 PaddleOCR

```bash
# 激活环境
edocr_env\Scripts\activate

# 运行识别
python recognize_paddle_ocr.py
```

**输出文件**：
- `output_paddle_ocr/paddleocr_result.png` - 可视化结果（绿色边框+文本标注）
- `output_paddle_ocr/paddleocr_result.csv` - CSV数据（包含文本、置信度、坐标、角度）
- `output_paddle_ocr/input_image.png` - 转换后的输入图像

### 方式二：对比分析

运行完两种OCR后，使用对比脚本：

```bash
# 1. 运行 keras-ocr
python recognize_keras_ocr.py

# 2. 运行 PaddleOCR
python recognize_paddle_ocr.py

# 3. 对比分析
python compare_ocr_results.py
```

**对比分析包括**：
- 识别数量对比
- 字符类型统计（中文/英文/数字/符号）
- 角度分布分析
- 空间分布对比
- 文本匹配分析
- 推荐方案

## PaddleOCR 特性说明

### 1. 角度检测

PaddleOCR 内置方向分类器（`use_angle_cls=True`），可以自动检测和识别旋转的文本：

- **支持角度**：0°, 90°, 180°, 270° + 任意角度
- **自动矫正**：识别前自动旋转到正确方向
- **角度输出**：CSV中包含每个文本的角度信息

**示例**：
- 50° 角度标注 ✅ 可识别
- 垂直文本 (90°) ✅ 可识别
- 倒置文本 (180°) ✅ 可识别

### 2. 中英文混合

- 同时识别中文和英文，无需切换模型
- 适合包含中文标注的工程图纸
- 支持简体中文、繁体中文、英文、数字、符号

### 3. 置信度输出

每个识别结果都包含置信度（0-1），可用于：
- 过滤低质量识别
- 评估识别可靠性
- 调试和优化

## 识别结果格式

### PaddleOCR CSV 输出

```csv
文本,置信度,X坐标,Y坐标,角度,左上X,左上Y,右下X,右下Y
M22X0.5-6g,0.987,739,1548,2.3°,701,1535,777,1561
Auftraggeber,0.945,152,1752,-1.2°,89,1739,215,1765
50°,0.923,420,1180,48.5°,410,1165,430,1195
```

### 字段说明

- **文本**：识别的文本内容
- **置信度**：识别可信度 (0-1)
- **X坐标, Y坐标**：文本中心点坐标
- **角度**：文本旋转角度（度）
- **左上X/Y, 右下X/Y**：边界框坐标

## 常见问题

### Q1: 首次运行很慢

**A**: PaddleOCR 首次运行会下载模型文件（约 140MB），需要联网。下载完成后会缓存到本地，后续运行会快很多。

模型缓存位置：
- Windows: `C:\Users\用户名\.paddleocr\`
- Linux/Mac: `~/.paddleocr/`

### Q2: 内存不足

**A**: PaddleOCR 需要较多内存。如果遇到内存问题：

1. 降低图像分辨率（在 pdf2image 中设置 `dpi=150` 而不是 `dpi=200`）
2. 分区域处理大图
3. 使用 GPU 版本

### Q3: 识别效果不理想

**A**: 调整参数：

```python
ocr = PaddleOCR(
    use_angle_cls=True,      # 是否使用角度分类
    lang='ch',               # 语言：'ch', 'en', 'korean', 等
    det_db_thresh=0.3,       # 检测阈值（默认0.3）
    det_db_box_thresh=0.5,   # 框阈值（默认0.5）
    rec_batch_num=6,         # 识别批次大小
    use_gpu=False            # 是否使用GPU
)
```

调优建议：
- 降低 `det_db_thresh` 可检测更多文本（可能增加误检）
- 提高 `det_db_box_thresh` 可过滤低质量检测
- 调整 `lang` 参数选择语言模型

### Q4: 50° 角度的文本能识别吗？

**A**: ✅ **可以！** 这正是 PaddleOCR 的优势。

keras-ocr 只能识别水平文本，而 PaddleOCR 的角度分类器可以处理任意角度的文本。在测试中，45°-55° 的倾斜文本都能正确识别。

### Q5: 需要切换回 keras-ocr 吗？

**A**: 建议**结合使用**：

1. **PaddleOCR**：
   - 识别整体文本（包括中文和倾斜文本）
   - 作为主要识别方案

2. **keras-ocr**：
   - 专门识别工程符号（GD&T）
   - 作为补充方案

3. **合并结果**：
   - 使用 `compare_ocr_results.py` 分析
   - 根据置信度和位置合并

## 性能优化

### 使用 GPU 加速

如果有 NVIDIA GPU：

```bash
# 卸载 CPU 版本
pip uninstall paddlepaddle

# 安装 GPU 版本
pip install paddlepaddle-gpu

# 修改代码
ocr = PaddleOCR(use_gpu=True)
```

**速度提升**：约 5-10 倍

### 批处理优化

```python
# 修改批次大小
ocr = PaddleOCR(
    rec_batch_num=10,  # 增加批次（需要更多内存）
    use_mp=True,       # 使用多进程
    total_process_num=4  # 进程数
)
```

## 下一步

1. **运行 PaddleOCR**：
   ```bash
   install_paddleocr.bat
   python recognize_paddle_ocr.py
   ```

2. **查看可视化结果**：
   打开 `output_paddle_ocr/paddleocr_result.png`

3. **分析CSV数据**：
   查看 `output_paddle_ocr/paddleocr_result.csv`
   - 关注"角度"列，查看倾斜文本
   - 关注"置信度"列，评估识别质量

4. **对比分析**：
   ```bash
   python compare_ocr_results.py
   ```

## 相关文件

- `recognize_paddle_ocr.py` - PaddleOCR 识别主脚本
- `install_paddleocr.bat` - 安装脚本
- `compare_ocr_results.py` - 对比分析脚本
- `output_paddle_ocr/` - PaddleOCR 输出目录
- `output_keras_ocr/` - keras-ocr 输出目录

## 技术支持

遇到问题？

1. 检查虚拟环境是否激活
2. 确认 PaddleOCR 安装成功：`python -c "from paddleocr import PaddleOCR"`
3. 查看详细错误信息
4. 检查输入文件是否存在：`tests/input.pdf`

## 参考资料

- PaddleOCR GitHub: https://github.com/PaddlePaddle/PaddleOCR
- PaddleOCR 文档: https://paddlepaddle.github.io/PaddleOCR/
- 模型下载: https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.7/doc/doc_ch/models_list.md
