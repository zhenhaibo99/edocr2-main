# 测试和临时文件归档

本文件夹包含开发和测试过程中使用的临时脚本，这些文件**不被主要工作流使用**。

## 📦 文件说明

### 测试脚本
- **test_all.py** - 综合测试脚本，测试完整OCR流程
- **test_cv2.py** - OpenCV功能测试
- **test_drawing.py** - 图像绘制和分割测试
- **test_llm.py** - LLM集成测试（GPT/Qwen）
- **test_merge.py** - CSV合并和中文筛选测试
- **test_padding_fix.py** - CRAFT检测器padding修复测试
- **test_train.py** - 模型训练测试脚本

### 早期开发文件
- **ocr_it.py** - 早期OCR识别函数（已被新脚本替代）

### 输出文件
- **test_output.txt** - 测试输出结果

## 🚀 主工作流文件（位于上级目录）

**核心识别脚本：**
- `recognize_keras_ocr.py` - Keras-OCR识别（工程尺寸、GD&T符号）
- `recognize_paddle_ocr.py` - PaddleOCR识别（中英文、倾斜文本）
- `recognize_combined.py` - 综合识别（智能合并两种OCR结果）⭐

**辅助工具：**
- `config.py` - 全局配置文件
- `clear_cache.py` - 缓存清理工具
- `compare_ocr_results.py` - OCR结果对比分析
- `process_table_results.py` - 表格结果后处理

**独立功能模块：**
- `recognize_multiangle.py` - 多角度文本检测
- `recognize_rotated_ocr.py` - 旋转文本OCR识别

## ⚠️ 注意事项

1. **不要删除此文件夹**：这些文件可能包含有用的测试代码和示例
2. **仅供参考**：如需使用某些功能，请参考代码后整合到主流程中
3. **可能过时**：这些文件可能使用了旧的API或已弃用的方法

## 📝 使用建议

- 如需添加新测试，将文件放在此文件夹中
- 测试通过后，将功能整合到主脚本中
- 定期清理不再需要的测试文件

---

整理日期：2026-01-01
整理原因：隔离测试文件，保持项目根目录整洁
