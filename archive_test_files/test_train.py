# ============================================================
# OCR模型训练与测试脚本
# ============================================================
"""
文件名：test_train.py
功能：训练和测试工程图纸OCR识别模型

主要功能
--------
1. 定义字符集：GD&T符号、尺寸标注字符
2. 训练检测器：使用合成数据训练文本检测模型
3. 训练识别器：使用合成数据训练文本识别模型
4. 测试模型：验证检测和识别效果

训练流程
--------
1. 字符集定义
   - GD&T几何公差符号（14种基础符号 + 8种特征控制框符号）
   - 尺寸标注字符（数字、字母、特殊符号）
   
2. 字体库准备
   - GD&T字体：专用工程字体（edocr2/tools/gdt_fonts/）
   - 尺寸字体：多种工程标注字体（edocr2/tools/dimension_fonts/）
   
3. 检测器训练
   - 输入：合成的包含文字的图像
   - 输出：能够定位文本区域的检测模型
   - 训练方法：使用CRAFT检测算法
   
4. 识别器训练
   - 输入：裁剪后的文本区域图像
   - 输出：能够识别文本内容的识别模型
   - 训练方法：使用CRNN识别算法

技术栈
------
- keras-ocr：基于Keras的OCR框架
- CRAFT：文本检测算法
- CRNN：文本识别算法
- 数据增强：合成训练数据生成

模型输出
--------
- 检测器模型：detector_*.keras
- 识别器模型：recognizer_*.keras
- 字符集文件：*.txt（保存alphabet）

使用场景
--------
- 训练新的OCR模型
- 微调现有模型
- 测试模型性能
- 验证字符集和字体库

注意事项
--------
- 训练需要GPU支持（推荐16GB+显存）
- 合成数据数量影响训练时间和效果
- epochs和batch_size需根据显存调整
- 训练时间取决于样本数量和硬件配置

作者：edocr2项目组
日期：2024
"""

# ============================================================
# 导入依赖库
# ============================================================
import string, os
from edocr2.tools import train_tools

# ============================================================
# 步骤1: 定义字符集和字体库
# ============================================================
#region ############# Alphabet and fonts definition #################

# ------------------------------------------------------------
# GD&T几何公差符号定义（14种基础符号）
# ------------------------------------------------------------
# ⏤ 直线度        ⏥ 平面度        ○ 圆度
# ⌭ 圆柱度        ⌒ 轮廓度        ⌓ 面轮廓度
# ⏊ 垂直度        ∠ 角度          ⫽ 平行度
# ⌯ 位置度        ⌖ 同心度        ◎ 对称度
# ↗ 倾斜度        ⌰ 圆跳动
GDT_symbols = '⏤⏥○⌭⌒⌓⏊∠⫽⌯⌖◎↗⌰'

# ------------------------------------------------------------
# FCF特征控制框修饰符号（8种）
# ------------------------------------------------------------
# Ⓔ 包络要求      Ⓕ 自由状态      Ⓛ 最小实体
# Ⓜ 最大实体      Ⓟ 投影公差带    Ⓢ 球面
# Ⓣ 切平面        Ⓤ 不等公差带
FCF_symbols = 'ⒺⒻⓁⓂⓅⓈⓉⓊ'

# ------------------------------------------------------------
# 额外符号（标注中常用的特殊字符）
# ------------------------------------------------------------
# 包含：括号、逗号、点、加减号、正负号、冒号、斜杠、度数、引号、直径、等号
Extra = '(),.+-±:/°"⌀='

# ------------------------------------------------------------
# 组合字符集
# ------------------------------------------------------------
# GD&T识别器字符集：数字 + 基础字母 + GD&T符号 + FCF符号
alphabet_gdts = string.digits + ',.⌀ABCDZ' + GDT_symbols + FCF_symbols

# 尺寸标注识别器字符集：数字 + 常用字母 + 特殊符号
# 常用字母说明：
#   - A, B, C, D: 视图标识
#   - R: 半径（Radius）
#   - M: 材料条件修饰符
#   - G, H: 公差等级
#   - h, m, n, t, d, x: 尺寸标注常用字母
alphabet_dimensions = string.digits + 'AaBCDRGHhMmnxZtd' + Extra

# ------------------------------------------------------------
# 加载GD&T字体库
# ------------------------------------------------------------
gdt_fonts=[]
for i in os.listdir('edocr2/tools/gdt_fonts'):
    gdt_fonts.append(os.path.join('edocr2/tools/gdt_fonts', i))

print(f'已加载 {len(gdt_fonts)} 个GD&T字体文件')

# ------------------------------------------------------------
# 加载尺寸标注字体库
# ------------------------------------------------------------
dimension_fonts = []
for i in os.listdir('edocr2/tools/dimension_fonts'):
    dimension_fonts.append(os.path.join('edocr2/tools/dimension_fonts', i))

print(f'已加载 {len(dimension_fonts)} 个尺寸标注字体文件')
#endregion

# ============================================================
# 步骤2: 训练和测试文本检测器（Detector）
# ============================================================
#region ############## Detector ##############################

# ------------------------------------------------------------
# 2.1 训练检测器
# ------------------------------------------------------------
# 功能：训练能够定位图像中文本区域的检测模型
# 算法：CRAFT（Character Region Awareness For Text detection）
#
# 参数说明：
# - alphabet_dimensions: 字符集（用于生成合成训练数据）
# - dimension_fonts: 字体库列表
# - samples=200: 每个epoch生成200个训练样本
# - epochs=1: 训练轮数（实际项目中建议50+）
# - batch_size=8: 批处理大小（根据显存调整）
# - basepath: 模型保存路径
#
# 返回值：
# - detect_basepath: 训练好的模型路径（不含.keras后缀）
#   格式：edocr2/models/detector_时_分
########## Training Detector ###############################
print('\n' + '='*60)
print('开始训练文本检测器...')
print('='*60)
detect_basepath = train_tools.train_synth_detector(
    alphabet_dimensions, 
    dimension_fonts, 
    samples=200,      # 训练样本数
    epochs=1,         # 训练轮数
    batch_size=8,     # 批处理大小
    basepath='edocr2/models'
)
print(f'检测器训练完成！模型保存在: {detect_basepath}.keras')


# ------------------------------------------------------------
# 2.2 测试检测器
# ------------------------------------------------------------
# 功能：验证检测器能否准确定位文本区域
#
# 测试流程：
# 1. 生成测试样本图像（保存到detect_samples/文件夹）
# 2. 加载训练好的检测器模型
# 3. 对测试图像进行文本检测
# 4. 可视化显示检测结果
######### Testing Detector #################################
print('\n' + '='*60)
print('测试文本检测器...')
print('='*60)

# 生成2个测试样本
train_tools.save_detect_samples(alphabet_dimensions, dimension_fonts, 2)
print('已生成测试样本图像到 detect_samples/ 文件夹')

# 加载检测器
from edocr2.keras_ocr.detection import Detector
#detect_basepath = 'edocr2/models/detector_8_58'  # 可以指定已训练的模型
detector = Detector()
detector.model.load_weights(detect_basepath + '.keras')
print(f'已加载检测器模型: {detect_basepath}.keras')

# 执行检测测试（show_img=True会显示检测结果图像）
train_tools.test_detect('detect_samples', detector, show_img=True)
print('检测器测试完成！')

#endregion

# ============================================================
# 步骤3: 训练和测试文本识别器（Recognizer）
# ============================================================
#region ############## Recognizer ############################

# ------------------------------------------------------------
# 3.1 训练识别器
# ------------------------------------------------------------
# 功能：训练能够识别文本内容的识别模型
# 算法：CRNN（Convolutional Recurrent Neural Network）
#
# 参数说明：
# - alphabet_gdts: 字符集（GD&T符号集）
# - gdt_fonts: 字体库列表
# - bias_char='.,': 增加逗号和点的采样频率（工程图中常见）
# - samples=25000: 训练样本总数（建议10万+）
# - epochs=3: 训练轮数（实际项目中建议20+）
# - batch_size=256: 批处理大小（根据显存调整）
# - string_length=(2,6): 生成字符串长度范围（2-6个字符）
# - basepath: 模型保存路径
#
# 返回值：
# - recog_basepath: 训练好的模型路径（不含.keras后缀）
#   格式：edocr2/models/recognizer_时_分
########## Training Recognizer #############################
print('\n' + '='*60)
print('开始训练文本识别器...')
print('='*60)
recog_basepath = train_tools.train_synth_recognizer(
    alphabet_gdts, 
    gdt_fonts, 
    bias_char='.,',      # 增加逗号和点的采样频率
    samples=25000,       # 训练样本数
    epochs=3,            # 训练轮数
    batch_size=256,      # 批处理大小
    basepath='edocr2/models', 
    string_length=(2,6)  # 字符串长度范围
)
print(f'识别器训练完成！模型保存在: {recog_basepath}.keras')

# ------------------------------------------------------------
# 3.2 测试识别器
# ------------------------------------------------------------
# 功能：验证识别器能否准确识别文本内容
#
# 测试流程：
# 1. 加载识别器（需要先创建Recognizer对象）
# 2. 生成测试样本图像（保存到recog_samples/文件夹）
# 3. 加载训练好的模型权重
# 4. 对测试图像进行文本识别
# 5. 输出识别结果和准确率
########## Testing Recognizer ##############################
print('\n' + '='*60)
print('测试文本识别器...')
print('='*60)

# 创建识别器对象（必须指定字符集）
from edocr2.keras_ocr.recognition import Recognizer
recognizer = Recognizer(alphabet=alphabet_gdts)

# 生成30个测试样本
train_tools.save_recog_samples(alphabet_gdts, gdt_fonts, 30, recognizer)
print('已生成测试样本图像到 recog_samples/ 文件夹')

# 加载模型权重
#recog_basepath = 'edocr2/models/recognizer_17_44'  # 可以指定已训练的模型
recognizer.model.load_weights(recog_basepath + '.keras')
print(f'已加载识别器模型: {recog_basepath}.keras')

# 执行识别测试
train_tools.test_recog('recog_samples', recognizer)
print('识别器测试完成！')

#endregion

# ============================================================
# 训练和测试完成
# ============================================================
print('\n' + '='*60)
print('所有训练和测试任务完成！')
print('='*60)
print(f'检测器模型: {detect_basepath}.keras')
print(f'识别器模型: {recog_basepath}.keras')
print('\n使用提示：')
print('1. 模型文件已保存到 edocr2/models/ 目录')
print('2. 字符集文件（.txt）与模型文件同名')
print('3. 在实际使用中加载模型即可进行OCR识别')
print('4. 如需提高精度，可增加样本数和训练轮数')
print('='*60)