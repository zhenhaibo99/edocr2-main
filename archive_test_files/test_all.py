"""
完整OCR识别系统测试脚本
============================

本脚本用于全面测试edocr2 OCR识别系统的性能，包括检测准确率、识别准确率等多项指标。

核心功能
--------
1. 批量处理测试图纸集
2. 自动加载标注数据（JSON格式）
3. 执行完整OCR流程（分割→表格→GD&T→尺寸）
4. 计算详细的性能指标（精确率、召回率、IoU、字符准确率、CER）
5. 生成可视化对比图像

测试数据格式
-----------
需要准备的文件：
- 图纸文件：tests/test_samples/*.jpg 或 *.png
- 标注文件：tests/test_samples/*.json（LabelMe格式）
- 自动生成：tests/test_samples/*.csv（脚本自动转换）

JSON标注格式（LabelMe）：
```json
{
  "shapes": [
    {
      "label": "100",
      "points": [[x1,y1], [x2,y2], [x3,y3], [x4,y4]],
      "shape_type": "polygon"
    }
  ]
}
```

性能指标说明
-----------
**检测指标：**
- Precision（精确率）：检测到的尺寸中，正确的比例
- Recall（召回率）：实际尺寸中，被检测到的比例
- IoU（交并比）：检测框与标注框的重叠度

**识别指标：**
- Character Recall（字符召回率）：识别正确的字符占总字符的比例
- CER（字符错误率）：需要修改的字符数占总字符的比例

**平均方式：**
- Micro Average：每张图纸单独计算，然后平均
- Macro Average：汇总所有检测结果，统一计算

输出示例
--------
```
Micro Average Results
Precision: 95.3 %
Recall: 92.7 %
IoU: 87.5 %
Character Recall: 94.2 %
CER: 5.8 %

Macro Average Results
Precision: 96.1 %
Recall: 93.4 %
IoU: 88.2 %
Character Recall: 95.1 %
CER: 4.9 %

Average time: 2.345 s
```

使用场景
--------
- 评估OCR系统整体性能
- 对比不同模型版本的效果
- 验证新数据集的识别准确率
- 生成性能报告

注意事项
--------
- 需要准备带标注的测试数据集
- 首次运行会将JSON转换为CSV（自动执行）
- 需要GPU加速（自动配置显存增长）
- 测试数据应该包含各种难度的图纸

作者：测试开发
状态：测试归档
日期：2024年前
"""

import json, os, glob, cv2, time, csv, math
import numpy as np
from edocr2 import tools
from pdf2image import convert_from_path

# ============================================================
# 辅助函数1：处理JSON标注文件
# ============================================================
def process_json_labels(folder_path):
    """
    将LabelMe格式的JSON标注文件转换为CSV格式
    
    功能描述
    --------
    LabelMe是常用的图像标注工具，输出JSON格式。
    本函数将JSON中的多边形/矩形标注转换为统一的CSV格式。
    
    转换规则
    --------
    - 矩形（rectangle）：自动补全4个顶点坐标
    - 多边形（polygon）：按顺时针排序顶点
    - 输出格式：x1,y1,x2,y2,x3,y3,x4,y4,label
    
    参数
    ----
    folder_path : str
        包含JSON标注文件的文件夹路径
    
    输出
    ----
    为每个.json文件生成同名的.csv文件
    例如：drawing1.json → drawing1.csv
    """
    
    def order_points_clockwise(points):
        """
        将多边形顶点按顺时针方向排序
        
        算法步骤
        --------
        1. 找到最左下角的点作为起始点
        2. 计算其他点相对起始点的角度
        3. 按角度从小到大排序（顺时针）
        4. 返回排序后的顶点列表
        
        参数
        ----
        points : list
            顶点坐标列表 [[x1,y1], [x2,y2], ...]
        
        返回
        ----
        ordered_points : list
            顺时针排序的顶点列表
        """
        # 找到最左下角的点（x最小，若相等则y最小）
        start_point = min(points, key=lambda p: (p[0], p[1]))

        # 计算多边形的质心（用于角度计算的参考点）
        centroid_x = sum(p[0] for p in points) / len(points)
        centroid_y = sum(p[1] for p in points) / len(points)

        # 计算每个点相对起始点的角度
        def angle_from_start(point):
            # 使用atan2计算角度（返回值范围：-π到π）
            return math.atan2(point[1] - start_point[1], point[0] - start_point[0])

        # 按角度排序（排除起始点本身）
        sorted_points = sorted((p for p in points if p != start_point), key=angle_from_start)

        # 构造最终的顺时针顶点列表（起始点在前）
        ordered_points = [start_point] + sorted_points

        return ordered_points

    def convert_json_to_coordinates(json_data):
        """
        将JSON标注数据转换为坐标列表
        
        处理两种标注类型
        ----------------
        1. 矩形（rectangle）：只有2个点（左上、右下）
           → 自动补全4个顶点
        
        2. 多边形（polygon）：有4个或更多点
           → 按顺时针排序顶点
        
        参数
        ----
        json_data : dict
            LabelMe JSON标注数据
        
        返回
        ----
        converted_data : list
            每行格式：[x1,y1,x2,y2,x3,y3,x4,y4,label]
        """
        converted_data = []

        # 遍历所有标注形状
        for shape in json_data['shapes']:
            if shape['shape_type'] == 'rectangle':
                # 处理矩形标注
                label = shape['label']
                # 提取左上角和右下角坐标
                (x1, y1), (x2, y2) = shape['points']
                
                # 计算右上角和左下角坐标
                x3, y3 = x2, y1  # 右上角
                x4, y4 = x1, y2  # 左下角

                # 格式：左上、右上、右下、左下、标签
                converted_data.append([x1, y1, x3, y3, x2, y2, x4, y4, label])
                
            elif shape['shape_type'] == 'polygon':
                # 处理多边形标注
                label = shape['label']
                # 提取所有顶点
                points = shape['points']
                # 按顺时针方向排序
                ordered_points = order_points_clockwise(points)

                # 展平坐标列表并添加标签
                # [[x1,y1], [x2,y2], ...] → [x1,y1,x2,y2,...,label]
                flattened_points = [coord for point in ordered_points for coord in point]
                converted_data.append(flattened_points + [label])

        return converted_data

    # 查找文件夹中的所有JSON文件
    json_files = glob.glob(os.path.join(folder_path, '*.json'))

    # 逐个处理JSON文件
    for file in json_files:
        # 读取JSON文件
        with open(file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
            converted_data = convert_json_to_coordinates(json_data)
        
        # 生成输出CSV文件名（与JSON同名）
        output_csv_file = os.path.splitext(file)[0] + '.csv'

        # 写入CSV文件
        with open(output_csv_file, 'w', newline='', encoding='utf-8') as csvfile:
            csvwriter = csv.writer(csvfile)
            # 写入每一行转换后的数据
            for item in converted_data:
                # 将浮点坐标转换为整数
                item_int = [int(x) if isinstance(x, float) else x for x in item]
                csvwriter.writerow(item_int)


# ============================================================
# 辅助函数2：计算性能指标
# ============================================================
def compute_metrics(filename, predictions, mask_img, iou_thres=0.2):
    """
    计算OCR识别的详细性能指标
    
    功能描述
    --------
    将OCR识别结果与人工标注的真实值（Ground Truth）进行对比，
    计算检测准确率、识别准确率等多项指标。
    
    评估流程
    --------
    1. 加载CSV格式的Ground Truth标注
    2. 匹配预测框与标注框（基于IoU）
    3. 统计检测准确率（是否检测到）
    4. 统计识别准确率（识别内容是否正确）
    5. 在图像上绘制Ground Truth边框（绿色）
    
    参数
    ----
    filename : str
        Ground Truth CSV文件路径
        格式：x1,y1,x2,y2,x3,y3,x4,y4,label
    predictions : list
        OCR预测结果列表
        格式：[(text, box_coordinates), ...]
    mask_img : ndarray
        可视化图像（将在上面绘制标注框）
    iou_thres : float, default=0.2
        IoU阈值，超过此值视为检测成功
    
    返回值
    ------
    dim_metrics : dict
        检测指标
        - precision: 精确率（检测到的中有多少是正确的）
        - recall: 召回率（实际有的中有多少被检测到）
        - IoU: 平均交并比
    recog_metrics : dict
        识别指标
        - char_recall: 字符召回率
        - CER: 字符错误率
    mask_img : ndarray
        绘制了Ground Truth的可视化图像
    m_t : list
        详细统计数据（用于macro average计算）
    """
    # 初始化统计变量
    correct_detections = 0        # 正确检测的数量
    detection_iou_scores = []     # 所有正确检测的IoU分数
    total_chars, correct_chars = 0, 0  # 字符总数和正确字符数
    cum_gt, cum_pred = '', ''     # 累积的ground truth和预测文本（用于CER计算）

    # ------------------------------------------------------------
    # 1. 加载Ground Truth标注
    # ------------------------------------------------------------
    with open(filename, newline='') as csvfile:
        ground_truth = []
        csvreader = csv.reader(csvfile)
        for row in csvreader:
            # 转换为(标签, 4个顶点坐标)的格式
            ground_truth.append((row[8], np.array([[row[0], row[1]], [row[2], row[3]], [row[4], row[5]], [row[6], row[7]]])))

    # ------------------------------------------------------------
    # 2. 匹配预测框与标注框
    # ------------------------------------------------------------
    for gt in ground_truth:
        best_pred = None  # 与当前GT最匹配的预测结果
        best_iou = 0      # 最高的IoU分数
        
        # 遍历所有预测结果，找到IoU最高的
        for pred in predictions:
            iou = tools.train_tools.calculate_iou(pred[1], gt[1])
            if iou > best_iou:
                best_iou = iou
                best_pred = pred
        
        # 判断是否检测成功（IoU超过阈值）
        if best_iou >= iou_thres: 
            # 排除"其他信息"类别（只统计尺寸标注）
            if gt[0] != 'other_info' and best_pred[0] != 'other_info':
                # ------------------------------------------------------------
                # 检测指标：统计成功检测的数量和IoU
                # ------------------------------------------------------------
                correct_detections += 1
                detection_iou_scores.append(best_iou)
                
                # ------------------------------------------------------------
                # 识别指标：统计字符级别的准确率
                # ------------------------------------------------------------
                label = gt[0]        # Ground Truth文本
                recog = best_pred[0] # 预测文本
                cum_gt += label      # 累积GT文本（用于CER）
                cum_pred += recog    # 累积预测文本（用于CER）
                
                # 计算正确识别的字符数
                correct_char = tools.train_tools.compare_characters(label, recog)
                total_chars += len(label)
                correct_chars += correct_char

    # ------------------------------------------------------------
    # 3. 计算检测指标
    # ------------------------------------------------------------
    # 过滤出尺寸标注（排除"其他信息"）
    gt_dim = [gt for gt in ground_truth if gt[0] != 'other_info']
    predictions_dim = [pr for pr in predictions if pr[0] != 'other_info']
    
    # 精确率 = 正确检测数 / 预测总数
    precision = correct_detections / len(predictions_dim) if len(predictions_dim) > 0 else 0
    # 召回率 = 正确检测数 / 标注总数
    recall = correct_detections / len(gt_dim) if len(gt_dim) > 0 else 0
    # 平均IoU
    average_iou = np.mean(detection_iou_scores) if detection_iou_scores else 0
    
    dim_metrics = {
        'precision': precision, 
        'recall': recall, 
        'IoU': average_iou
    }
    
    # ------------------------------------------------------------
    # 4. 计算识别指标
    # ------------------------------------------------------------
    # 字符召回率 = 正确字符数 / 总字符数
    char_recall = (correct_chars / total_chars) * 100 if total_chars > 0 else 0
    # CER（字符错误率）= 编辑距离 / 总字符数
    cer = tools.train_tools.get_cer(cum_pred, cum_gt)
    
    recog_metrics = {
        'char_recall': char_recall, 
        'CER': cer
    }
    
    # ------------------------------------------------------------
    # 5. 在图像上绘制Ground Truth边框（绿色）
    # ------------------------------------------------------------
    for gt in ground_truth:
        box = gt[1]
        pts = np.array([(box[0]), (box[1]), (box[2]), (box[3])]).astype(np.int64)
        mask_img = cv2.polylines(mask_img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
    
    # 返回详细统计数据（用于macro average计算）
    return dim_metrics, recog_metrics, mask_img, [
        correct_detections,      # 0: 正确检测数
        len(predictions_dim),    # 1: 预测总数
        len(gt_dim),             # 2: 标注总数
        detection_iou_scores,    # 3: IoU分数列表
        correct_chars,           # 4: 正确字符数
        total_chars,             # 5: 总字符数
        cum_pred,                # 6: 累积预测文本
        cum_gt                   # 7: 累积GT文本
    ]


# ============================================================
# 主程序：批量测试OCR识别性能
# ============================================================

# 测试数据路径
folder_path = 'tests/test_samples/'

# 转换JSON标注为CSV格式（如果尚未转换）
process_json_labels(folder_path)

# Tesseract识别语言
language = 'eng'

# ============================================================
# 步骤1: 加载OCR识别模型
# ============================================================
#region Set Session ##############################
start_time = time.time()

# 导入TensorFlow和keras-ocr模块
import tensorflow as tf
from edocr2.keras_ocr.recognition import Recognizer
from edocr2.keras_ocr.detection import Detector

# ------------------------------------------------------------
# GPU配置：启用显存动态增长
# ------------------------------------------------------------
# 避免TensorFlow一次性占用所有显存
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# ------------------------------------------------------------
# 加载识别模型
# ------------------------------------------------------------
# GD&T几何公差符号识别模型
gdt_model = 'edocr2/models/recognizer_gdts.keras'
# 尺寸标注识别模型
dim_model = 'edocr2/models/recognizer_dimensions_2.keras'
# 文字检测器模型（可选自定义）
detector_model = None  # 'edocr2/models/detector_12_46.keras'

# 加载GD&T识别器
recognizer_gdt = Recognizer(alphabet=tools.ocr_pipelines.read_alphabet(gdt_model))
recognizer_gdt.model.load_weights(gdt_model)

# 加载尺寸识别器
alphabet_dim = tools.ocr_pipelines.read_alphabet(dim_model)
recognizer_dim = Recognizer(alphabet=alphabet_dim)
recognizer_dim.model.load_weights(dim_model)

# 加载文字检测器
detector = Detector()
if detector_model:
    detector.model.load_weights(detector_model)

end_time = time.time()   
print(f"\033[1;33m模型加载耗时: {end_time - start_time:.6f} 秒\033[0m")
#endregion

# ============================================================
# 步骤2: 初始化统计变量
# ============================================================
# 用于计算Micro Average（每张图纸单独计算，然后平均）
precision = []      # 精确率列表
recall = []         # 召回率列表
iou = []            # IoU列表
char_recall = []    # 字符召回率列表
cer = []            # CER列表
metrics_tools = []  # 详细统计数据（用于Macro Average）
times = []          # 处理时间列表

# ============================================================
# 步骤3: 逐个处理测试图纸
# ============================================================
for file in os.listdir(folder_path):
    # 只处理图像和PDF文件
    if file.endswith('.pdf') or file.endswith('.png') or file.endswith('.jpg') or file.endswith('.tif') or file.endswith('.tiff'):
        #region Process file ######################################
        start_time = time.time()
        base_name = os.path.splitext(file)[0]
        print(f"\033[1;33m正在处理: {file}\033[0m")

        # ------------------------------------------------------------
        # 3.1 检查是否存在标注文件（CSV）
        # ------------------------------------------------------------
        if os.path.exists(os.path.join(folder_path, base_name + '.csv')):
            # ------------------------------------------------------------
            # 3.2 加载图像
            # ------------------------------------------------------------
            img = tools.ocr_pipelines.load_image(folder_path+file)
            
            # ------------------------------------------------------------
            # 3.3 图层分割：分离尺寸标注、文字、图形等
            # ------------------------------------------------------------
            img_2, layers, mask_img, masks = tools.layer_segm.segment_drawing(img)

            # ------------------------------------------------------------
            # 3.4 OCR识别：使用keras-ocr双模型识别
            # ------------------------------------------------------------
            # detector: 检测文本区域
            # recognizer_dim: 识别尺寸标注（数字、公差等）
            # recognizer_gdt: 识别GD&T符号（几何公差）
            # overlap_threshold: 重叠框过滤阈值
            # bbox_distance_threshold: 近距离框合并阈值
            predictions, mask_img = tools.ocr_pipelines.recognize_keras(
                img_2, detector, recognizer_dim, recognizer_gdt, 
                mask_img, masks, 
                overlap_threshold=0.4, 
                bbox_distance_threshold=50
            )
            
            # ------------------------------------------------------------
            # 3.5 计算性能指标：与Ground Truth对比
            # ------------------------------------------------------------
            dim_metrics, recog_metrics, mask_img, m_t = compute_metrics(
                os.path.join(folder_path, base_name + '.csv'), 
                predictions, 
                mask_img
            )

            # ------------------------------------------------------------
            # 3.6 记录指标到列表（用于Micro Average）
            # ------------------------------------------------------------
            precision.append(dim_metrics['precision'])
            recall.append(dim_metrics['recall'])
            iou.append(dim_metrics['IoU'])
            char_recall.append(recog_metrics['char_recall'])
            cer.append(recog_metrics['CER'])
            metrics_tools.append(m_t)  # 详细统计数据

            # ------------------------------------------------------------
            # 3.7 输出处理时间
            # ------------------------------------------------------------
            end_time = time.time()
            time_passed = end_time-start_time
            times.append(time_passed)
            print(f"\033[1;33m处理耗时: {time_passed:.6f} 秒\033[0m")

            # ------------------------------------------------------------
            # 3.8 保存结果
            # ------------------------------------------------------------
            # 保存识别结果为CSV（与Ground Truth格式相同）
            tools.ocr_pipelines.export_results(predictions, folder_path + base_name + '.csv')
            # 保存可视化图像（绿色=GT，其他颜色=预测）
            Image.fromarray(mask_img).save(folder_path+base_name+'_results.png')
        #endregion   

# ============================================================
# 步骤4: 输出Micro Average（每张图单独计算，然后平均）
# ============================================================
print('==============================================================')
print('                     MICRO AVERAGE                            ')
print(f'检测指标 - 精确率: {np.mean(precision):.3f}, 召回率: {np.mean(recall):.3f}, IoU: {np.mean(iou):.3f}')
print(f'识别指标 - 字符召回率: {np.mean(char_recall):.2f}%, CER: {np.mean(cer):.3f}')
print(f'处理时间 - 平均: {np.mean(times):.3f}秒, 标准差: {np.std(times):.3f}秒')
print('==============================================================')

# ============================================================
# 步骤5: 计算Macro Average（所有图纸合并统计，然后计算）
# ============================================================
# Macro Average：把所有测试图纸的统计数据合并，作为一个整体计算指标
# 这样可以避免图纸间样本数量不均衡的影响

# 合并所有图纸的检测统计数据
detection_metric_tools = [
    sum([m[0] for m in metrics_tools]),  # 总正确检测数
    sum([m[1] for m in metrics_tools]),  # 总预测数
    sum([m[2] for m in metrics_tools]),  # 总标注数
    [iou for metric in metrics_tools for iou in metric[3]]  # 所有IoU分数
]

# 合并所有图纸的识别统计数据
recognition_metric_tools = [
    sum([m[4] for m in metrics_tools]),  # 总正确字符数
    sum([m[5] for m in metrics_tools]),  # 总字符数
    ''.join([m[6] for m in metrics_tools]),  # 所有预测文本
    ''.join([m[7] for m in metrics_tools])   # 所有GT文本
]

# 计算Macro Average指标
precision = detection_metric_tools[0] / detection_metric_tools[1] if detection_metric_tools[1] > 0 else 0
recall = detection_metric_tools[0] / detection_metric_tools[2] if detection_metric_tools[2] > 0 else 0
iou = np.mean(detection_metric_tools[3])
char_recall = (recognition_metric_tools[0] / recognition_metric_tools[1]) * 100 if recognition_metric_tools[1] > 0 else 0
cer = tools.train_tools.get_cer(recognition_metric_tools[2], recognition_metric_tools[3])

# ============================================================
# 步骤6: 输出Macro Average
# ============================================================
print('                      MACRO AVERAGE                           ')
print(f'检测指标 - 精确率: {precision:.3f}, 召回率: {recall:.3f}, IoU: {iou:.3f}')
print(f'识别指标 - 字符召回率: {char_recall:.2f}%, CER: {cer:.3f}')
print('==============================================================')
print('测试完成！')

# ============================================================
# 说明：Micro Average vs Macro Average
# ============================================================
# Micro Average:
# - 每张图纸单独计算指标，然后求平均
# - 适合评估整体表现的稳定性
# - 对图纸间差异敏感
#
# Macro Average:
# - 所有图纸的数据合并后，作为一个整体计算指标
# - 适合评估总体性能（忽略图纸间样本量差异）
# - 更接近实际应用的整体效果
# ============================================================
