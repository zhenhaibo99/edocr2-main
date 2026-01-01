"""
综合识别脚本：结合 keras-ocr 和 PaddleOCR
- keras-ocr: 专门识别工程尺寸标注和GD&T符号
- PaddleOCR: 识别中文、英文和倾斜文本
- 自动合并去重，输出最佳结果
"""
import os
os.environ['FLAGS_use_mkldnn'] = '0'
# 解决protobuf版本冲突: TensorFlow 2.20需要>=5.28, PaddlePaddle需要<=3.20.2
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

import pandas as pd
import numpy as np
from pathlib import Path
import cv2
from pdf2image import convert_from_path
import time

def run_keras_ocr(input_file):
    """运行 keras-ocr 识别"""
    print("\n" + "="*60)
    print("步骤 1/3: 运行 keras-ocr 识别")
    print("="*60)
    print("- 专门识别工程尺寸标注")
    print("- 识别 GD&T 符号")
    print("- 识别表格文本")
    
    # 检查是否已有输出文件
    if os.path.exists('output/table_results.csv'):
        print("\n[提示] 发现已有keras-ocr结果文件，跳过重新识别")
        print("  如需重新识别，请删除output目录")
        return
    
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, 'recognize_input.py'],
        cwd=os.getcwd(),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='ignore'
    )
    
    if result.returncode == 0:
        print("\n✓ keras-ocr 识别完成")
    else:
        print("\n✗ keras-ocr 识别失败:")
        print(result.stderr)

def run_paddleocr(input_file):
    """运行 PaddleOCR 识别"""
    print("\n" + "="*60)
    print("步骤 2/3: 运行 PaddleOCR 识别")
    print("="*60)
    print("- 识别中英文混合文本")
    print("- 识别倾斜/旋转文本")
    print("- 广泛字符集支持")
    
    # 检查是否已有输出文件
    if os.path.exists('output_paddleocr/paddleocr_result.csv'):
        print("\n[提示] 发现已有PaddleOCR结果文件，跳过重新识别")
        print("  如需重新识别，请删除output_paddleocr目录")
        return
    
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, 'recognize_paddleocr.py'],
        cwd=os.getcwd(),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='ignore'
    )
    
    if result.returncode == 0:
        print("\n✓ PaddleOCR 识别完成")
    else:
        print("\n✗ PaddleOCR 识别失败:")
        print(result.stderr)

def load_keras_results():
    """加载 keras-ocr 结果"""
    results = []
    
    files = {
        'dimension': 'output/dimension_results.csv',
        'table': 'output/table_results.csv',
        'symbol': 'output/symbol_results.csv'
    }
    
    for category, filepath in files.items():
        if os.path.exists(filepath):
            try:
                df = pd.read_csv(filepath, encoding='utf-8')
                
                # 统一字段名
                if 'text' in df.columns:
                    text_col = 'text'
                elif len(df.columns) > 0:
                    text_col = df.columns[0]
                else:
                    continue
                
                for _, row in df.iterrows():
                    results.append({
                        'text': str(row[text_col]),
                        'x': row.get('x', row.get('X坐标', 0)),
                        'y': row.get('y', row.get('Y坐标', 0)),
                        'confidence': 0.95,  # keras-ocr 默认置信度
                        'source': f'keras-{category}',
                        'angle': 0.0
                    })
            except Exception as e:
                print(f"警告: 读取 {filepath} 失败: {e}")
    
    return pd.DataFrame(results)

def load_paddleocr_results():
    """加载 PaddleOCR 结果"""
    filepath = 'output_paddleocr/paddleocr_result.csv'
    
    if not os.path.exists(filepath):
        return pd.DataFrame()
    
    try:
        df = pd.read_csv(filepath, encoding='utf-8-sig')
        
        results = []
        for _, row in df.iterrows():
            # 解析置信度
            conf_str = str(row['置信度'])
            confidence = float(conf_str) if conf_str.replace('.', '').isdigit() else 0.9
            
            # 解析角度
            angle_str = str(row['角度']).replace('°', '')
            angle = float(angle_str) if angle_str.replace('.', '').replace('-', '').isdigit() else 0.0
            
            results.append({
                'text': str(row['文本']),
                'x': row['X坐标'],
                'y': row['Y坐标'],
                'confidence': confidence,
                'source': 'paddleocr',
                'angle': angle
            })
        
        return pd.DataFrame(results)
    except Exception as e:
        print(f"警告: 读取 {filepath} 失败: {e}")
        return pd.DataFrame()

def is_chinese(text):
    """判断文本是否包含中文"""
    return any('\u4e00' <= c <= '\u9fff' for c in str(text))

def is_gdt_symbol(text):
    """判断是否为GD&T符号"""
    gdt_chars = set('⌀⏤⏥○⌭⌒⌓⏊∠⫽⌯⌖◎↗⌰ⒺⒻⓁⓂⓅⓈⓉⓊ')
    return any(c in gdt_chars for c in str(text))

def calculate_distance(x1, y1, x2, y2):
    """计算两点之间的距离"""
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)

def merge_results(keras_df, paddle_df, distance_threshold=50):
    """
    合并两种OCR结果
    
    策略：
    1. 中文文本：优先使用 PaddleOCR
    2. GD&T符号：优先使用 keras-ocr
    3. 相似位置的文本：选择置信度更高的
    4. 独特位置：都保留
    """
    print("\n" + "="*60)
    print("步骤 3/3: 合并识别结果")
    print("="*60)
    
    merged = []
    paddle_used = set()
    
    # 首先添加所有 keras 结果
    print("\n处理 keras-ocr 结果...")
    for idx, keras_row in keras_df.iterrows():
        keras_text = keras_row['text']
        keras_x = keras_row['x']
        keras_y = keras_row['y']
        keras_conf = keras_row['confidence']
        
        # 查找 PaddleOCR 中相似位置的文本
        best_match = None
        best_distance = float('inf')
        
        for p_idx, paddle_row in paddle_df.iterrows():
            if p_idx in paddle_used:
                continue
            
            distance = calculate_distance(
                keras_x, keras_y,
                paddle_row['x'], paddle_row['y']
            )
            
            if distance < distance_threshold and distance < best_distance:
                best_distance = distance
                best_match = (p_idx, paddle_row)
        
        # 决定使用哪个结果
        if best_match:
            p_idx, paddle_row = best_match
            paddle_used.add(p_idx)
            
            # GD&T 符号：优先 keras
            if is_gdt_symbol(keras_text):
                merged.append({
                    'text': keras_text,
                    'x': keras_x,
                    'y': keras_y,
                    'confidence': keras_conf,
                    'source': '✓ keras (GD&T)',
                    'angle': 0.0,
                    'note': 'GD&T符号，使用专用模型'
                })
            # 中文文本：优先 PaddleOCR
            elif is_chinese(paddle_row['text']):
                merged.append({
                    'text': paddle_row['text'],
                    'x': paddle_row['x'],
                    'y': paddle_row['y'],
                    'confidence': paddle_row['confidence'],
                    'source': '✓ PaddleOCR (中文)',
                    'angle': paddle_row['angle'],
                    'note': '中文文本，使用通用模型'
                })
            # 其他：选择置信度高的
            elif paddle_row['confidence'] > keras_conf + 0.05:
                merged.append({
                    'text': paddle_row['text'],
                    'x': paddle_row['x'],
                    'y': paddle_row['y'],
                    'confidence': paddle_row['confidence'],
                    'source': '✓ PaddleOCR (高置信度)',
                    'angle': paddle_row['angle'],
                    'note': f'置信度更高 ({paddle_row["confidence"]:.3f} vs {keras_conf:.3f})'
                })
            else:
                merged.append({
                    'text': keras_text,
                    'x': keras_x,
                    'y': keras_y,
                    'confidence': keras_conf,
                    'source': '✓ keras (工程标注)',
                    'angle': 0.0,
                    'note': '工程图纸专用模型'
                })
        else:
            # 没有匹配，保留 keras 结果
            merged.append({
                'text': keras_text,
                'x': keras_x,
                'y': keras_y,
                'confidence': keras_conf,
                'source': '✓ keras (独有)',
                'angle': 0.0,
                'note': 'keras独有识别'
            })
    
    # 添加 PaddleOCR 中未匹配的结果
    print("处理 PaddleOCR 独有结果...")
    for p_idx, paddle_row in paddle_df.iterrows():
        if p_idx not in paddle_used:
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
                'source': '✓ PaddleOCR (独有)',
                'angle': paddle_row['angle'],
                'note': reason
            })
    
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
