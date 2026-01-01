"""
对比 keras-ocr 和 PaddleOCR 的识别结果
"""
import pandas as pd
import os
import numpy as np
from collections import Counter

def load_results():
    """加载两种OCR的结果"""
    results = {}
    
    # 加载 keras-ocr 结果
    keras_files = {
        '尺寸标注': 'output_keras_ocr/dimension_results.csv',
        '表格文本': 'output_keras_ocr/table_results_processed.csv',
        'GD&T符号': 'output_keras_ocr/symbol_results.csv'
    }
    
    keras_data = []
    for category, file_path in keras_files.items():
        if os.path.exists(file_path):
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
                if category == '表格文本':
                    # 使用处理后的中文数据
                    for _, row in df.iterrows():
                        keras_data.append({
                            '类别': category,
                            '文本': row.get('原始文本', row.get('text', '')),
                            'X坐标': row.get('X坐标', row.get('x', 0)),
                            'Y坐标': row.get('Y坐标', row.get('y', 0))
                        })
                else:
                    # 其他文件
                    text_col = 'text' if 'text' in df.columns else df.columns[0]
                    for _, row in df.iterrows():
                        keras_data.append({
                            '类别': category,
                            '文本': row[text_col],
                            'X坐标': row.get('x', 0),
                            'Y坐标': row.get('y', 0)
                        })
            except Exception as e:
                print(f"读取 {file_path} 失败: {e}")
    
    results['keras-ocr'] = pd.DataFrame(keras_data)
    
    # 加载 PaddleOCR 结果
    paddle_file = 'output_paddle_ocr/paddleocr_result.csv'
    if os.path.exists(paddle_file):
        results['PaddleOCR'] = pd.read_csv(paddle_file, encoding='utf-8-sig')
    else:
        results['PaddleOCR'] = pd.DataFrame()
    
    return results

def analyze_character_types(text):
    """分析文本中的字符类型"""
    stats = {
        '中文': 0,
        '英文': 0,
        '数字': 0,
        '符号': 0
    }
    
    for char in text:
        if '\u4e00' <= char <= '\u9fff':
            stats['中文'] += 1
        elif char.isalpha():
            stats['英文'] += 1
        elif char.isdigit():
            stats['数字'] += 1
        else:
            stats['符号'] += 1
    
    return stats

def compare_results(results):
    """对比分析结果"""
    print("=" * 80)
    print("keras-ocr vs PaddleOCR 对比分析")
    print("=" * 80)
    print()
    
    # 1. 基本统计
    print("【1. 识别数量对比】")
    print("-" * 80)
    keras_df = results['keras-ocr']
    paddle_df = results['PaddleOCR']
    
    print(f"keras-ocr:  共识别 {len(keras_df)} 个文本区域")
    if not keras_df.empty:
        print(f"  - 尺寸标注: {len(keras_df[keras_df['类别'] == '尺寸标注'])}")
        print(f"  - 表格文本: {len(keras_df[keras_df['类别'] == '表格文本'])}")
        print(f"  - GD&T符号: {len(keras_df[keras_df['类别'] == 'GD&T符号'])}")
    
    print(f"\nPaddleOCR:  共识别 {len(paddle_df)} 个文本区域")
    
    # 2. 字符类型统计
    print("\n【2. 字符类型统计】")
    print("-" * 80)
    
    for name, df in [('keras-ocr', keras_df), ('PaddleOCR', paddle_df)]:
        if df.empty:
            print(f"{name}: 无数据")
            continue
        
        total_stats = Counter()
        has_chinese_count = 0
        
        text_col = '文本' if '文本' in df.columns else 'text'
        for text in df[text_col]:
            if pd.isna(text):
                continue
            text = str(text)
            stats = analyze_character_types(text)
            total_stats.update(stats)
            if stats['中文'] > 0:
                has_chinese_count += 1
        
        print(f"\n{name}:")
        print(f"  总字符数: {sum(total_stats.values())}")
        print(f"  - 中文字符: {total_stats['中文']} ({total_stats['中文']/sum(total_stats.values())*100:.1f}%)")
        print(f"  - 英文字符: {total_stats['英文']} ({total_stats['英文']/sum(total_stats.values())*100:.1f}%)")
        print(f"  - 数字字符: {total_stats['数字']} ({total_stats['数字']/sum(total_stats.values())*100:.1f}%)")
        print(f"  - 符号字符: {total_stats['符号']} ({total_stats['符号']/sum(total_stats.values())*100:.1f}%)")
        print(f"  包含中文的文本: {has_chinese_count} 个")
    
    # 3. 角度分析（仅PaddleOCR）
    if not paddle_df.empty and '角度' in paddle_df.columns:
        print("\n【3. 文本角度分析（PaddleOCR）】")
        print("-" * 80)
        
        angles = []
        for angle_str in paddle_df['角度']:
            if pd.isna(angle_str):
                continue
            angle = float(str(angle_str).replace('°', ''))
            # 归一化到 -90 到 90
            while angle > 90:
                angle -= 180
            while angle < -90:
                angle += 180
            angles.append(angle)
        
        horizontal = sum(1 for a in angles if -10 <= a <= 10)
        vertical = sum(1 for a in angles if 80 <= abs(a) <= 90)
        tilted_mild = sum(1 for a in angles if 10 < abs(a) < 45)
        tilted_steep = sum(1 for a in angles if 45 <= abs(a) < 80)
        
        print(f"  水平文本 (±10°): {horizontal} ({horizontal/len(angles)*100:.1f}%)")
        print(f"  垂直文本 (80-90°): {vertical} ({vertical/len(angles)*100:.1f}%)")
        print(f"  轻微倾斜 (10-45°): {tilted_mild} ({tilted_mild/len(angles)*100:.1f}%)")
        print(f"  严重倾斜 (45-80°): {tilted_steep} ({tilted_steep/len(angles)*100:.1f}%)")
        print(f"\n  注: keras-ocr 不支持角度检测")
    
    # 4. 空间分布对比
    print("\n【4. 空间分布对比】")
    print("-" * 80)
    
    for name, df in [('keras-ocr', keras_df), ('PaddleOCR', paddle_df)]:
        if df.empty:
            continue
        
        x_col = 'X坐标' if 'X坐标' in df.columns else 'x'
        y_col = 'Y坐标' if 'Y坐标' in df.columns else 'y'
        
        x_coords = df[x_col].dropna()
        y_coords = df[y_col].dropna()
        
        if len(x_coords) > 0:
            print(f"\n{name}:")
            print(f"  X范围: {x_coords.min():.0f} - {x_coords.max():.0f}")
            print(f"  Y范围: {y_coords.min():.0f} - {y_coords.max():.0f}")
            print(f"  覆盖面积: {(x_coords.max()-x_coords.min()) * (y_coords.max()-y_coords.min()):.0f} 像素²")
    
    # 5. 重叠分析（简单的基于位置的对比）
    print("\n【5. 文本匹配分析】")
    print("-" * 80)
    
    if not keras_df.empty and not paddle_df.empty:
        # 找出在相似位置的文本
        matching_texts = []
        
        keras_x = 'X坐标' if 'X坐标' in keras_df.columns else 'x'
        keras_y = 'Y坐标' if 'Y坐标' in keras_df.columns else 'y'
        keras_text = '文本' if '文本' in keras_df.columns else 'text'
        
        paddle_x = 'X坐标'
        paddle_y = 'Y坐标'
        paddle_text = '文本'
        
        # 简单的距离阈值匹配
        threshold = 50  # 像素
        
        for _, k_row in keras_df.iterrows():
            k_x, k_y = k_row[keras_x], k_row[keras_y]
            k_txt = str(k_row[keras_text])
            
            for _, p_row in paddle_df.iterrows():
                p_x, p_y = p_row[paddle_x], p_row[paddle_y]
                p_txt = str(p_row[paddle_text])
                
                # 计算距离
                dist = np.sqrt((k_x - p_x)**2 + (k_y - p_y)**2)
                
                if dist < threshold:
                    matching_texts.append({
                        'keras文本': k_txt,
                        'Paddle文本': p_txt,
                        '距离': f"{dist:.1f}",
                        '位置': f"({k_x:.0f},{k_y:.0f})"
                    })
        
        print(f"  在相似位置（{threshold}像素内）找到 {len(matching_texts)} 个匹配")
        
        if len(matching_texts) > 0:
            print(f"\n  示例匹配（前5个）:")
            for i, match in enumerate(matching_texts[:5]):
                print(f"    {i+1}. 位置{match['位置']}")
                print(f"       keras:  {match['keras文本']}")
                print(f"       Paddle: {match['Paddle文本']}")
    
    # 6. 结论和建议
    print("\n" + "=" * 80)
    print("【结论和建议】")
    print("=" * 80)
    
    print("\nkeras-ocr 特点:")
    print("  ✓ 专门训练用于工程图纸尺寸标注")
    print("  ✓ 对特定字符集识别精度高")
    print("  ✗ 不支持中文识别")
    print("  ✗ 不支持旋转文本")
    print("  ✗ 字符集有限（38-39个字符）")
    
    print("\nPaddleOCR 特点:")
    print("  ✓ 支持中英文混合识别")
    print("  ✓ 内置角度检测，支持任意角度旋转文本")
    print("  ✓ 字符集覆盖更广")
    if not paddle_df.empty:
        tilted = sum(1 for a in angles if abs(a) > 10)
        print(f"  ✓ 成功识别 {tilted} 个倾斜/旋转文本")
    print("  ⚠ 可能对工程符号识别不如专用模型")
    
    print("\n推荐方案:")
    if not paddle_df.empty and len(paddle_df) > len(keras_df) * 1.2:
        print("  → PaddleOCR 识别的文本数量明显更多")
        print("  → 建议使用 PaddleOCR 作为主要方案")
        print("  → 特别适合包含中文标注的图纸")
    else:
        print("  → 建议结合使用两种OCR:")
        print("    - 使用 PaddleOCR 识别整体文本（包括倾斜的）")
        print("    - 使用 keras-ocr 专门识别尺寸标注和GD&T符号")
        print("    - 合并结果，取长补短")

def main():
    """主函数"""
    print("\n正在加载识别结果...")
    results = load_results()
    
    if results['keras-ocr'].empty and results['PaddleOCR'].empty:
        print("错误: 未找到任何识别结果")
        print("\n请先运行:")
        print("  1. python recognize_keras_ocr.py  (生成keras-ocr结果)")
        print("  2. python recognize_paddle_ocr.py  (生成PaddleOCR结果)")
        return
    
    # 执行对比分析
    compare_results(results)
    
    print("\n" + "=" * 80)
    print("分析完成！")
    print("=" * 80)

if __name__ == '__main__':
    main()
