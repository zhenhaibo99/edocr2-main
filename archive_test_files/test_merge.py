"""快速测试CSV合并和中文筛选"""
import pandas as pd
import os

def is_chinese(text):
    """判断文本是否包含中文"""
    return any('\u4e00' <= c <= '\u9fff' for c in str(text))

# 加载PaddleOCR结果
paddle_path = 'output_paddle_ocr/paddleocr_result.csv'
if os.path.exists(paddle_path):
    paddle_df = pd.read_csv(paddle_path, encoding='utf-8-sig')
    print(f"PaddleOCR结果: {len(paddle_df)}条")
    print("\n前5条:")
    print(paddle_df[['文本', '置信度']].head())
    
    # 检查是否有中文
    chinese_count = paddle_df['文本'].apply(is_chinese).sum()
    print(f"\n包含中文的: {chinese_count}条")
    
    if chinese_count > 0:
        chinese_df = paddle_df[paddle_df['文本'].apply(is_chinese)]
        print("\n中文文本示例:")
        print(chinese_df[['文本', '置信度']].head(10))
        
        # 生成chinese_text.csv
        os.makedirs('output_combined', exist_ok=True)
        output_path = 'output_combined/chinese_text.csv'
        chinese_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n✓ 已生成: {output_path}")
else:
    print("PaddleOCR结果文件不存在")
