"""
处理table_results.csv，添加分类和中文翻译
"""
import csv
import re

def classify_and_translate(text, x, y):
    """
    对识别的文本进行分类和翻译
    返回: (类别, 中文含义)
    """
    text_upper = text.upper().strip()
    
    # 螺纹规格
    if re.match(r'M\d+X?[\d.]*', text_upper):
        return "尺寸参数-螺纹", f"螺纹规格 {text}"
    
    # 公差标注
    if re.match(r'^[CØO]?[\d.]+$', text) and float(re.sub(r'[CØO]', '', text)) < 100:
        if 'C' in text_upper or 'O' in text_upper or 'Ø' in text:
            return "公差标注", f"公差/直径 {text}"
        elif float(text.replace('O', '0')) < 5:
            return "公差标注", f"公差值 {text}"
    
    # 位置度公差
    if 'O.01' in text or 'o.01' in text:
        return "公差标注-位置度", f"位置度公差 {text}"
    
    # 直径标注
    if text.startswith('O') and len(text) > 1:
        return "尺寸参数-直径", f"直径 {text}"
    
    # 标准规范
    if 'ISO' in text_upper or 'EN' in text_upper or 'GB/T' in text_upper:
        return "标准规范", f"标准 {text}"
    
    # 材料
    if 'AISI' in text_upper or text_upper in ['304', '316', '201']:
        return "材料规格", f"材料 {text}"
    
    # 比例
    if re.match(r'\d+:\d+', text):
        return "图纸信息-比例", f"比例 {text}"
    
    # 剖视图标记
    if re.match(r'^[A-Z]-[A-Z]$', text_upper):
        return "图纸标记", f"剖视图 {text}"
    
    # 日期
    if re.match(r'\d{4}[-/]\d{2}[-/]\d{2}', text) or re.match(r'\d{4}\s+\d{2}-\d{2}', text):
        return "图纸信息-日期", f"日期 {text}"
    
    # 图号/零件号
    if re.match(r'\d{2}-\d{2}[A-Z]-\d{2}-\d{2}-\d{3}', text):
        return "图纸信息-图号", f"图号 {text}"
    
    # 德语常见标题栏关键词
    de_to_cn = {
        'AUFTRAGGEBER': '委托方/客户',
        'BUYER': '买方',
        'SCHUTZVERMERK': '保护声明',
        'PROTECTION': '保护',
        'NOTICE': '声明',
        'BEACHTEN': '注意',
        'NACH': '根据',
        'WERKSTUCKKANTEN': '工件边缘',
        'WORKPIECE': '工件',
        'EDGES': '边缘',
        'ALLGEMEIN': '一般',
        'GENERAL': '通用',
        'TOLERANZEN': '公差',
        'TOLERANCES': '公差',
        'OBERFLACHE': '表面',
        'SURFACE': '表面',
        'DATUM': '日期',
        'DATE': '日期',
        'ERSTELL': '创建',
        'GENEHM': '批准',
        'BLATT': '页',
        'INDEX': '索引',
        'URSPR': '原始',
        'SIZE': '尺寸等级',
        'NAME': '名称',
    }
    
    for de_word, cn_word in de_to_cn.items():
        if de_word in text_upper:
            return "标题栏", cn_word
    
    # 根据Y坐标位置判断
    if y > 1700:  # 底部区域，通常是标题栏
        # 纯数字
        if text.isdigit():
            if int(text) > 1900 and int(text) < 2100:
                return "标题栏-年份", f"年份 {text}"
            elif len(text) == 4:
                return "标题栏-编号", f"编号 {text}"
            else:
                return "标题栏-数值", text
        return "标题栏", text
    elif y < 500:  # 顶部区域
        if text.isdigit():
            return "图纸标记-编号", text
        return "图纸标题区", text
    elif 500 <= y <= 1700:  # 中间区域
        if text.isdigit():
            return "尺寸参数", f"数值 {text}"
        return "技术参数", text
    
    # 默认分类
    if text.isdigit():
        return "数值", text
    elif len(text) <= 3 and text.replace('-', '').replace('/', '').isalnum():
        return "标记/符号", text
    else:
        return "文本信息", text

def process_table_csv(input_file, output_file):
    """
    处理CSV文件，添加分类和翻译
    """
    results = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        
        for row in reader:
            if not row:
                continue
            
            # 跳过表头行
            if row[0] in ['Table_0', 'Text', 'X Coordinate', 'Y Coordinate']:
                continue
            
            if len(row) >= 3:
                text = row[0]
                x = row[1]
                y = row[2]
                
                try:
                    category, chinese = classify_and_translate(text, float(x), float(y))
                    results.append([category, text, chinese, x, y])
                except:
                    results.append(['未分类', text, text, x, y])
    
    # 写入新文件
    with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['分类', '原始文本', '中文含义', 'X坐标', 'Y坐标'])
        
        for result in results:
            writer.writerow(result)
    
    print(f"✅ 处理完成!")
    print(f"   输入文件: {input_file}")
    print(f"   输出文件: {output_file}")
    print(f"   共处理: {len(results)} 条记录")
    
    # 统计各分类数量
    categories = {}
    for result in results:
        cat = result[0]
        categories[cat] = categories.get(cat, 0) + 1
    
    print(f"\n📊 分类统计:")
    for cat, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
        print(f"   {cat}: {count}")

if __name__ == '__main__':
    input_file = 'output_keras_ocr/table_results.csv'
    output_file = 'output_keras_ocr/table_results_processed.csv'
    
    process_table_csv(input_file, output_file)
