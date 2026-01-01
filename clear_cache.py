"""  
清理OCR识别的缓存输出文件
==========================

本脚本用于清理所有OCR识别产生的输出文件和目录。

使用场景：
1. 切换输入PDF文件前，清理旧文件的识别结果
2. 重新运行识别前，确保使用最新的识别结果
3. 释放磁盘空间，删除不需要的中间文件

使用方法：
    python clear_cache.py

注意事项：
- 删除后无法恢复，请确认不需要这些结果
- 不会删除源代码和输入PDF文件
- 下次运行识别脚本时会自动重新创建这些目录
"""

import os      # 用于文件路径操作和检查文件是否存在
import shutil  # 用于删除整个目录树

def clear_cache():
    """
    删除所有OCR输出目录
    
    功能说明：
    - 遍历所有预定义的输出目录
    - 如果目录存在，则递归删除整个目录及其内容
    - 统计并显示删除的目录数量
    
    输出目录列表：
    - output_keras_ocr: keras-ocr 的识别结果
    - output_combined: 合并后的综合识别结果
    - output_multiangle: 多角度文本检测结果
    - output_paddle_ocr: PaddleOCR 的识别结果
    - output_rotated_ocr: 旋转文本识别结果
    """
    # 定义所有需要清理的输出目录
    output_dirs = [
        'output_keras_ocr',              # keras-ocr 输出目录
        'output_combined',     # 合并结果目录
        'output_multiangle',   # 多角度检测目录
        'output_paddle_ocr',    # PaddleOCR 输出目录
        'output_rotated_ocr'   # 旋转文本识别目录
    ]
    
    deleted = []     # 记录成功删除的目录
    not_found = []   # 记录不存在的目录
    
    # 遍历每个输出目录
    for dir_name in output_dirs:
        if os.path.exists(dir_name):
            # 目录存在，递归删除整个目录树
            shutil.rmtree(dir_name)
            deleted.append(dir_name)
            print(f"✓ 已删除: {dir_name}")
        else:
            # 目录不存在，跳过
            not_found.append(dir_name)
            print(f"- 不存在: {dir_name}")
    
    # 显示清理统计信息
    print(f"\n清理完成！")
    print(f"删除了 {len(deleted)} 个目录")
    if not_found:
        print(f"{len(not_found)} 个目录本来就不存在")

# 脚本主入口
if __name__ == '__main__':
    # 要求用户确认，防止误删除
    confirm = input("确认要删除所有输出缓存吗？(y/n): ")
    if confirm.lower() == 'y':
        clear_cache()
    else:
        print("已取消")
