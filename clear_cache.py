"""清理OCR识别的缓存输出文件"""
import os
import shutil

def clear_cache():
    """删除所有输出目录"""
    output_dirs = [
        'output',
        'output_combined',
        'output_multiangle',
        'output_paddleocr',
        'output_rotated_ocr'
    ]
    
    deleted = []
    not_found = []
    
    for dir_name in output_dirs:
        if os.path.exists(dir_name):
            shutil.rmtree(dir_name)
            deleted.append(dir_name)
            print(f"✓ 已删除: {dir_name}")
        else:
            not_found.append(dir_name)
            print(f"- 不存在: {dir_name}")
    
    print(f"\n清理完成！")
    print(f"删除了 {len(deleted)} 个目录")
    if not_found:
        print(f"{len(not_found)} 个目录本来就不存在")

if __name__ == '__main__':
    confirm = input("确认要删除所有输出缓存吗？(y/n): ")
    if confirm.lower() == 'y':
        clear_cache()
    else:
        print("已取消")
