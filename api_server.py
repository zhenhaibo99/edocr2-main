# ============================================================
# edocr2 OCR识别平台 - Flask API服务
# ============================================================
# 提供RESTful API接口供Flutter前端调用
# 支持文件上传、OCR识别、结果查询
# ============================================================

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import subprocess
import json
import uuid
from datetime import datetime
from pathlib import Path

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 配置
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'output_api'
ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg', 'tif', 'tiff'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# 辅助函数
# ============================================================

def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def run_ocr(input_file, job_id):
    """
    运行OCR识别
    
    参数:
        input_file: 输入文件路径
        job_id: 任务ID
    
    返回:
        dict: 识别结果
    """
    output_dir = os.path.join(OUTPUT_FOLDER, job_id)
    os.makedirs(output_dir, exist_ok=True)
    
    # 临时修改recognize_combined.py的输出路径
    # 这里直接在当前目录运行，让它使用默认输出目录
    # 然后复制结果到job_id目录
    
    import shutil
    import sys
    
    # 保存当前目录
    original_dir = os.getcwd()
    
    try:
        # 运行OCR识别
        result = subprocess.run(
            [sys.executable, 'recognize_combined.py'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='ignore'
        )
        
        # 复制结果文件到job目录
        if os.path.exists('output_combined/combined_results.csv'):
            shutil.copy('output_combined/combined_results.csv', 
                       os.path.join(output_dir, 'combined_results.csv'))
        if os.path.exists('output_combined/combined_result.png'):
            shutil.copy('output_combined/combined_result.png', 
                       os.path.join(output_dir, 'result_image.png'))
        
        # 读取结果文件
        result_file = os.path.join(output_dir, 'combined_results.csv')
        if os.path.exists(result_file):
            import pandas as pd
            df = pd.read_csv(result_file)
            
            # 统计信息
            chinese_count = df[df['contains_chinese'] == True].shape[0] if 'contains_chinese' in df.columns else 0
            tilted_count = df[df['is_tilted'] == True].shape[0] if 'is_tilted' in df.columns else 0
            
            return {
                'success': True,
                'total_texts': len(df),
                'chinese_texts': chinese_count,
                'tilted_texts': tilted_count,
                'results': df.to_dict('records')
            }
        
        return {'error': '未找到结果文件', 'details': result.stderr}
        
    except Exception as e:
        return {'error': '识别失败', 'details': str(e)}

# ============================================================
# API接口
# ============================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        'status': 'ok',
        'version': '1.0.0',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """
    上传文件接口
    
    请求参数:
        file: 上传的图片或PDF文件
    
    返回:
        {
            "job_id": "唯一任务ID",
            "filename": "原始文件名",
            "status": "uploaded"
        }
    """
    print("[DEBUG] Upload request received")
    
    if 'file' not in request.files:
        print("[ERROR] No file in request")
        return jsonify({'error': '未找到文件'}), 400
    
    file = request.files['file']
    print(f"[DEBUG] File received: {file.filename}")
    
    if file.filename == '':
        print("[ERROR] Empty filename")
        return jsonify({'error': '文件名为空'}), 400
    
    if not allowed_file(file.filename):
        print(f"[ERROR] Invalid file type: {file.filename}")
        return jsonify({'error': f'不支持的文件格式，仅支持: {ALLOWED_EXTENSIONS}'}), 400
    
    # 生成唯一任务ID
    job_id = str(uuid.uuid4())
    print(f"[DEBUG] Generated job_id: {job_id}")
    
    # 保存文件
    filename = f"{job_id}_{file.filename}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    print(f"[DEBUG] File saved to: {filepath}")
    
    return jsonify({
        'job_id': job_id,
        'filename': file.filename,
        'status': 'uploaded'
    }), 200

@app.route('/api/recognize/<job_id>', methods=['POST'])
def recognize(job_id):
    """
    执行OCR识别
    
    路径参数:
        job_id: 任务ID
    
    返回:
        {
            "job_id": "任务ID",
            "status": "processing/completed/failed",
            "results": {...}
        }
    """
    print(f"[DEBUG] Recognize request for job_id: {job_id}")
    
    # 查找上传的文件
    files = [f for f in os.listdir(UPLOAD_FOLDER) if f.startswith(job_id)]
    print(f"[DEBUG] Found files: {files}")
    
    if not files:
        print(f"[ERROR] No files found for job_id: {job_id}")
        return jsonify({'error': '未找到任务'}), 404
    
    input_file = os.path.join(UPLOAD_FOLDER, files[0])
    print(f"[DEBUG] Processing file: {input_file}")
    
    # 执行识别
    try:
        print("[DEBUG] Starting OCR recognition...")
        result = run_ocr(input_file, job_id)
        print(f"[DEBUG] OCR completed: {result.get('total_texts', 0)} texts found")
        
        if 'error' in result:
            print(f"[ERROR] OCR failed: {result['error']}")
            return jsonify({
                'job_id': job_id,
                'status': 'failed',
                'error': result['error']
            }), 500
        
        return jsonify({
            'job_id': job_id,
            'status': 'completed',
            'results': result
        }), 200
        
    except Exception as e:
        print(f"[ERROR] Exception during OCR: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'job_id': job_id,
            'status': 'failed',
            'error': str(e)
        }), 500

@app.route('/api/result/<job_id>', methods=['GET'])
def get_result(job_id):
    """
    获取识别结果
    
    路径参数:
        job_id: 任务ID
    
    返回:
        {
            "job_id": "任务ID",
            "results": [...]
        }
    """
    result_file = os.path.join(OUTPUT_FOLDER, job_id, 'combined_results.csv')
    
    if not os.path.exists(result_file):
        return jsonify({'error': '未找到结果'}), 404
    
    import pandas as pd
    df = pd.read_csv(result_file)
    
    return jsonify({
        'job_id': job_id,
        'total_texts': len(df),
        'results': df.to_dict('records')
    })

@app.route('/api/image/<job_id>', methods=['GET'])
def get_result_image(job_id):
    """
    获取可视化结果图像
    
    路径参数:
        job_id: 任务ID
    """
    image_file = os.path.join(OUTPUT_FOLDER, job_id, 'combined_result.png')
    
    if not os.path.exists(image_file):
        return jsonify({'error': '未找到图像'}), 404
    
    return send_file(image_file, mimetype='image/png')

@app.route('/api/jobs', methods=['GET'])
def list_jobs():
    """列出所有任务"""
    jobs = []
    
    for filename in os.listdir(UPLOAD_FOLDER):
        job_id = filename.split('_')[0]
        result_dir = os.path.join(OUTPUT_FOLDER, job_id)
        
        status = 'completed' if os.path.exists(result_dir) else 'uploaded'
        
        jobs.append({
            'job_id': job_id,
            'filename': '_'.join(filename.split('_')[1:]),
            'status': status
        })
    
    return jsonify({'jobs': jobs})

# ============================================================
# 启动服务
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("edocr2 OCR API服务")
    print("=" * 60)
    print("API地址: http://localhost:5000")
    print("文档: http://localhost:5000/api/health")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)
