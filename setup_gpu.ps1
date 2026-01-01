# ============================================================
# GPU环境配置脚本（虚拟环境专用）
# ============================================================
# 功能：在edocr_env虚拟环境中安装GPU版本的深度学习框架
# 系统：Quadro P4000 8GB, CUDA 12.9, Driver 576.57
# ============================================================

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "GPU环境配置脚本 - 虚拟环境专用" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# 检查是否在虚拟环境中
if ($env:VIRTUAL_ENV -eq $null) {
    Write-Host "错误: 请先激活虚拟环境!" -ForegroundColor Red
    Write-Host "运行: .\edocr_env\Scripts\Activate.ps1" -ForegroundColor Yellow
    exit 1
}

Write-Host "✓ 虚拟环境已激活: $env:VIRTUAL_ENV" -ForegroundColor Green
Write-Host ""

# ============================================================
# 步骤1: 备份当前环境
# ============================================================
Write-Host "[步骤1/5] 备份当前环境..." -ForegroundColor Yellow
pip freeze > requirements_backup_before_gpu.txt
Write-Host "✓ 已保存到: requirements_backup_before_gpu.txt" -ForegroundColor Green
Write-Host ""

# ============================================================
# 步骤2: 卸载CPU版本的TensorFlow
# ============================================================
Write-Host "[步骤2/5] 卸载CPU版本的TensorFlow..." -ForegroundColor Yellow
pip uninstall -y tensorflow tensorflow-cpu
Write-Host "✓ TensorFlow CPU版本已卸载" -ForegroundColor Green
Write-Host ""

# ============================================================
# 步骤3: 安装GPU版本的TensorFlow
# ============================================================
Write-Host "[步骤3/5] 安装TensorFlow GPU版本..." -ForegroundColor Yellow
Write-Host "  注意: CUDA 12.9驱动向下兼容CUDA 11.8" -ForegroundColor Cyan
Write-Host ""

# TensorFlow 2.10 支持 CUDA 11.2-11.8
pip install tensorflow==2.10.1

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ TensorFlow GPU版本安装成功" -ForegroundColor Green
} else {
    Write-Host "✗ TensorFlow GPU版本安装失败" -ForegroundColor Red
    Write-Host "  尝试安装最新版本..." -ForegroundColor Yellow
    pip install tensorflow
}
Write-Host ""

# ============================================================
# 步骤4: 安装GPU版本的PaddlePaddle
# ============================================================
Write-Host "[步骤4/5] 安装PaddlePaddle GPU版本..." -ForegroundColor Yellow
Write-Host "  注意: 使用CUDA 11.8版本（驱动向下兼容）" -ForegroundColor Cyan
Write-Host ""

# 卸载CPU版本
pip uninstall -y paddlepaddle paddlepaddle-cpu

# 安装GPU版本（CUDA 11.8）
pip install paddlepaddle-gpu==2.6.2.post118 -i https://mirror.baidu.com/pypi/simple

if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ PaddlePaddle GPU版本安装成功" -ForegroundColor Green
} else {
    Write-Host "✗ PaddlePaddle GPU版本安装失败，尝试替代源..." -ForegroundColor Yellow
    pip install paddlepaddle-gpu
}
Write-Host ""

# ============================================================
# 步骤5: 验证GPU安装
# ============================================================
Write-Host "[步骤5/5] 验证GPU安装..." -ForegroundColor Yellow
Write-Host ""

# 运行GPU检测脚本
python check_gpu.py

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "GPU环境配置完成!" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "后续步骤:" -ForegroundColor Yellow
Write-Host "  1. 如果上面显示GPU已启用，配置成功 ✓" -ForegroundColor Green
Write-Host "  2. 编辑 recognize_paddle_ocr.py，将 use_gpu=False 改为 use_gpu=True" -ForegroundColor Yellow
Write-Host "  3. 运行识别脚本测试速度提升" -ForegroundColor Yellow
Write-Host ""
Write-Host "如果出现问题，可以恢复备份:" -ForegroundColor Cyan
Write-Host "  pip install -r requirements_backup_before_gpu.txt" -ForegroundColor Cyan
Write-Host ""
