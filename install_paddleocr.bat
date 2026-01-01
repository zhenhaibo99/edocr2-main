@echo off
echo ============================================
echo 安装 PaddleOCR 及其依赖
echo ============================================
echo.

REM 激活虚拟环境
call edocr_env\Scripts\activate

echo 1. 升级 pip...
python -m pip install --upgrade pip

echo.
echo 2. 安装 PaddleOCR 核心库...
pip install paddlepaddle -i https://mirror.baidu.com/pypi/simple
pip install paddleocr -i https://mirror.baidu.com/pypi/simple

echo.
echo 3. 验证安装...
python -c "from paddleocr import PaddleOCR; print('PaddleOCR 安装成功！')"

echo.
echo ============================================
echo 安装完成！
echo ============================================
echo.
echo 现在可以运行: python recognize_paddle_ocr.py
pause
