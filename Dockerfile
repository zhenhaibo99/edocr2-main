# ============================================================
# edocr2 OCR识别平台 - Docker镜像
# ============================================================
# 基于Ubuntu 22.04 + Python 3.10
# 支持keras-ocr + PaddleOCR双引擎
# 可选GPU加速（需要nvidia-docker）
# ============================================================

FROM ubuntu:22.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

# 创建工作目录
WORKDIR /app

# 复制项目文件
COPY requirements.txt .
COPY edocr2/ ./edocr2/
COPY *.py .
COPY pyproject.toml .

# 安装Python依赖（CPU版本）
RUN pip3 install --no-cache-dir -r requirements.txt

# 下载keras-ocr预训练模型（可选：提前下载避免首次运行慢）
# RUN python3 -c "import keras_ocr; keras_ocr.pipeline.Pipeline()"

# 暴露端口（如果需要Web服务）
# EXPOSE 8000

# 设置入口点
ENTRYPOINT ["python3"]
CMD ["recognize_combined.py"]
