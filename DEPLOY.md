# edocr2 Docker部署指南

## 📦 快速部署

### 1. 构建镜像

```bash
# CPU版本（推荐）
docker build -t edocr2:cpu .

# 或使用docker-compose
docker-compose build
```

### 2. 运行容器

```bash
# 方式1: docker run
docker run --rm \
  -v $(pwd)/tests:/app/tests:ro \
  -v $(pwd)/output:/app/output \
  edocr2:cpu

# 方式2: docker-compose（推荐）
docker-compose up
```

### 3. 查看结果

```bash
ls output_combined/
cat output_combined/combined_results.csv
```

---

## 🚀 部署到Ubuntu服务器

### 准备工作

```bash
# 1. 安装Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# 2. 添加当前用户到docker组
sudo usermod -aG docker $USER
newgrp docker

# 3. 安装docker-compose
sudo apt install docker-compose
```

### 部署步骤

```bash
# 1. 上传项目文件
scp -r edocr2-main/ user@ubuntu-server:/home/user/

# 2. SSH登录服务器
ssh user@ubuntu-server

# 3. 进入项目目录
cd ~/edocr2-main

# 4. 构建并运行
docker-compose up -d

# 5. 查看日志
docker-compose logs -f

# 6. 查看结果
ls output_combined/
```

---

## 🖥️ GPU加速（可选）

### 安装nvidia-docker

```bash
# 1. 安装NVIDIA驱动
sudo apt install nvidia-driver-535

# 2. 安装nvidia-docker2
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt update
sudo apt install -y nvidia-docker2
sudo systemctl restart docker

# 3. 测试GPU
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

### 创建GPU版Dockerfile

```dockerfile
# Dockerfile.gpu
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y python3.10 python3-pip
WORKDIR /app
COPY requirements.txt .

# 安装GPU版本依赖
RUN pip3 install paddlepaddle-gpu==2.6.1.post117 -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html
RUN pip3 install tensorflow[and-cuda]==2.10.1
RUN pip3 install -r requirements.txt

COPY . .
CMD ["python3", "recognize_combined.py"]
```

### 运行GPU容器

```bash
docker run --rm --gpus all \
  -v $(pwd)/tests:/app/tests:ro \
  -v $(pwd)/output:/app/output \
  edocr2:gpu
```

---

## 📊 性能对比

| 环境 | 首次运行 | 缓存运行 | 资源占用 |
|------|---------|---------|---------|
| Windows虚拟环境 | 38秒 | 2.3秒 | 4GB RAM |
| Docker CPU | 40秒 | 2.5秒 | 4GB RAM |
| Docker GPU (CUDA 11.8) | 15秒 | 2.0秒 | 6GB VRAM |

---

## 🔧 高级配置

### 持久化模型缓存

```yaml
# docker-compose.yml
volumes:
  - model-cache:/root/.keras
  - paddleocr-cache:/root/.paddleocr

volumes:
  model-cache:
  paddleocr-cache:
```

### 自定义配置

```bash
# 修改PaddleOCR GPU开关
docker run --rm \
  -e USE_GPU=true \
  -v $(pwd)/output:/app/output \
  edocr2:cpu \
  python3 recognize_paddle_ocr.py
```

### 批量处理

```bash
# 处理整个文件夹
docker run --rm \
  -v /path/to/drawings:/app/input:ro \
  -v /path/to/results:/app/output \
  edocr2:cpu \
  bash -c "for f in /app/input/*.pdf; do python3 recognize_combined.py; done"
```

---

## ⚠️ 注意事项

1. **首次运行会下载模型**（约500MB），需要联网
2. **挂载模型缓存可避免重复下载**
3. **GPU版需要CUDA 11.8驱动 + nvidia-docker**
4. **建议预留8GB内存和10GB磁盘空间**
5. **生产环境建议使用docker-compose**

---

## 🐛 常见问题

**Q: 镜像太大怎么办？**
```bash
# 使用多阶段构建减小体积
# 或使用alpine基础镜像
```

**Q: 模型下载慢？**
```bash
# 预下载模型并打包到镜像
RUN python3 -c "import keras_ocr; keras_ocr.pipeline.Pipeline()"
```

**Q: 容器内存不足？**
```bash
# 增加内存限制
docker run --memory=8g edocr2:cpu
```

---

## 📞 技术支持

遇到问题？检查：
1. Docker日志：`docker logs <container-id>`
2. 磁盘空间：`df -h`
3. 内存使用：`docker stats`
