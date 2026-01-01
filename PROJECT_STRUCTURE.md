# edocr2 项目组织结构

## 📁 推荐的目录结构（前后端分离）

```
workspace/                          # 工作空间根目录（如：r:\edocr2\）
│
├── edocr2-main/                    # 🐍 Python后端服务
│   │
│   ├── edocr2/                     # OCR核心库
│   │   ├── keras_ocr/              # keras-ocr引擎
│   │   ├── tools/                  # 工具函数
│   │   └── models/                 # 训练好的模型
│   │
│   ├── api_server.py               # Flask API服务
│   ├── recognize_combined.py      # OCR识别主程序
│   ├── recognize_keras_ocr.py     # keras-ocr识别
│   ├── recognize_paddle_ocr.py    # PaddleOCR识别
│   │
│   ├── requirements.txt            # Python依赖
│   ├── requirements_api.txt        # API服务依赖
│   │
│   ├── Dockerfile                  # Docker镜像
│   ├── docker-compose.yml          # Docker编排
│   │
│   ├── tests/                      # 测试文件
│   ├── docs/                       # 文档
│   │
│   └── .git/                       # 后端Git仓库
│
└── edocr2-flutter/                 # 📱 Flutter前端应用
    │
    ├── lib/                        # Dart源代码
    │   ├── main.dart               # 应用入口
    │   │
    │   ├── screens/                # 页面
    │   │   ├── home_screen.dart    # 首页
    │   │   ├── result_screen.dart  # 结果页
    │   │   └── settings_screen.dart # 设置页
    │   │
    │   ├── services/               # 服务层
    │   │   ├── api_service.dart    # API调用
    │   │   └── storage_service.dart # 本地存储
    │   │
    │   ├── models/                 # 数据模型
    │   │   ├── ocr_result.dart     # OCR结果模型
    │   │   └── job_info.dart       # 任务信息模型
    │   │
    │   ├── widgets/                # UI组件
    │   │   ├── file_picker.dart    # 文件选择器
    │   │   └── result_card.dart    # 结果卡片
    │   │
    │   └── utils/                  # 工具函数
    │       └── constants.dart      # 常量定义
    │
    ├── android/                    # Android平台配置
    ├── ios/                        # iOS平台配置
    ├── windows/                    # Windows平台配置
    ├── macos/                      # macOS平台配置
    ├── linux/                      # Linux平台配置
    ├── web/                        # Web平台配置
    │
    ├── pubspec.yaml                # Flutter依赖配置
    ├── README.md                   # 前端文档
    │
    └── .git/                       # 前端Git仓库
```

---

## 🎯 为什么要分离前后端？

### 1️⃣ 版本控制独立

```bash
# 后端仓库
cd edocr2-main/
git init
git remote add origin https://github.com/user/edocr2-backend.git

# 前端仓库（独立）
cd ../edocr2-flutter/
git init
git remote add origin https://github.com/user/edocr2-flutter.git
```

**优势：**
- 独立的提交历史
- 独立的分支管理
- 独立的版本发布

---

### 2️⃣ 依赖管理清晰

**后端（Python）：**
```
requirements.txt
requirements_api.txt
Dockerfile
```

**前端（Flutter）：**
```
pubspec.yaml
各平台原生依赖
```

不会互相干扰！

---

### 3️⃣ 团队协作高效

| 角色 | 工作目录 | 技能栈 |
|------|---------|--------|
| 后端工程师 | edocr2-main/ | Python, OCR, Docker |
| 前端工程师 | edocr2-flutter/ | Flutter, Dart, UI/UX |
| 算法工程师 | edocr2-main/edocr2/ | OCR算法, 模型训练 |

各自独立开发，通过API对接！

---

### 4️⃣ 部署方式灵活

**场景1: 本地开发**
```
开发机:
├── 后端: localhost:5000
└── 前端: localhost:8080
```

**场景2: 生产部署**
```
服务器A (Ubuntu):
└── 后端Docker容器: api.company.com

服务器B (CDN):
└── 前端Web静态资源: app.company.com

用户设备:
├── Windows桌面应用
├── Android App
└── iOS App
```

---

### 5️⃣ CI/CD流水线独立

**后端CI/CD:**
```yaml
# .github/workflows/backend.yml
- 代码检查
- 单元测试
- Docker镜像构建
- 部署到服务器
```

**前端CI/CD:**
```yaml
# .github/workflows/flutter.yml
- Dart代码检查
- 多平台构建
- 自动签名
- 发布到应用商店
```

互不影响！

---

## 🚀 快速创建项目

### 方式1: 手动创建

```bash
# 创建工作空间
mkdir r:\edocr2
cd r:\edocr2

# 克隆后端（现有项目）
git clone <backend-repo> edocr2-main

# 创建前端（新项目）
flutter create edocr2_flutter

# 目录结构
# r:\edocr2\
# ├── edocr2-main\      ← 后端
# └── edocr2_flutter\   ← 前端
```

### 方式2: 使用脚本

```bash
# 在后端目录运行
cd r:\edocr2\edocr2-main
.\create_flutter_app.bat

# 自动在父目录创建 edocr2_flutter\
```

---

## 🔗 前后端对接

### API配置

**开发环境:**
```dart
// lib/utils/constants.dart
class ApiConfig {
  static const String baseUrl = 'http://localhost:5000';
}
```

**生产环境:**
```dart
class ApiConfig {
  static const String baseUrl = 'https://api.company.com';
}
```

### 环境变量

```bash
# 后端 (.env)
FLASK_ENV=production
API_KEY=your-secret-key

# 前端 (--dart-define)
flutter run --dart-define=API_URL=https://api.company.com
```

---

## 📦 打包部署

### 后端打包

```bash
cd edocr2-main/

# Docker镜像
docker build -t edocr2-backend:1.0 .

# 或直接压缩
tar -czf backend.tar.gz --exclude=__pycache__ .
```

### 前端打包

```bash
cd edocr2-flutter/

# Windows桌面应用
flutter build windows --release

# Android APK
flutter build apk --release

# iOS App (macOS)
flutter build ios --release

# Web应用
flutter build web --release
```

---

## 💡 最佳实践

1. **独立README**: 每个项目有自己的README
2. **独立文档**: docs/分别维护
3. **独立测试**: 各自的测试框架
4. **API版本化**: /api/v1/, /api/v2/
5. **环境隔离**: 开发/测试/生产环境

---

## 🔄 工作流示例

### 日常开发

```bash
# 终端1: 启动后端
cd r:\edocr2\edocr2-main
python api_server.py

# 终端2: 启动前端（热重载）
cd r:\edocr2\edocr2_flutter
flutter run -d windows

# 终端3: 查看日志
# 后端: 终端1
# 前端: 终端2
```

### 新功能开发

```bash
# 1. 后端添加新API
cd edocr2-main/
git checkout -b feature/new-api
# 编辑 api_server.py
git commit -m "Add new OCR API"

# 2. 前端对接新API
cd ../edocr2-flutter/
git checkout -b feature/new-ui
# 编辑 lib/services/api_service.dart
git commit -m "Integrate new OCR API"

# 3. 独立测试和合并
```

---

## 🎓 总结

**前后端分离的核心原则：**

| 原则 | 说明 |
|------|------|
| 单一职责 | 后端负责数据处理，前端负责用户界面 |
| 接口契约 | 通过API文档明确对接规范 |
| 独立部署 | 可以独立更新和发布 |
| 技术解耦 | Python和Flutter互不干扰 |

**这是现代Web/App开发的标准架构！** 🎉
