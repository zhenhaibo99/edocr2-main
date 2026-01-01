# ============================================================
# Flutter项目创建和集成指南
# ============================================================

## 📱 Flutter跨平台架构（推荐独立目录）

```
workspace/                  # 工作空间根目录
│
├── edocr2-backend/         # Python后端服务
│   ├── api_server.py       # Flask API服务
│   ├── recognize_combined.py
│   ├── edocr2/             # OCR核心库
│   ├── requirements.txt
│   ├── requirements_api.txt
│   └── Dockerfile
│
└── edocr2-flutter/         # Flutter前端应用（独立项目）
    ├── lib/
    │   ├── main.dart       # 应用入口
    │   ├── services/       # API服务层
    │   ├── models/         # 数据模型
    │   ├── screens/        # 界面页面
    │   └── widgets/        # UI组件
    ├── android/            # Android配置
    ├── ios/                # iOS配置
    ├── windows/            # Windows配置
    ├── macos/              # macOS配置
    ├── linux/              # Linux配置
    ├── web/                # Web配置
    ├── pubspec.yaml
    └── README.md
```

**优势：**
- ✅ 独立版本控制（各自的.git）
- ✅ 独立依赖管理
- ✅ 便于CI/CD部署
- ✅ 团队分工协作（前后端分离）
- ✅ 避免构建冲突

---

## 🚀 快速开始

### 1. 安装Flutter SDK

```bash
# Windows
# 下载: https://flutter.dev/docs/get-started/install/windows
# 解压到: C:\flutter
# 添加到PATH: C:\flutter\bin

# macOS
brew install flutter

# Linux
snap install flutter --classic

# 验证安装
flutter doctor
```

### 2. 创建Flutter项目（独立目录）

```bash
# 在edocr2-main的父目录创建Flutter项目
cd r:\edocr2

# 创建Flutter项目（独立目录）
flutter create edocr2_flutter

cd edocr2_flutter

# 添加依赖
flutter pub add http provider file_picker image_picker dio shared_preferences

# 目录结构
# r:\edocr2\
# ├── edocr2-main/          ← Python后端
# └── edocr2_flutter/       ← Flutter前端（新建）
```

### 3. 启动Python API服务

```bash
# 在后端目录启动服务
cd r:\edocr2\edocr2-main

# 安装API依赖
pip install -r requirements_api.txt

# 启动服务
python api_server.py

# 服务地址: http://localhost:5000
```

### 4. 运行Flutter应用

```bash
# 在独立的Flutter目录运行
cd r:\edocr2\edocr2_flutter

# Windows桌面
flutter run -d windows

# Android模拟器
flutter run -d android

# iOS模拟器 (仅macOS)
flutter run -d ios

# Web浏览器
flutter run -d chrome
```

---

## 📦 Flutter应用开发

### 主要功能页面

**1. 首页（上传页面）**
```dart
// lib/screens/home_screen.dart
- 文件选择按钮
- 拍照按钮（移动端）
- 上传进度显示
- 历史任务列表
```

**2. 识别结果页面**
```dart
// lib/screens/result_screen.dart
- 可视化图像展示
- 识别文本列表
- 导出CSV按钮
- 分享功能
```

**3. 设置页面**
```dart
// lib/screens/settings_screen.dart
- API服务器地址配置
- OCR引擎选择（keras/PaddleOCR/combined）
- 语言设置
- 主题切换
```

### API服务层

```dart
// lib/services/api_service.dart
class ApiService {
  final String baseUrl = 'http://localhost:5000';
  
  // 上传文件
  Future<String> uploadFile(File file) async { }
  
  // 执行识别
  Future<Map> recognize(String jobId) async { }
  
  // 获取结果
  Future<List> getResults(String jobId) async { }
  
  // 下载可视化图像
  Future<Uint8List> getResultImage(String jobId) async { }
}
```

---

## 🔧 各平台配置

### Windows

```yaml
# flutter_app/windows/runner/main.cpp
// 已自动配置，无需修改

# 构建命令
flutter build windows --release

# 输出路径
build/windows/runner/Release/
```

### Android

```gradle
// flutter_app/android/app/build.gradle
android {
    defaultConfig {
        minSdkVersion 21  // 支持Android 5.0+
    }
}

// 添加网络权限
// android/app/src/main/AndroidManifest.xml
<uses-permission android:name="android.permission.INTERNET"/>
<uses-permission android:name="android.permission.CAMERA"/>

# 构建命令
flutter build apk --release         # APK
flutter build appbundle --release   # AAB（Google Play）
```

### iOS (需要macOS)

```ruby
# flutter_app/ios/Podfile
platform :ios, '12.0'  # 支持iOS 12+

# 相机权限
# ios/Runner/Info.plist
<key>NSCameraUsageDescription</key>
<string>需要访问相机以拍摄图纸</string>
<key>NSPhotoLibraryUsageDescription</key>
<string>需要访问相册以选择图片</string>

# 构建命令
flutter build ios --release
```

### macOS

```yaml
# flutter_app/macos/Runner/DebugProfile.entitlements
<key>com.apple.security.network.client</key>
<true/>

# 构建命令
flutter build macos --release
```

### Web

```html
<!-- flutter_app/web/index.html -->
<!-- CORS配置：确保API服务器允许跨域 -->

# 构建命令
flutter build web --release

# 部署到服务器
# 输出路径: build/web/
```

---

## 🌐 部署方案

### 方案1: 本地运行（开发/单机）

```
用户电脑:
├── Python API服务 (localhost:5000)
└── Flutter应用 → 调用本地API
```

**优点**: 
- 数据不离开本地
- 无需服务器
- 完全免费

**缺点**:
- 需要Python环境
- 无法远程访问

---

### 方案2: 云端部署（生产）

```
云服务器 (Ubuntu/Docker):
└── Python API服务 (https://api.edocr2.com)

用户设备:
└── Flutter应用 → 调用云端API
```

**优点**:
- 用户无需安装Python
- 可以远程访问
- 便于维护更新

**缺点**:
- 需要服务器成本
- 数据需上传到云端

---

### 方案3: 混合部署（推荐）

```
企业内网服务器:
└── Python API服务 (http://192.168.1.100:5000)

内网设备:
└── Flutter应用 → 调用内网API
```

**优点**:
- 数据安全（不出内网）
- 集中管理
- 多人共享

---

## 📊 技术栈对比

| 功能 | 纯Python | Flutter + Python API |
|------|---------|---------------------|
| Windows支持 | ✅ | ✅ |
| macOS支持 | ✅ | ✅ |
| Linux支持 | ✅ | ✅ |
| Android支持 | ❌ | ✅ |
| iOS支持 | ❌ | ✅ |
| Web支持 | ⚠️ 复杂 | ✅ |
| 原生体验 | ❌ | ✅ |
| 离线运行 | ✅ | ⚠️ 需本地API |
| 更新维护 | ⚠️ 各平台独立 | ✅ 统一代码 |

---

## 🎨 UI/UX设计建议

### Material Design (Android风格)

```dart
import 'package:flutter/material.dart';

ThemeData lightTheme = ThemeData(
  primarySwatch: Colors.blue,
  scaffoldBackgroundColor: Colors.white,
);
```

### Cupertino (iOS风格)

```dart
import 'package:flutter/cupertino.dart';

// 自动适配iOS风格
```

### 响应式布局

```dart
// 手机/平板/桌面自适应
LayoutBuilder(
  builder: (context, constraints) {
    if (constraints.maxWidth > 600) {
      return DesktopLayout();
    } else {
      return MobileLayout();
    }
  }
)
```

---

## 🔐 安全建议

1. **API认证**: 添加JWT token验证
2. **HTTPS**: 生产环境使用SSL证书
3. **文件验证**: 限制文件大小和类型
4. **速率限制**: 防止API滥用
5. **数据加密**: 传输敏感数据时加密

---

## 🐛 常见问题

**Q: Flutter无法连接本地API?**
```
Android模拟器: 使用 10.0.2.2:5000 而不是 localhost:5000
iOS模拟器: 使用电脑IP地址，如 192.168.1.100:5000
```

**Q: 如何调试网络请求?**
```dart
// 添加日志
import 'package:dio/dio.dart';
final dio = Dio()..interceptors.add(LogInterceptor());
```

**Q: 如何打包分发?**
```bash
# Windows: 生成安装程序
flutter build windows
# 使用 Inno Setup 或 NSIS 打包

# Android: 签名APK
keytool -genkey -v -keystore release.keystore
flutter build apk --release

# iOS: 上传App Store
flutter build ios --release
# 使用Xcode上传
```

---

## 📚 参考资源

- Flutter官方文档: https://flutter.dev/docs
- Flask文档: https://flask.palletsprojects.com/
- API设计最佳实践: https://restfulapi.net/
- Material Design: https://material.io/design

---

## 🎯 下一步

1. ✅ 创建Flutter项目
2. ⏳ 实现UI界面
3. ⏳ 集成API服务
4. ⏳ 测试各平台
5. ⏳ 打包发布

开始开发吧！🚀
