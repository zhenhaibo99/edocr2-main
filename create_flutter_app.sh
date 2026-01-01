#!/bin/bash
# ============================================================
# Flutter项目快速创建脚本
# ============================================================

echo "=========================================="
echo "edocr2 Flutter项目创建向导"
echo "=========================================="

# 检查Flutter是否安装
if ! command -v flutter &> /dev/null
then
    echo "❌ Flutter未安装，请先安装Flutter SDK"
    echo "📖 安装指南: https://flutter.dev/docs/get-started/install"
    exit 1
fi

echo "✅ Flutter已安装"
flutter --version

# 创建Flutter项目
echo ""
echo "创建Flutter项目..."
flutter create flutter_app

cd flutter_app

# 添加依赖
echo ""
echo "添加依赖包..."
flutter pub add http
flutter pub add provider
flutter pub add file_picker
flutter pub add image_picker
flutter pub add shared_preferences
flutter pub add path_provider

# 创建目录结构
echo ""
echo "创建目录结构..."
mkdir -p lib/services
mkdir -p lib/models
mkdir -p lib/screens
mkdir -p lib/widgets
mkdir -p lib/utils

# 创建API服务文件
cat > lib/services/api_service.dart << 'EOF'
import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

/// OCR API服务类
/// 负责与Python后端API通信
class ApiService {
  // API基础URL（根据部署环境修改）
  static const String _baseUrl = 'http://localhost:5000';
  
  /// 健康检查
  Future<Map<String, dynamic>> healthCheck() async {
    final response = await http.get(Uri.parse('$_baseUrl/api/health'));
    if (response.statusCode == 200) {
      return json.decode(response.body);
    }
    throw Exception('服务不可用');
  }
  
  /// 上传文件
  Future<String> uploadFile(File file) async {
    var request = http.MultipartRequest(
      'POST',
      Uri.parse('$_baseUrl/api/upload'),
    );
    
    request.files.add(await http.MultipartFile.fromPath('file', file.path));
    
    var response = await request.send();
    if (response.statusCode == 200) {
      var responseBody = await response.stream.bytesToString();
      var data = json.decode(responseBody);
      return data['job_id'];
    }
    throw Exception('上传失败');
  }
  
  /// 执行OCR识别
  Future<Map<String, dynamic>> recognize(String jobId) async {
    final response = await http.post(
      Uri.parse('$_baseUrl/api/recognize/$jobId'),
    );
    
    if (response.statusCode == 200) {
      return json.decode(response.body);
    }
    throw Exception('识别失败');
  }
  
  /// 获取识别结果
  Future<Map<String, dynamic>> getResult(String jobId) async {
    final response = await http.get(
      Uri.parse('$_baseUrl/api/result/$jobId'),
    );
    
    if (response.statusCode == 200) {
      return json.decode(response.body);
    }
    throw Exception('获取结果失败');
  }
  
  /// 获取可视化图像URL
  String getResultImageUrl(String jobId) {
    return '$_baseUrl/api/image/$jobId';
  }
  
  /// 获取所有任务
  Future<List<dynamic>> listJobs() async {
    final response = await http.get(Uri.parse('$_baseUrl/api/jobs'));
    
    if (response.statusCode == 200) {
      var data = json.decode(response.body);
      return data['jobs'];
    }
    throw Exception('获取任务列表失败');
  }
}
EOF

# 创建主页面
cat > lib/screens/home_screen.dart << 'EOF'
import 'package:flutter/material.dart';
import 'package:file_picker/file_picker.dart';
import 'dart:io';
import '../services/api_service.dart';

class HomeScreen extends StatefulWidget {
  @override
  _HomeScreenState createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final ApiService _apiService = ApiService();
  bool _isUploading = false;
  String? _jobId;
  
  Future<void> _pickAndUploadFile() async {
    FilePickerResult? result = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['pdf', 'png', 'jpg', 'jpeg'],
    );
    
    if (result != null) {
      setState(() => _isUploading = true);
      
      try {
        File file = File(result.files.single.path!);
        String jobId = await _apiService.uploadFile(file);
        
        // 自动开始识别
        await _apiService.recognize(jobId);
        
        setState(() {
          _jobId = jobId;
          _isUploading = false;
        });
        
        // 跳转到结果页面
        Navigator.pushNamed(context, '/result', arguments: jobId);
        
      } catch (e) {
        setState(() => _isUploading = false);
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('处理失败: $e')),
        );
      }
    }
  }
  
  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('edocr2 OCR识别'),
      ),
      body: Center(
        child: _isUploading
            ? Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  CircularProgressIndicator(),
                  SizedBox(height: 20),
                  Text('正在处理...'),
                ],
              )
            : ElevatedButton.icon(
                onPressed: _pickAndUploadFile,
                icon: Icon(Icons.upload_file),
                label: Text('选择图纸'),
                style: ElevatedButton.styleFrom(
                  padding: EdgeInsets.symmetric(horizontal: 40, vertical: 20),
                ),
              ),
      ),
    );
  }
}
EOF

echo ""
echo "=========================================="
echo "✅ Flutter项目创建完成！"
echo "=========================================="
echo ""
echo "📂 项目路径: $(pwd)"
echo ""
echo "🚀 下一步:"
echo "   1. 启动Python API服务:"
echo "      cd .."
echo "      python api_server.py"
echo ""
echo "   2. 运行Flutter应用:"
echo "      cd flutter_app"
echo "      flutter run"
echo ""
echo "📱 支持的平台:"
echo "   - Windows:  flutter run -d windows"
echo "   - Android:  flutter run -d android"
echo "   - iOS:      flutter run -d ios (仅macOS)"
echo "   - Web:      flutter run -d chrome"
echo ""
echo "=========================================="
