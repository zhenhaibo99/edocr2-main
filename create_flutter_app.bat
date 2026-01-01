@echo off
chcp 65001 >nul 2>&1
REM ============================================================
REM Flutter项目快速创建脚本 (Windows版本)
REM 在独立目录创建Flutter项目
REM ============================================================

echo ==========================================
echo edocr2 Flutter椤圭洰鍒涘缓鍚戝
echo ==========================================

REM 妫€鏌lutter鏄惁瀹夎
where flutter >nul 2>nul
if %errorlevel% neq 0 (
    echo X Flutter鏈畨瑁咃紝璇峰厛瀹夎Flutter SDK
    echo 瀹夎鎸囧崡: https://flutter.dev/docs/get-started/install/windows
    pause
    exit /b 1
)

echo Flutter宸插畨瑁
flutter --version

REM 杩斿洖鐖剁洰褰曞垱寤篎lutter椤圭洰锛堢嫭绔嬬洰褰曪級
echo.
echo 鍦ㄧ埗鐩綍鍒涘缓鐙珛Flutter椤圭洰...
cd ..

REM 鍒涘缓Flutter椤圭洰
flutter create edocr2_flutter

cd edocr2_flutter

REM 娣诲姞渚濊禆
echo.
echo 娣诲姞渚濊禆鍖...
call flutter pub add http
call flutter pub add provider
call flutter pub add file_picker
call flutter pub add image_picker
call flutter pub add shared_preferences
call flutter pub add path_provider

REM 鍒涘缓鐩綍缁撴瀯
echo.
echo 鍒涘缓鐩綍缁撴瀯...
mkdir lib\services 2>nul
mkdir lib\models 2>nul
mkdir lib\screens 2>nul
mkdir lib\widgets 2>nul
mkdir lib\utils 2>nul

echo.
echo ==========================================
echo Flutter椤圭洰鍒涘缓瀹屾垚锛
echo ==========================================
echo.
echo 椤圭洰缁撴瀯:
echo    %CD%\..\              (宸ヤ綔绌洪棿)
echo    +-- edocr2-main\      (Python鍚庣)
echo    +-- edocr2_flutter\   (Flutter鍓嶇) -- 褰撳墠鐩綍
echo.
echo 涓嬩竴姝:
echo.
echo    [缁堢1 - Python鍚庣]
echo    cd %CD%\..\edocr2-main
echo    python api_server.py
echo.
echo    [缁堢2 - Flutter鍓嶇]
echo    cd %CD%
echo    flutter run -d windows
echo.
echo 鏀寔鐨勫钩鍙:
echo    - Windows:  flutter run -d windows
echo    - Android:  flutter run -d android
echo    - iOS:      flutter run -d ios (浠卪acOS)
echo    - Web:      flutter run -d chrome
echo.
echo 鎻愮ず: 鍓嶅悗绔嫭绔嬬洰褰曪紝渚夸簬鐗堟湰鎺у埗鍜岄儴缃
echo.
echo ==========================================

pause
