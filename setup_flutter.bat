@echo off
chcp 65001 >nul 2>&1
REM ============================================================
REM Flutter Project Creation Script for edocr2
REM Creates Flutter app in independent directory
REM ============================================================

echo ==========================================
echo edocr2 Flutter Project Setup
echo ==========================================

REM Check if Flutter is installed
where flutter >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Flutter is not installed
    echo Please install Flutter SDK first
    echo Guide: https://flutter.dev/docs/get-started/install/windows
    pause
    exit /b 1
)

echo [OK] Flutter is installed
flutter --version

REM Go to parent directory to create independent Flutter project
echo.
echo Creating Flutter project in parent directory...
cd ..

REM Create Flutter project
echo.
echo Running: flutter create edocr2_flutter
flutter create edocr2_flutter

cd edocr2_flutter

REM Add dependencies
echo.
echo Adding Flutter packages...
call flutter pub add http
call flutter pub add provider
call flutter pub add file_picker
call flutter pub add image_picker
call flutter pub add shared_preferences
call flutter pub add path_provider

REM Create directory structure
echo.
echo Creating directory structure...
mkdir lib\services 2>nul
mkdir lib\models 2>nul
mkdir lib\screens 2>nul
mkdir lib\widgets 2>nul
mkdir lib\utils 2>nul

echo.
echo ==========================================
echo [SUCCESS] Flutter project created!
echo ==========================================
echo.
echo Project Structure:
echo    %CD%\..\              (workspace root)
echo    +-- edocr2-main\      (Python backend)
echo    +-- edocr2_flutter\   (Flutter frontend) -- YOU ARE HERE
echo.
echo Next Steps:
echo.
echo    [Terminal 1 - Python Backend]
echo    cd %CD%\..\edocr2-main
echo    python api_server.py
echo.
echo    [Terminal 2 - Flutter Frontend]
echo    cd %CD%
echo    flutter run -d windows
echo.
echo Supported Platforms:
echo    - Windows:  flutter run -d windows
echo    - Android:  flutter run -d android
echo    - iOS:      flutter run -d ios (macOS only)
echo    - Web:      flutter run -d chrome
echo.
echo TIP: Frontend and backend are in separate directories
echo      for better version control and deployment
echo.
echo ==========================================

pause
