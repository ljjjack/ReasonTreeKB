@echo off
chcp 65001 >nul
title ReasonTreeKB - 安装程序

echo ========================================
echo   ReasonTreeKB 安装程序
echo ========================================
echo.

echo 检查Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python未安装，请先安装Python 3.8+
    pause
    exit /b 1
)
echo ✅ Python已安装: 
python --version

echo.
echo 创建虚拟环境...
python -m venv venv

echo 激活虚拟环境...
call venv\Scripts\activate.bat

echo 升级pip...
python -m pip install --upgrade pip

echo 安装依赖...
pip install -r requirements.txt

echo.
echo 创建必要目录...
mkdir kb_workspace 2>nul
mkdir uploads 2>nul
mkdir templates 2>nul

echo.
echo ========================================
echo   安装完成！
echo ========================================
echo.
echo 请配置模型路径后运行: scripts\start.bat
echo.
pause