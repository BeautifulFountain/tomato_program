@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
if not exist .venv\Scripts\python.exe exit /b 1
.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 exit /b 1
.venv\Scripts\python.exe -m pip install ultralytics==8.4.246 numpy opencv-python matplotlib
