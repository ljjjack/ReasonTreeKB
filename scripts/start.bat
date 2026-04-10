@echo off
echo ========================================
echo   ReasonTreeKB Starting...
echo ========================================
echo.

cd /d C:\ReasonTreeKB

echo Installing dependencies...
pip install flask flask-cors PyPDF2

echo.
echo Starting web server...
echo Access at: http://localhost:5000
echo Press Ctrl+C to stop
echo.

python src\web_app_multidoc.py

pause