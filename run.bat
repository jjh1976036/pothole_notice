@echo off
echo ========================================
echo 포트홀 감지 시스템 실행
echo ========================================

REM Python 확인
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Python이 설치되어 있지 않습니다.
    echo https://www.python.org 에서 Python을 설치해주세요.
    pause
    exit /b 1
)

REM 빠른 시작 스크립트 실행
echo.
echo 시스템을 시작합니다...
python quick_start.py

pause