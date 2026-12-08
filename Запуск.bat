@echo off
chcp 65001 >nul
cd /d "%~dp0"
where pyw >nul 2>nul
if errorlevel 1 (
  echo Python не найден. Установите Python 3.11 или 3.12 с сайта python.org
  echo и поставьте галочку "Add python.exe to PATH". Потом запустите "Установка.bat".
  pause
  exit /b 1
)
start "" pyw -3 scan2dxf_app.py %*
