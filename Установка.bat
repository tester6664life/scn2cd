@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python не найден. Установите Python 3.11 или 3.12 с сайта python.org
  echo и поставьте галочку "Add python.exe to PATH". Потом запустите этот файл снова.
  pause
  exit /b 1
)
echo Ставлю нужные библиотеки. Нужен интернет, это делается один раз.
py -3 -m pip install --upgrade pip
py -3 -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Не получилось. Проверьте интернет и пришлите разработчику текст выше.
  pause
  exit /b 1
)
echo.
echo Готово. Теперь запускайте "Запуск.bat".
pause
