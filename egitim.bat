@echo off
rem TeeAI egitimi (runs\ppo\wide). Cift tikla. Durdurmak: Ctrl+C (turu bitirip kaydeder).
cd /d "%~dp0"
title TeeAI egitimi
set PYTHONIOENCODING=utf-8
chcp 65001 >nul

powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'tee[\/]ppo\.py' }) { exit 1 }"
if not errorlevel 1 goto basla
echo.
echo Egitim zaten calisiyor. Ayni anda iki egitim calismamali.
set CEVAP=h
set /p CEVAP=Calisani durdurup bu pencerede devam edeyim mi? (e/h): 
if /i not "%CEVAP%"=="e" goto son
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'tee[\/]ppo\.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"

:basla
echo.
set SAAT=0
set /p SAAT=Kac saat egitilsin? (bos birakirsan sen durdurana kadar): 
python -u tee\ppo.py --name wide --hours %SAAT%

:son
echo.
pause
