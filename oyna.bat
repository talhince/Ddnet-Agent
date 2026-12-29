@echo off
chcp 65001 >nul
cd /d "%~dp0"
set MAP=Dandelinux
set /p MAP="Harita adı (boş bırak: Dandelinux; örnek: VampEz1, MikuEasy): "
python tee/tools/ddbot.py --map "%MAP%" --game
pause
