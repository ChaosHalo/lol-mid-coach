@echo off
chcp 65001 >nul
cd /d "%~dp0"
call "%~dp0启动中单助手.bat" --mode demo %*
