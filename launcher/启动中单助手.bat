@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

:START_LOOP
if exist "app.new\run.py" (
    echo [更新] 正在应用已校验的新版本...
    if exist "app.bak" rmdir /s /q "app.bak"
    if exist "app" move /y "app" "app.bak" >nul
    move /y "app.new" "app" >nul
    if exist ".pending_update" del /f /q ".pending_update"
    echo pending> ".just_updated"
)

"runtime\python.exe" "app\run.py" --mode live --config "config.json" %*
set "EXIT_CODE=%ERRORLEVEL%"

if "%EXIT_CODE%"=="42" (
    echo [更新] 正在重启以加载新版本...
    timeout /t 1 /nobreak >nul
    goto START_LOOP
)

if not "%EXIT_CODE%"=="0" (
    if exist ".just_updated" (
        if exist "app.bak\run.py" (
            echo [回滚] 检测到新版本启动异常，正在自动恢复上一稳定版本...
            del /f /q ".just_updated"
            if exist "app" rmdir /s /q "app"
            move /y "app.bak" "app" >nul
            goto START_LOOP
        )
    )
    echo.
    echo 程序异常退出 ^(错误码: %EXIT_CODE%^)，按任意键关闭窗口...
    pause >nul
)
