@echo off
chcp 65001 >nul 2>&1
setlocal
cd /d "%~dp0"

echo [aistudio-api] 正在创建桌面快捷方式: Google 号池网关 ...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\create-desktop-shortcut.ps1"

if errorlevel 1 (
    echo.
    echo [aistudio-api] 创建失败，可手动右键 start.bat 发送到桌面快捷方式。
) else (
    echo.
    echo [aistudio-api] 完成！以后直接双击桌面 "Google 号池网关" 即可启动。
)
echo.
pause
