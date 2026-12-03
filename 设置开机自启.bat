@echo off
chcp 65001 >nul 2>&1
setlocal
cd /d "%~dp0"

echo [aistudio-api] 正在将 "Google 号池网关" 添加到 Windows 开机启动项...
echo   如不想自启，随时运行「取消开机自启.bat」即可移除。
echo.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\create-desktop-shortcut.ps1" -AutoStart

if errorlevel 1 (
    echo.
    echo [aistudio-api] 设置失败，可按 Win+R 输入 shell:startup 后手动把快捷方式拖入该文件夹。
) else (
    echo.
    echo [aistudio-api] 已开启开机自启。
)
echo.
pause
