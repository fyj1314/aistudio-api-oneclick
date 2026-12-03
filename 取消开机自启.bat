@echo off
chcp 65001 >nul 2>&1
setlocal

echo [aistudio-api] 正在移除开机自启...
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Google 号池网关.lnk"
if exist "%STARTUP%" (
    del /f /q "%STARTUP%"
    echo [aistudio-api] 已取消开机自启，下次登录不会自动启动。
) else (
    echo [aistudio-api] 当前未设置开机自启，无需处理。
)
echo.
pause
