@echo off
setlocal

REM Pasta do projeto (onde está este .bat)
set "PROJECT_DIR=%~dp0"

REM InfluxDB
set "INFLUXD=C:\Program Files\InfluxData\influxdb\influxd.exe"

REM Venv (ajusta se necessário)
set "VENV_ACTIVATE=%PROJECT_DIR%.venv311\Scripts\activate.bat"

REM 1) InfluxDB em PowerShell separado
if exist "%INFLUXD%" (
  start "InfluxDB" powershell -NoExit -ExecutionPolicy Bypass -Command ^
    "& '%INFLUXD%'"
) else (
  echo [WARN] Nao encontrei: "%INFLUXD%"
)

REM 2) GUI (no terminal do .bat) com venv
cd /d "%PROJECT_DIR%"
if exist "%VENV_ACTIVATE%" (
  call "%VENV_ACTIVATE%"
) else (
  echo [WARN] Nao encontrei venv: "%VENV_ACTIVATE%"
)

python -m src.gui --fps 5 --gui-fps 25

endlocal
