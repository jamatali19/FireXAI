@echo off
REM =============================================================================
REM FireXAI Desktop – Windows Setup Script
REM Run this ONCE to install all dependencies and create the desktop shortcut.
REM =============================================================================

setlocal EnableDelayedExpansion

SET "SCRIPT_DIR=%~dp0"
SET "PROJECT_ROOT=%SCRIPT_DIR%.."
SET "FIRE_XAI_DIR=%PROJECT_ROOT%\fire-xai-detector"
SET "FRONTEND_DIR=%FIRE_XAI_DIR%\frontend"

echo.
echo ============================================================
echo      Fire  FireXAI Desktop - Windows Setup
echo ============================================================
echo.

REM ── Check Node.js ─────────────────────────────────────────────────────────
node --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo  ERROR: Node.js not found. Please install from https://nodejs.org
    pause
    exit /b 1
)
FOR /F "tokens=*" %%i IN ('node --version') DO SET NODE_VER=%%i
echo  OK  Node.js %NODE_VER% detected

REM ── Check Python ──────────────────────────────────────────────────────────
IF EXIST "%FIRE_XAI_DIR%\backend\venv\Scripts\python.exe" (
    FOR /F "tokens=*" %%i IN ('"%FIRE_XAI_DIR%\backend\venv\Scripts\python.exe" --version') DO SET PY_VER=%%i
    echo  OK  Backend Python venv: %PY_VER%
) ELSE IF EXIST "%FIRE_XAI_DIR%\venv\Scripts\python.exe" (
    FOR /F "tokens=*" %%i IN ('"%FIRE_XAI_DIR%\venv\Scripts\python.exe" --version') DO SET PY_VER=%%i
    echo  OK  Python venv: %PY_VER%
) ELSE (
    python --version >nul 2>&1
    IF ERRORLEVEL 1 (
        echo  WARN: Python not found. The AI backend will not work.
    ) ELSE (
        FOR /F "tokens=*" %%i IN ('python --version') DO SET PY_VER=%%i
        echo  OK  %PY_VER% found
    )
)

REM ── Install Electron Dependencies ─────────────────────────────────────────
echo.
echo  Installing Electron dependencies (this downloads ~150MB, please wait)...
pushd "%SCRIPT_DIR%"
call npm install
IF ERRORLEVEL 1 (
    echo  ERROR: npm install failed.
    pause
    exit /b 1
)
echo  OK  Electron installed
popd

REM ── Build React Frontend ──────────────────────────────────────────────────
echo.
echo  Building React frontend...
pushd "%FRONTEND_DIR%"
call npm install
call npm run build
IF ERRORLEVEL 1 (
    echo  ERROR: Frontend build failed.
    pause
    exit /b 1
)
echo  OK  Frontend built
popd

REM ── Create Desktop Shortcut ───────────────────────────────────────────────
echo.
echo  Creating desktop shortcut...

REM Create a VBScript to make a proper Windows shortcut (.lnk)
SET "VBS_FILE=%TEMP%\create_shortcut.vbs"
SET "SHORTCUT_PATH=%USERPROFILE%\Desktop\FireXAI Detector.lnk"
SET "TARGET=%SCRIPT_DIR%launch.bat"
SET "ICON=%SCRIPT_DIR%assets\icon.ico"

echo Set oWS = WScript.CreateObject("WScript.Shell")                    > "%VBS_FILE%"
echo sLinkFile = "%SHORTCUT_PATH%"                                      >> "%VBS_FILE%"
echo Set oLink = oWS.CreateShortcut(sLinkFile)                         >> "%VBS_FILE%"
echo oLink.TargetPath = "%TARGET%"                                      >> "%VBS_FILE%"
echo oLink.WorkingDirectory = "%SCRIPT_DIR%"                            >> "%VBS_FILE%"
echo oLink.Description = "FireXAI - Explainable AI Fire & Smoke Detector" >> "%VBS_FILE%"
echo oLink.IconLocation = "%ICON%"                                      >> "%VBS_FILE%"
echo oLink.WindowStyle = 7                                              >> "%VBS_FILE%"
echo oLink.Save                                                         >> "%VBS_FILE%"
cscript /nologo "%VBS_FILE%"
del "%VBS_FILE%"

IF EXIST "%SHORTCUT_PATH%" (
    echo  OK  Desktop shortcut created: %SHORTCUT_PATH%
) ELSE (
    echo  NOTE: Shortcut creation skipped - you can run launch.bat directly
)

REM ── Done ──────────────────────────────────────────────────────────────────
echo.
echo ============================================================
echo               Setup Complete!
echo ============================================================
echo.
echo  You can now launch FireXAI by:
echo    - Double-clicking "FireXAI Detector" on your Desktop
echo    - Running: %SCRIPT_DIR%launch.bat
echo.
pause
