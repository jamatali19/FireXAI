@echo off
REM =============================================================================
REM FireXAI Desktop Launcher for Windows
REM Double-click this file to launch the application.
REM =============================================================================

setlocal EnableDelayedExpansion

SET "SCRIPT_DIR=%~dp0"
SET "PROJECT_ROOT=%SCRIPT_DIR%.."
SET "FIRE_XAI_DIR=%PROJECT_ROOT%\fire-xai-detector"
SET "FRONTEND_DIR=%FIRE_XAI_DIR%\frontend"

echo [FireXAI] Starting launcher...

REM ── Build frontend if dist is missing ───────────────────────────────────────
IF NOT EXIST "%FRONTEND_DIR%\dist\index.html" (
    echo [FireXAI] Building React frontend...
    pushd "%FRONTEND_DIR%"
    call npm install
    call npm run build
    popd
)

REM ── Install Electron if missing ─────────────────────────────────────────────
IF NOT EXIST "%SCRIPT_DIR%node_modules\electron" (
    echo [FireXAI] Installing Electron...
    pushd "%SCRIPT_DIR%"
    call npm install
    popd
)

REM ── Launch Electron (hidden window so no terminal flashes) ──────────────────
pushd "%SCRIPT_DIR%"
start "" /B npx electron .
popd
