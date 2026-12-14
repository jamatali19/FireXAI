/**
 * FireXAI Desktop – Electron Main Process
 * 
 * Responsibilities:
 *  1. Show a splash screen immediately on launch
 *  2. Find the correct Python interpreter (venv → system)
 *  3. Spawn the FastAPI backend as a child process
 *  4. Wait for the backend to be ready (port polling)
 *  5. Open the main window loaded from the built React frontend
 *  6. Kill the backend cleanly on quit
 *
 * Cross-platform: works on Linux and Windows.
 */

const { app, BrowserWindow, ipcMain, dialog, shell, Menu, nativeImage } = require('electron');
const path   = require('path');
const fs     = require('fs');
const http   = require('http');
const { spawn, execSync, spawnSync } = require('child_process');

const IS_WINDOWS = process.platform === 'win32';

// ─── Configuration ──────────────────────────────────────────────────────────
const API_HOST = '127.0.0.1';
const API_PORT = 8000;
const API_URL  = `http://${API_HOST}:${API_PORT}`;

// Is this a packaged (production) build or dev mode?
const IS_PACKAGED = app.isPackaged;

// Resolve paths depending on packaged vs dev
function resolveAppPath(...segments) {
  if (IS_PACKAGED) {
    // In production: resources are in process.resourcesPath/app/
    return path.join(process.resourcesPath, 'app', ...segments);
  } else {
    // In dev: relative to this file's directory, one level up
    return path.join(__dirname, '..', 'fire-xai-detector', ...segments);
  }
}

// ─── State ──────────────────────────────────────────────────────────────────
let splashWin   = null;
let mainWin     = null;
let tray        = null;
let backendProc = null;
let backendReady = false;

// ─── Splash Screen ──────────────────────────────────────────────────────────
function createSplash() {
  splashWin = new BrowserWindow({
    width: 520,
    height: 340,
    frame: false,
    transparent: true,
    alwaysOnTop: true,
    resizable: false,
    skipTaskbar: true,
    webPreferences: { nodeIntegration: false, contextIsolation: true },
  });
  splashWin.loadFile(path.join(__dirname, 'splash.html'));
  splashWin.center();
}

// ─── Main Application Window ─────────────────────────────────────────────────
function createMainWindow() {
  mainWin = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 1100,
    minHeight: 700,
    show: false,
    title: 'FireXAI – Explainable AI Fire & Smoke Detector',
    backgroundColor: '#0a0a0a',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      nodeIntegration: false,
      contextIsolation: true,
    },
    titleBarStyle: 'default',
    icon: path.join(__dirname, 'assets', 'icon.png'),
  });

  // Build the menu
  buildMenu();

  // Load the React frontend
  const frontendIndex = resolveAppPath('frontend', 'dist', 'index.html');
  if (fs.existsSync(frontendIndex)) {
    mainWin.loadFile(frontendIndex);
  } else {
    // Fallback: load from dev server (npm run dev must be running)
    mainWin.loadURL('http://localhost:3000');
  }

  mainWin.once('ready-to-show', () => {
    if (splashWin && !splashWin.isDestroyed()) {
      splashWin.destroy();
      splashWin = null;
    }
    mainWin.show();
    mainWin.focus();
  });

  mainWin.on('close', (e) => {
    if (process.platform !== 'darwin') return;
    e.preventDefault();
    mainWin.hide();
  });

  mainWin.on('closed', () => { mainWin = null; });

  // Open external links in system browser
  mainWin.webContents.setWindowOpenHandler(({ url }) => {
    shell.openExternal(url);
    return { action: 'deny' };
  });
}

// ─── Menu ────────────────────────────────────────────────────────────────────
function buildMenu() {
  const template = [
    {
      label: 'Application',
      submenu: [
        { label: 'About FireXAI', click: showAbout },
        { type: 'separator' },
        { label: 'Backend Status', click: showBackendStatus },
        { type: 'separator' },
        { label: 'Quit', accelerator: 'CmdOrCtrl+Q', click: () => app.quit() },
      ],
    },
    {
      label: 'View',
      submenu: [
        { role: 'reload' },
        { role: 'forceReload' },
        { type: 'separator' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { role: 'resetZoom' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
        { role: 'toggleDevTools' },
      ],
    },
    {
      label: 'Help',
      submenu: [
        { label: 'API Documentation', click: () => shell.openExternal(`${API_URL}/docs`) },
        { label: 'View Backend Logs', click: openLogsFolder },
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function showAbout() {
  dialog.showMessageBox(mainWin, {
    type: 'info',
    title: 'About FireXAI',
    message: 'FireXAI – Explainable AI Fire & Smoke Detector',
    detail: `Version: ${app.getVersion()}\n\nA multi-model ensemble detection system with LIME and SHAP explainability.\n\nModels: YOLOv8, YOLOv10, YOLO11, Custom SaadFireSmoke\nXAI: LIME + SHAP\nRisk Engine: Rule-based hazard scoring`,
    buttons: ['OK'],
  });
}

function showBackendStatus() {
  const status = backendReady
    ? `✅ Backend is ONLINE at ${API_URL}\nAPI Docs: ${API_URL}/docs`
    : '❌ Backend is starting up or offline. Please wait...';
  dialog.showMessageBox(mainWin, {
    type: 'info', title: 'Backend Status',
    message: 'FireXAI Backend', detail: status, buttons: ['OK'],
  });
}

function openLogsFolder() {
  shell.openPath(app.getPath('logs'));
}

// ─── Python Backend ──────────────────────────────────────────────────────────

/**
 * Locate the best Python interpreter.
 * Priority: venv > system python3/python.exe > system python
 * Handles both Windows (Scripts/python.exe) and Linux/Mac (bin/python3).
 */
function findPython() {
  // Check both backend/venv and top-level venv — path differs on Windows vs Unix
  const venvBin  = IS_WINDOWS ? 'Scripts' : 'bin';
  const venvExes = IS_WINDOWS ? ['python.exe', 'python3.exe'] : ['python3', 'python'];
  const venvDirs = [
    resolveAppPath('backend', 'venv', venvBin),
    resolveAppPath('venv', venvBin),
  ];

  for (const dir of venvDirs) {
    for (const exe of venvExes) {
      const candidate = path.join(dir, exe);
      if (fs.existsSync(candidate)) return candidate;
    }
  }

  // Try system Python
  const candidates = IS_WINDOWS
    ? ['python', 'python3', 'py']
    : ['python3', 'python'];

  for (const name of candidates) {
    try {
      const check = IS_WINDOWS ? `where ${name}` : `which ${name}`;
      execSync(check, { stdio: 'ignore' });
      return name;
    } catch (_) {}
  }
  return null;
}

function startBackend() {
  const pythonExec = findPython();
  if (!pythonExec) {
    dialog.showErrorBox(
      'Python Not Found',
      'FireXAI could not find a Python interpreter.\n\nPlease install Python 3.10+ and try again.'
    );
    app.quit();
    return;
  }

  const backendDir  = resolveAppPath('backend');
  const mainScript  = path.join(backendDir, 'main.py');

  console.log(`[FireXAI] Starting backend: ${pythonExec} ${mainScript}`);
  console.log(`[FireXAI] Backend dir: ${backendDir}`);

  // Ensure backend dir exists
  if (!fs.existsSync(mainScript)) {
    dialog.showErrorBox('Backend Missing', `Backend script not found:\n${mainScript}`);
    app.quit();
    return;
  }

  backendProc = spawn(pythonExec, [mainScript], {
    cwd: backendDir,
    env: {
      ...process.env,
      // Make sure the venv site-packages are on path
      PYTHONPATH: backendDir,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  backendProc.stdout.on('data', (d) => {
    const line = d.toString().trim();
    console.log(`[Backend] ${line}`);
    // Update splash status
    if (splashWin && !splashWin.isDestroyed()) {
      splashWin.webContents.executeJavaScript(
        `updateStatus(${JSON.stringify(line)})`
      ).catch(() => {});
    }
  });

  backendProc.stderr.on('data', (d) => {
    console.error(`[Backend ERR] ${d.toString().trim()}`);
  });

  backendProc.on('close', (code) => {
    console.log(`[FireXAI] Backend exited with code ${code}`);
    backendProc = null;
  });

  backendProc.on('error', (err) => {
    console.error('[FireXAI] Failed to start backend:', err);
    dialog.showErrorBox('Backend Error', `Failed to start the AI engine:\n${err.message}`);
  });
}

/**
 * Poll the backend /status endpoint until it responds or timeout.
 */
function waitForBackend(maxAttempts = 120, interval = 1000) {
  return new Promise((resolve, reject) => {
    let attempts = 0;
    const check = () => {
      attempts++;
      const req = http.get(`${API_URL}/status`, (res) => {
        if (res.statusCode === 200) {
          backendReady = true;
          resolve();
        } else {
          retry();
        }
      });
      req.on('error', retry);
      req.setTimeout(900, () => { req.destroy(); retry(); });
    };

    const retry = () => {
      if (attempts >= maxAttempts) {
        reject(new Error(`Backend did not respond after ${maxAttempts} attempts.`));
      } else {
        setTimeout(check, interval);
      }
    };
    check();
  });
}

function killBackend() {
  if (backendProc) {
    console.log('[FireXAI] Killing backend process...');
    if (IS_WINDOWS) {
      // On Windows, kill the entire process tree (uvicorn spawns workers)
      try {
        spawnSync('taskkill', ['/pid', String(backendProc.pid), '/f', '/t'], { stdio: 'ignore' });
      } catch (_) {
        backendProc.kill();
      }
    } else {
      backendProc.kill('SIGTERM');
      // Force kill after 3s if still running
      setTimeout(() => {
        if (backendProc) {
          try { backendProc.kill('SIGKILL'); } catch (_) {}
        }
      }, 3000);
    }
    backendProc = null;
  }
}

// ─── IPC Handlers ────────────────────────────────────────────────────────────
ipcMain.handle('get-api-url', () => API_URL);
ipcMain.handle('backend-status', () => ({ ready: backendReady, url: API_URL }));

// ─── App Lifecycle ────────────────────────────────────────────────────────────
app.whenReady().then(async () => {
  createSplash();

  // Short delay so the splash renders
  await new Promise(r => setTimeout(r, 300));

  // Start the Python backend
  startBackend();

  // Wait for it to be ready
  try {
    await waitForBackend(180, 1000); // 3 minute max wait (models take time to load)
    console.log('[FireXAI] Backend is ready!');
  } catch (err) {
    dialog.showErrorBox(
      'Backend Startup Failed',
      `The AI backend failed to start:\n${err.message}\n\nPlease check that all model files are present.`
    );
    app.quit();
    return;
  }

  createMainWindow();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

app.on('activate', () => {
  if (mainWin === null) createMainWindow();
  else mainWin.show();
});

app.on('before-quit', () => {
  killBackend();
});

app.on('will-quit', () => {
  killBackend();
});
