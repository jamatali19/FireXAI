# FireXAI Desktop Application

> **Click-to-run** desktop app for the FireXAI fire & smoke detection system.  
> No terminal stays open. Works on **Linux** and **Windows**.

---

## What Happens When You Launch

1. 🔥 A **splash screen** appears with a fire animation
2. 🤖 The **FastAPI AI backend** starts silently in the background
3. ⏳ All 4 YOLO models load (YOLOv8, YOLOv10, YOLO11, Custom) — 30–120 sec
4. 🖥️ The **full XAI dashboard** opens in a native window
5. 🛑 When you close the app, the backend shuts down cleanly

---

## First-Time Setup

### Linux
```bash
cd "/home/fawad/Desktop/saad Data and code/desktop-app"
bash setup.sh
```

### Windows
Double-click `setup.bat` in this folder, or run in Command Prompt:
```bat
setup.bat
```

> ⚠️ **Why does install take so long?**  
> `npm install` downloads the Electron binary (~150 MB). This only happens **once**.  
> After that, launching the app is instant.

---

## How to Launch (after setup)

| Platform | Method | How |
|----------|--------|-----|
| Linux | Desktop shortcut | Double-click **FireXAI Detector** on desktop |
| Linux | App menu | Search "FireXAI" in GNOME/KDE app menu |
| Linux | Terminal | `bash launch.sh` |
| Windows | Desktop shortcut | Double-click **FireXAI Detector.lnk** on desktop |
| Windows | Direct | Double-click `launch.bat` |

---

## Build a Distributable Package (Optional)

Create a proper installer that you can ship to clients:

```bash
# AppImage + .deb for Linux
npm run build:linux

# .exe installer for Windows
npm run build:win

# Both at once
npm run build:all
```

Output goes to `dist-electron/`.

---

## File Structure

```
desktop-app/
├── main.js          ← Electron main process (backend launcher + window)
├── preload.js       ← Secure IPC bridge
├── splash.html      ← Loading animation screen
├── package.json     ← Electron + electron-builder config
├── launch.sh        ← Linux launcher (double-click or run)
├── launch.bat       ← Windows launcher (double-click)
├── setup.sh         ← Linux first-time setup
├── setup.bat        ← Windows first-time setup
├── FireXAI.desktop  ← Linux desktop entry
└── assets/
    ├── icon.png     ← App icon (Linux)
    └── icon.ico     ← App icon (Windows)
```

---

## Troubleshooting

| Problem | Solution |
|---------|---------|
| Splash screen stuck >2 min | Models are loading — this is normal for first run |
| "Python not found" error | Make sure `fire-xai-detector/venv/` exists with Python |
| Desktop icon won't open (Linux) | Right-click → **Allow Launching** |
| App opens but shows blank page | Run `npm run build` inside `frontend/` first |
| Backend port 8000 already in use | Kill any existing `python main.py` process |
