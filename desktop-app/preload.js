/**
 * Preload script – securely exposes a limited API to the renderer process
 */
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electronAPI', {
  getApiUrl:      () => ipcRenderer.invoke('get-api-url'),
  backendStatus:  () => ipcRenderer.invoke('backend-status'),
});
