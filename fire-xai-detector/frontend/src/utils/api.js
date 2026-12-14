import axios from 'axios'

// When running inside Electron (file:// protocol), there is no dev proxy.
// Connect directly to the local FastAPI backend.
const isElectron = window.location.protocol === 'file:'
const BASE_URL = isElectron ? 'http://localhost:8000' : '/api'

const api = axios.create({ baseURL: BASE_URL })

export const checkStatus = () => api.get('/status').then(r => r.data)

export const analyzeImage = async (
  file, runLime, runShap,
  fireConf = 0.30, contextConf = 0.30,
  limeSamples = 150, shapSamples = 500
) => {
  const form = new FormData()
  form.append('file', file)
  form.append('run_lime', runLime ? '1' : '0')
  form.append('run_shap', runShap ? '1' : '0')
  form.append('fire_conf', String(fireConf))
  form.append('context_conf', String(contextConf))
  form.append('lime_samples', String(limeSamples))
  form.append('shap_samples', String(shapSamples))
  const res = await api.post('/analyze', form)
  return res.data
}

export const detectOnly = async (file, fireConf = 0.30, contextConf = 0.30) => {
  const form = new FormData()
  form.append('file', file)
  form.append('fire_conf', String(fireConf))
  form.append('context_conf', String(contextConf))
  const res = await api.post('/detect', form)
  return res.data
}

export const explainLime = async (file, limeSamples = 150) => {
  const form = new FormData()
  form.append('file', file)
  form.append('lime_samples', String(limeSamples))
  const res = await api.post('/explain/lime', form)
  return res.data
}

export const explainShap = async (file, shapSamples = 500) => {
  const form = new FormData()
  form.append('file', file)
  form.append('shap_samples', String(shapSamples))
  const res = await api.post('/explain/shap', form)
  return res.data
}
