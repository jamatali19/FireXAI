import { create } from 'zustand'

export const useStore = create((set) => ({
  // Upload
  selectedFile: null,
  previewUrl: null,

  // Results
  result: null,
  limeResult: null,
  shapResult: null,

  // UI state
  loading: false,
  activeTab: 'detection', // 'detection' | 'lime' | 'shap' | 'risk'
  runLime: false,
  runShap: false,
  error: null,
  apiStatus: null,

  // Actions
  setFile: (file) => set((state) => {
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl)
    const url = file ? URL.createObjectURL(file) : null
    return { selectedFile: file, previewUrl: url, result: null, limeResult: null, shapResult: null, error: null }
  }),

  setResult: (result) => set({
    result,
    limeResult: result?.lime ?? null,
    shapResult: result?.shap ?? null,
  }),

  setLoading: (loading) => set({ loading }),
  setError: (error) => set({ error }),
  setActiveTab: (tab) => set({ activeTab: tab }),
  toggleLime: () => set((s) => ({ runLime: !s.runLime })),
  toggleShap: () => set((s) => ({ runShap: !s.runShap })),
  setApiStatus: (apiStatus) => set({ apiStatus }),
  reset: () => set((state) => {
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl)
    return { selectedFile: null, previewUrl: null, result: null, limeResult: null, shapResult: null, error: null }
  }),
}))
