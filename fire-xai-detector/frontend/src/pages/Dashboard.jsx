import { useEffect, useState } from 'react'
import { Flame, Zap, Eye, AlertTriangle, Loader2, Settings2 } from 'lucide-react'
import { useStore } from '../store/useStore'
import { analyzeImage, checkStatus } from '../utils/api'
import UploadZone from '../components/detection/UploadZone'
import DetectionPanel from '../components/detection/DetectionPanel'
import RiskPanel from '../components/detection/RiskPanel'
import XAIPanel from '../components/xai/XAIPanel'
import clsx from 'clsx'

const TABS = [
  { id: 'detection', label: 'Detection', icon: Flame },
  { id: 'risk',      label: 'Risk',      icon: AlertTriangle },
  { id: 'xai',       label: 'XAI',       icon: Eye },
]

export default function Dashboard() {
  const {
    selectedFile, result, limeResult, shapResult,
    loading, activeTab, runLime, runShap, error,
    setResult, setLoading, setError, setActiveTab,
    toggleLime, toggleShap, setApiStatus,
  } = useStore()

  const [fireConf, setFireConf] = useState(30)
  const [contextConf, setContextConf] = useState(30)
  const [limeSamples, setLimeSamples] = useState(150)
  const [shapSamples, setShapSamples] = useState(200)

  useEffect(() => {
    checkStatus()
      .then(setApiStatus)
      .catch(() => setApiStatus({ api: 'offline' }))
  }, [])

  const handleAnalyze = async () => {
    if (!selectedFile) return
    setLoading(true)
    setError(null)
    try {
      const data = await analyzeImage(selectedFile, runLime, runShap, fireConf / 100, contextConf / 100, limeSamples, shapSamples)
      setResult(data)
      setActiveTab('detection')
    } catch (e) {
      setError(e.response?.data?.detail || e.message || 'Analysis failed.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="max-w-7xl mx-auto px-5 py-8">
      <div className="grid grid-cols-1 lg:grid-cols-[400px_1fr] gap-6">
        <div className="space-y-4 lg:sticky lg:top-20 self-start">
          <div className="card">
            <h2 className="section-title mb-4">Image</h2>
            <UploadZone />
          </div>

          <div className="card space-y-5">
            <div className="flex items-center gap-2">
              <Settings2 size={16} className="text-muted" />
              <h2 className="section-title">Sensitivity</h2>
            </div>
            <ConfSlider
              label="Detection threshold"
              hint="Lower catches fainter fire but raises false alarms."
              value={fireConf} onChange={setFireConf}
            />
            <ConfSlider
              label="Context threshold"
              hint="Confidence needed for surrounding objects."
              value={contextConf} onChange={setContextConf}
            />
          </div>

          <div className="card space-y-5">
            <div>
              <div className="flex items-center gap-2">
                <Eye size={16} className="text-muted" />
                <h2 className="section-title">Explanations</h2>
              </div>
              <p className="caption mt-1">Slow on CPU. Keep sample counts low for speed.</p>
            </div>

            <Toggle checked={runLime} onChange={toggleLime} label="LIME" sublabel="Which regions mattered" />
            {runLime && (
              <ConfSlider label="LIME samples" value={limeSamples} onChange={setLimeSamples}
                min={50} max={500} step={50} showPct={false} hint="50 is fastest. 500 is most accurate." />
            )}

            <Toggle checked={runShap} onChange={toggleShap} label="SHAP" sublabel="Which pixels mattered" />
            {runShap && (
              <ConfSlider label="SHAP samples" value={shapSamples} onChange={setShapSamples}
                min={200} max={2000} step={100} showPct={false} hint="200 is fastest. 2000 is most detailed." />
            )}
          </div>

          {error && <div className="card bg-danger/10 text-danger text-[15px]">{error}</div>}

          <button
            onClick={handleAnalyze}
            disabled={!selectedFile || loading}
            className="btn-primary w-full h-[52px] flex items-center justify-center gap-2 text-[17px]"
          >
            {loading
              ? <><Loader2 size={18} className="animate-spin" /> Analyzing…</>
              : <><Zap size={18} /> Analyze</>}
          </button>
        </div>

        <div className="min-w-0">
          {result ? (
            <>
              <div role="tablist" className="flex gap-1 mb-5 p-1 rounded-[14px] bg-hairline/[0.06]">
                {TABS.map(({ id, label, icon: Icon }) => (
                  <button
                    key={id}
                    role="tab"
                    aria-selected={activeTab === id}
                    onClick={() => setActiveTab(id)}
                    className={clsx(
                      'flex-1 flex items-center justify-center gap-2 h-9 rounded-[11px] text-[15px] font-medium transition duration-200 ease-spring',
                      activeTab === id ? 'bg-surface text-label shadow-soft' : 'text-muted hover:text-label'
                    )}
                  >
                    <Icon size={15} />{label}
                  </button>
                ))}
              </div>
              {activeTab === 'detection' && <DetectionPanel ensemble={result.ensemble} context={result.context} annotatedB64={result.annotated_image_b64} annotatedMime={result.annotated_mime} originalB64={result.original_image_b64} originalMime={result.original_mime} vetoApplied={result.veto_applied} vetoReason={result.veto_reason} />}
              {activeTab === 'risk' && <RiskPanel risk={result.risk} />}
              {activeTab === 'xai' && <XAIPanel limeResult={limeResult} shapResult={shapResult} originalB64={result.original_image_b64} originalMime={result.original_mime} />}
            </>
          ) : (
            <div className="min-h-[420px] h-full grid place-items-center text-center px-6">
              <div>
                <span className="mx-auto mb-5 grid place-items-center w-16 h-16 rounded-full bg-hairline/[0.06] text-muted">
                  <Flame size={28} />
                </span>
                <p className="text-[22px] font-semibold tracking-tight">Ready when you are</p>
                <p className="text-muted text-[15px] mt-1">Add an image, then choose Analyze.</p>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function ConfSlider({ label, value, onChange, min = 1, max = 99, step = 1, showPct = true, hint }) {
  const pct = ((value - min) / (max - min)) * 100
  const fill = `linear-gradient(to right, rgb(var(--accent)) ${pct}%, rgb(var(--hairline) / 0.12) ${pct}%)`
  return (
    <div className="space-y-2.5">
      <div className="flex justify-between items-baseline">
        <span className="text-[15px]">{label}</span>
        <span className="text-[15px] font-semibold tabular-nums text-accent">{showPct ? `${value}%` : value}</span>
      </div>
      <input
        type="range" className="range" min={min} max={max} step={step} value={value}
        onChange={e => onChange(Number(e.target.value))}
        style={{ background: fill }}
        aria-label={label}
      />
      {hint && <p className="caption">{hint}</p>}
    </div>
  )
}

function Toggle({ checked, onChange, label, sublabel }) {
  return (
    <div className="flex items-center justify-between gap-4">
      <div>
        <p className="text-[15px]">{label}</p>
        <p className="caption">{sublabel}</p>
      </div>
      <button
        role="switch"
        aria-checked={checked}
        aria-label={label}
        onClick={onChange}
        className={`relative w-[51px] h-[31px] rounded-full shrink-0 transition-colors duration-200 ease-spring ${checked ? 'bg-ok' : 'bg-hairline/20'}`}
      >
        <span className={`absolute top-[2px] left-[2px] w-[27px] h-[27px] rounded-full bg-white shadow-md transition-transform duration-200 ease-spring ${checked ? 'translate-x-5' : ''}`} />
      </button>
    </div>
  )
}
