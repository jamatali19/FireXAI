import { Flame, Wind, CheckCircle, AlertCircle, Users, ChevronDown, ChevronUp } from 'lucide-react'
import { useState } from 'react'
import { confidenceColor } from '../../utils/severity'

const VERDICT_CONFIG = {
  STRONG:    { tone: 'text-danger', consensus: 'Unanimous consensus', title: 'Unanimous consensus (Strong)', note: 'At least 80% of models agree on the same region.' },
  CONFIRMED: { tone: 'text-danger', consensus: 'Majority consensus',  title: 'Majority consensus (Confirmed)', note: '60%–79% of models agree on the same region.' },
  POSSIBLE:  { tone: 'text-warn',   consensus: 'Minimum consensus',   title: 'Minimum consensus (Possible)', note: 'Minimum multi-model threshold met. Treat as uncertain.' },
  NONE:      { tone: 'text-ok',     consensus: 'No consensus',        title: 'No threat detected', note: 'Nothing above the threshold.' },
}

const FIRE_LABELS  = new Set(['fire', 'flame', 'wildfire', '火'])
const SMOKE_LABELS = new Set(['smoke', 'smog', 'haze', 'fumes', '烟'])

function formatModelName(name) {
  return name
    .replace(/_/g, ' ')
    .replace('yolov10', 'YOLOv10')
    .replace('yolov8', 'YOLOv8')
    .replace('yolo11', 'YOLO11')
    .replace('yolo26x', 'YOLO26x')
    .replace('firedetect', 'FireDetect')
    .replace('fire smoke', 'Fire+Smoke')
    .replace('nano', 'Nano')
    .replace('large', 'Large')
    .replace(/\b\w/g, c => c.toUpperCase())
}

function ConfidenceRing({ value, tone }) {
  const r = 28
  const c = 2 * Math.PI * r
  const v = Math.max(0, Math.min(1, value))
  return (
    <div className={`relative w-[72px] h-[72px] shrink-0 ${tone}`}>
      <svg viewBox="0 0 72 72" className="w-full h-full -rotate-90">
        <circle cx="36" cy="36" r={r} fill="none" stroke="currentColor" strokeOpacity="0.15" strokeWidth="6" />
        <circle cx="36" cy="36" r={r} fill="none" stroke="currentColor" strokeWidth="6" strokeLinecap="round"
          strokeDasharray={c} strokeDashoffset={c * (1 - v)}
          className="transition-[stroke-dashoffset] duration-700 ease-spring" />
      </svg>
      <span className="absolute inset-0 grid place-items-center text-[15px] font-semibold tabular-nums text-label">
        {Math.round(v * 100)}%
      </span>
    </div>
  )
}

function ModelVoteList({ confirmedBy, allVoterNames }) {
  const votedSet = new Set(confirmedBy)
  const silent = (allVoterNames || []).filter(n => !votedSet.has(n))
  return (
    <div className="mt-2 space-y-1.5">
      {confirmedBy.map((name, i) => (
        <div key={i} className="flex items-center gap-2 text-[13px]">
          <span className="w-2 h-2 rounded-full bg-ok shrink-0" />
          <span className="font-medium">{formatModelName(name)}</span>
          <span className="text-muted">voted yes</span>
        </div>
      ))}
      {silent.map((name, i) => (
        <div key={i} className="flex items-center gap-2 text-[13px]">
          <span className="w-2 h-2 rounded-full bg-hairline/25 shrink-0" />
          <span className="text-muted">{formatModelName(name)}</span>
          <span className="text-muted/70">no detection</span>
        </div>
      ))}
    </div>
  )
}

function DetectionRow({ d, allVoterNames }) {
  const [expanded, setExpanded] = useState(false)
  const isEnsemble = d.source === 'ensemble'
  const ratio = d.total_voters ? d.vote_count / d.total_voters : 0
  const badgeTone = ratio >= 0.75 ? 'bg-danger/15 text-danger' : ratio >= 0.5 ? 'bg-accent/15 text-accent' : 'bg-warn/15 text-warn'
  const barTone = d.confidence >= 0.75 ? 'bg-danger' : d.confidence >= 0.5 ? 'bg-accent' : 'bg-warn'

  return (
    <div className="py-3 border-b border-hairline/10 last:border-0 last:pb-0 first:pt-0">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <span className="capitalize font-medium text-[15px]">{d.label}</span>
          {isEnsemble && d.vote_count != null && (
            <button
              onClick={() => setExpanded(e => !e)}
              aria-expanded={expanded}
              className={`badge gap-1 transition active:scale-95 ${badgeTone}`}
            >
              <Users size={11} />
              {d.vote_count}/{d.total_voters}
              {expanded ? <ChevronUp size={11} /> : <ChevronDown size={11} />}
            </button>
          )}
          {d.source === 'context_model' && <span className="badge bg-hairline/[0.06] text-muted">Context</span>}
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <div className="w-20 h-1.5 rounded-full bg-hairline/10 overflow-hidden">
            <div className={`h-full rounded-full ${barTone}`} style={{ width: `${d.confidence * 100}%` }} />
          </div>
          <span className={`font-semibold text-[15px] w-14 text-right tabular-nums ${confidenceColor(d.confidence)}`}>
            {(d.confidence * 100).toFixed(1)}%
          </span>
        </div>
      </div>

      {expanded && isEnsemble && d.confirmed_by && (
        <div className="mt-3 rounded-2xl bg-hairline/[0.04] p-4">
          <p className="text-[13px] font-medium">Model votes</p>
          <ModelVoteList confirmedBy={d.confirmed_by} allVoterNames={allVoterNames} />
          {d.raw_confidence != null && (
            <p className="caption mt-3">
              Raw average {(d.raw_confidence * 100).toFixed(1)}%, boosted to {(d.confidence * 100).toFixed(1)}%.
            </p>
          )}
        </div>
      )}
    </div>
  )
}

export default function DetectionPanel({ ensemble, context, annotatedB64, annotatedMime, vetoApplied, vetoReason }) {
  const fire = ensemble || {}
  const ensembleDets = fire?.detections || []
  const allDetections = [...ensembleDets, ...(context?.detections || [])]
  const verdict = fire?.verdict || 'NONE'
  const cfg = VERDICT_CONFIG[verdict] || VERDICT_CONFIG.NONE
  const suppressed = fire?.suppressed_count || 0
  const modelsActive = fire?.models_active || 0
  const singleModel = modelsActive <= 1 && verdict !== 'NONE'

  const fireConf = Math.max(
    0,
    ...ensembleDets.filter(d => FIRE_LABELS.has(d.label?.toLowerCase())).map(d => d.confidence || 0)
  )
  const smokeConf = Math.max(
    0,
    ...ensembleDets.filter(d => SMOKE_LABELS.has(d.label?.toLowerCase())).map(d => d.confidence || 0)
  )

  const allVoterNames = [...new Set(ensembleDets.flatMap(d => d.confirmed_by || []))]

  const annotatedSrc = annotatedB64 ? `data:${annotatedMime || 'image/png'};base64,${annotatedB64}` : null

  // Honest wording: one model cannot "agree" with itself.
  const title = singleModel ? 'Detected by one model' : cfg.title
  const note = singleModel ? 'Not cross-checked by other models. Treat with caution.' : cfg.note
  const tone = singleModel ? 'text-warn' : cfg.tone

  return (
    <div className="space-y-4">
      {annotatedSrc && (
        <div className="rounded-card overflow-hidden bg-black shadow-soft flex items-center justify-center" style={{ maxHeight: 520 }}>
          <img src={annotatedSrc} alt="Detection result"
            style={{ maxHeight: 520, width: 'auto', maxWidth: '100%', objectFit: 'contain', display: 'block' }} />
        </div>
      )}

      {vetoApplied && vetoReason && (
        <div className="card bg-warn/10 ring-1 ring-warn/25 flex items-start gap-3">
          <AlertCircle size={18} className="text-warn shrink-0 mt-0.5" />
          <div className="min-w-0">
            <p className="text-[15px] font-semibold text-warn">Suppression filter applied</p>
            <p className="caption mt-0.5 text-label/80">{vetoReason}</p>
          </div>
        </div>
      )}

      <div className="card flex items-center gap-4">
        {verdict === 'NONE' || !(fire?.ensemble_conf > 0) ? (
          <span className={`grid place-items-center w-[72px] h-[72px] rounded-full shrink-0 bg-hairline/[0.06] ${tone}`}>
            {verdict === 'NONE' ? <CheckCircle size={34} /> : <AlertCircle size={34} />}
          </span>
        ) : (
          <ConfidenceRing value={fire.ensemble_conf} tone={tone} />
        )}
        <div className="min-w-0 flex-1">
          <p className="text-[20px] font-semibold tracking-tight">{title}</p>
          <p className="text-muted text-[15px]">{note}</p>
          <p className="caption mt-1.5 flex flex-wrap items-center gap-3">
            <span className="flex items-center gap-1"><Users size={12} />{modelsActive} {modelsActive === 1 ? 'model' : 'models'} voting</span>
            {verdict !== 'NONE' && (
              <span>Consensus: {fire?.consensus_tier || cfg.consensus}</span>
            )}
            {fire?.ensemble_conf > 0 && (
              <span>Top confidence: {(fire.ensemble_conf * 100).toFixed(1)}%</span>
            )}
            {suppressed > 0 && <span>{suppressed} suppressed</span>}
          </p>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <Stat icon={<Flame size={20} className="text-danger" />} label="Fire"
          highlight={fire?.has_fire} tint="bg-danger/10"
          value={fire?.has_fire ? `${((fireConf || fire.ensemble_conf) * 100).toFixed(1)}%` : 'Not detected'} />
        <Stat icon={<Wind size={20} className="text-muted" />} label="Smoke"
          highlight={fire?.has_smoke} tint="bg-hairline/[0.06]"
          value={fire?.has_smoke ? `${((smokeConf || fire.ensemble_conf) * 100).toFixed(1)}%` : 'Not detected'} />
      </div>

      {allVoterNames.length > 0 && (
        <div className="card">
          <h3 className="section-title mb-3">Models voting</h3>
          <div className="flex flex-wrap gap-2">
            {allVoterNames.map((name, i) => (
              <span key={i} className="badge gap-1.5 bg-hairline/[0.06]">
                <span className="w-1.5 h-1.5 rounded-full bg-ok" />{formatModelName(name)}
              </span>
            ))}
            <span className="badge gap-1.5 bg-hairline/[0.06] text-muted">
              <span className="w-1.5 h-1.5 rounded-full bg-accent" />Context (scene only)
            </span>
          </div>
        </div>
      )}

      {modelsActive > 1 && (
        <div className="card space-y-1.5">
          <h3 className="section-title">How the models decided</h3>
          {verdict === 'NONE' && suppressed > 0 && (
            <p className="text-[15px] text-muted">{suppressed} detection{suppressed !== 1 ? 's were' : ' was'} found by single models but dropped because fewer than two agreed on the same region.</p>
          )}
          {verdict === 'NONE' && suppressed === 0 && <p className="text-[15px] text-muted">No model found fire or smoke above the threshold.</p>}
          {verdict === 'POSSIBLE' && <p className="text-[15px] text-muted">Minimum votes met, but not a clear majority.</p>}
          {verdict === 'CONFIRMED' && <p className="text-[15px] text-muted">A majority of models agreed on the same region. Confidence boosted 20%.</p>}
          {verdict === 'STRONG' && <p className="text-[15px] text-muted">At least 80% of models agreed. Confidence boosted 35% (capped at 98%).</p>}
        </div>
      )}

      {allDetections.length > 0 ? (
        <div className="card">
          <h3 className="section-title mb-4">Detections</h3>
          {allDetections.map((d, i) => <DetectionRow key={i} d={d} allVoterNames={allVoterNames} />)}
        </div>
      ) : (
        <div className="card text-center py-8">
          <p className="text-[17px] font-semibold">No confirmed detections</p>
          {suppressed > 0 && (
            <p className="caption mt-1">{suppressed} single-model detection{suppressed !== 1 ? 's were' : ' was'} dropped by the vote.</p>
          )}
          <p className="caption mt-1">Lower the detection threshold if you expect fire or smoke here.</p>
        </div>
      )}
    </div>
  )
}

function Stat({ icon, label, value, highlight, tint }) {
  return (
    <div className={`card flex items-center gap-3 ${highlight ? tint : ''}`}>
      {icon}
      <div>
        <p className="caption">{label}</p>
        <p className={`font-semibold text-[17px] ${highlight ? '' : 'text-muted'}`}>{value}</p>
      </div>
    </div>
  )
}
