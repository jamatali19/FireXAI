import { AlertTriangle, ShieldCheck, Zap, Users, CheckCircle } from 'lucide-react'
import { getSeverityConfig } from '../../utils/severity'

export default function RiskPanel({ risk }) {
  if (!risk) return null
  const cfg = getSeverityConfig(risk.severity)
  const Icon = risk.severity === 'NONE' ? ShieldCheck : risk.severity === 'CRITICAL' ? Zap : AlertTriangle

  return (
    <div className="space-y-4">
      <div className={`card ring-1 ${cfg.ring} flex items-center gap-5`}>
        <span className={`grid place-items-center w-16 h-16 rounded-full shrink-0 ${cfg.tint} ${cfg.icon}`}>
          <Icon size={28} />
        </span>
        <div className="min-w-0 flex-1">
          <p className="caption">Severity</p>
          <p className={`text-[34px] leading-tight font-semibold tracking-tight capitalize ${cfg.text}`}>
            {risk.severity.toLowerCase()}
          </p>
          <p className="caption">Score {(risk.score * 100).toFixed(1)} of 100</p>
        </div>
      </div>

      {risk.ensemble_verdict && risk.ensemble_verdict !== 'NONE' && (
        <div className="card space-y-3">
          <h3 className="section-title">Ensemble decision</h3>
          <Row label="Consensus tier">
            <span className={`badge ${
              risk.ensemble_verdict === 'STRONG' || risk.ensemble_verdict === 'CONFIRMED'
                ? 'bg-danger/15 text-danger' : 'bg-warn/15 text-warn'}`}>
              {(risk.consensus_tier || risk.ensemble_verdict).charAt(0) + (risk.consensus_tier || risk.ensemble_verdict).slice(1).toLowerCase()}
            </span>
          </Row>
          <Row label="Verdict">
            <span className="text-[15px] font-medium">
              {risk.ensemble_verdict.charAt(0) + risk.ensemble_verdict.slice(1).toLowerCase()}
            </span>
          </Row>
          <Row label="Cross-confirmed">
            {risk.cross_confirmed
              ? <span className="flex items-center gap-1 text-ok"><CheckCircle size={15} /> Yes, IoU validated</span>
              : <span className="text-muted">No, single model</span>}
          </Row>
          <Row label="Models fired">
            <span className="flex items-center gap-1"><Users size={14} className="text-muted" />
              {risk.models_agreed || 0} {risk.models_agreed === 1 ? 'model' : 'models'}</span>
          </Row>
        </div>
      )}

      {risk.reasoning?.length > 0 && (
        <div className="card space-y-2.5">
          <h3 className="section-title">Analysis</h3>
          {risk.reasoning.map((r, i) => (
            <p key={i} className="text-[15px] flex gap-2.5">
              <span className="w-1.5 h-1.5 rounded-full bg-accent mt-2 shrink-0" />{r}
            </p>
          ))}
        </div>
      )}

      {risk.context_objects?.length > 0 && (
        <div className="card">
          <h3 className="section-title mb-3">Objects nearby</h3>
          <div className="flex flex-wrap gap-2">
            {risk.context_objects.map((obj, i) => {
              const hot = risk.high_risk_objects?.includes(obj)
              return (
                <span key={i} className={`badge ${hot ? 'bg-danger/15 text-danger' : 'bg-hairline/[0.06]'}`}>
                  {obj}{hot && ' ⚠'}
                </span>
              )
            })}
          </div>
        </div>
      )}

      <div className="card space-y-2.5">
        <h3 className="section-title">Recommended actions</h3>
        {risk.actions?.map((a, i) => (
          <p key={i} className="text-[15px] flex gap-2.5">
            <CheckCircle size={16} className="text-ok mt-0.5 shrink-0" />{a}
          </p>
        ))}
      </div>
    </div>
  )
}

function Row({ label, children }) {
  return (
    <div className="flex items-center justify-between text-[15px]">
      <span className="text-muted">{label}</span>
      {children}
    </div>
  )
}
