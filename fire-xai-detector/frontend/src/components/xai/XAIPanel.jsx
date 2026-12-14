import { Info } from 'lucide-react'

export default function XAIPanel({ limeResult, shapResult, originalB64, originalMime }) {
  return (
    <div className="space-y-10">
      {/* LIME */}
      <section>
        <div className="flex items-center gap-2 mb-1">
          <h2 className="text-[22px] font-semibold tracking-tight">LIME: region importance</h2>
          <Tooltip text="LIME hides different parts of the image and checks whether the model still detects fire. Highlighted regions are the areas the model depends on most." />
        </div>
        <p className="text-muted text-[15px] mb-4">
          Green regions pushed the prediction higher. Red regions pushed it lower. Brighter outlines mean more influence.
        </p>

        {limeResult?.overlay_image_b64 ? (
          <div className="space-y-4">
            <ImageCompare
              leftB64={originalB64} leftLabel="Original" leftMime={originalMime}
              rightB64={limeResult.overlay_image_b64} rightLabel="LIME overlay"
            />
            {limeResult.segments?.length > 0 && (
              <div className="card space-y-3">
                <h3 className="section-title">Top contributing regions</h3>
                {limeResult.segments.slice(0, 6).map((s, i) => {
                  const positive = s.importance >= 0
                  const pct = Math.min(Math.abs(s.importance) * 600, 100)
                  return (
                    <div key={i} className="flex items-center gap-3">
                      <span className="caption w-16 shrink-0">Region {i + 1}</span>
                      <div className="flex-1 h-2 rounded-full bg-hairline/10 overflow-hidden">
                        <div className={`h-full rounded-full ${positive ? 'bg-ok' : 'bg-danger'}`} style={{ width: `${pct}%` }} />
                      </div>
                      <span className={`text-[13px] tabular-nums w-16 text-right ${positive ? 'text-ok' : 'text-danger'}`}>
                        {positive ? '+' : ''}{s.importance.toFixed(4)}
                      </span>
                    </div>
                  )
                })}
                <p className="caption pt-1">Green (+) raises fire confidence. Red (−) lowers it.</p>
              </div>
            )}
          </div>
        ) : limeResult?.error ? (
          <ErrorState msg={limeResult.error} />
        ) : (
          <EmptyState label="LIME" />
        )}
      </section>

      {/* SHAP */}
      <section>
        <div className="flex items-center gap-2 mb-1">
          <h2 className="text-[22px] font-semibold tracking-tight">SHAP: pixel contribution</h2>
          <Tooltip text="SHAP scores every pixel by how much it contributed to the detection. Warm colors mean high contribution. Cool colors mean little or none." />
        </div>
        <p className="text-muted text-[15px] mb-4">
          Red and yellow pixels were the most influential. Blue pixels had little effect.
        </p>

        {shapResult?.overlay_image_b64 ? (
          <div className="space-y-4">
            <ImageCompare
              leftB64={originalB64} leftLabel="Original" leftMime={originalMime}
              rightB64={shapResult.overlay_image_b64} rightLabel="SHAP heatmap"
            />

            <div className="card space-y-5">
              {shapResult.uniform_heatmap && (
                <div className="rounded-2xl bg-warn/10 p-4">
                  <p className="text-[13px] text-warn leading-snug">
                    <strong>Note:</strong> The model detected fire confidently across most masked regions, so the whole scene triggered the detection rather than one area. The heatmap shows overall activation.
                  </p>
                </div>
              )}

              <div>
                <p className="text-[13px] font-medium mb-2">Color scale</p>
                <div className="flex items-center gap-3">
                  <span className="caption">Low</span>
                  <div className="flex-1 h-3 rounded-full"
                    style={{ background: 'linear-gradient(to right, #00008b, #0000ff, #00ffff, #ffff00, #ff0000)' }} />
                  <span className="caption">High</span>
                </div>
              </div>

              {shapResult.fire && shapResult.smoke && (
                <div className="space-y-3">
                  <h3 className="section-title">By class</h3>
                  <div className="grid grid-cols-2 gap-4">
                    <ClassMap title="Fire" tone="text-danger" b64={shapResult.fire.overlay_b64} peak={shapResult.fire.shap_abs_max} />
                    <ClassMap title="Smoke" tone="text-muted" b64={shapResult.smoke.overlay_b64} peak={shapResult.smoke.shap_abs_max} />
                  </div>
                </div>
              )}

              {shapResult.shap_abs_max > 1e-6 && (
                <div className="grid grid-cols-3 gap-3 text-center">
                  <Metric label="Fire peak" value={shapResult.fire?.shap_abs_max?.toFixed(5)} tone="text-danger" />
                  <Metric label="Smoke peak" value={shapResult.smoke?.shap_abs_max?.toFixed(5)} />
                  <Metric label="Evaluations" value={shapResult.max_evals} tone="text-accent" />
                </div>
              )}
            </div>
          </div>
        ) : shapResult?.error ? (
          <ErrorState msg={shapResult.error} />
        ) : (
          <EmptyState label="SHAP" />
        )}
      </section>
    </div>
  )
}

function ClassMap({ title, tone, b64, peak }) {
  return (
    <div>
      <p className={`text-[13px] font-medium mb-1.5 ${tone}`}>{title}</p>
      <div className="rounded-2xl overflow-hidden bg-black">
        <img src={`data:image/jpeg;base64,${b64}`} alt={`${title} SHAP`} style={{ width: '100%', height: 'auto', display: 'block' }} />
      </div>
      <p className="caption mt-1.5 tabular-nums">Peak {peak?.toFixed(5)}</p>
    </div>
  )
}

function Metric({ label, value, tone = 'text-label' }) {
  return (
    <div className="rounded-2xl bg-hairline/[0.05] p-3">
      <p className="caption">{label}</p>
      <p className={`font-semibold text-[15px] tabular-nums ${tone}`}>{value}</p>
    </div>
  )
}

function ImageCompare({ leftB64, leftLabel, leftMime, rightB64, rightLabel }) {
  const box = 'rounded-card overflow-hidden bg-black shadow-soft flex items-center justify-center'
  const img = { maxHeight: 320, width: 'auto', maxWidth: '100%', objectFit: 'contain', display: 'block' }
  return (
    <div className="grid grid-cols-2 gap-4">
      <div>
        <p className="caption mb-1.5">{leftLabel}</p>
        <div className={box} style={{ maxHeight: 320 }}>
          <img src={`data:${leftMime || 'image/jpeg'};base64,${leftB64}`} alt={leftLabel} style={img} />
        </div>
      </div>
      <div>
        <p className="caption mb-1.5">{rightLabel}</p>
        <div className={box} style={{ maxHeight: 320 }}>
          <img src={`data:image/jpeg;base64,${rightB64}`} alt={rightLabel} style={img} />
        </div>
      </div>
    </div>
  )
}

function EmptyState({ label }) {
  return (
    <div className="card text-center py-10">
      <p className="text-[17px] font-semibold">No {label} result yet</p>
      <p className="caption mt-1">Turn on {label} under Explanations, then choose Analyze.</p>
    </div>
  )
}

function ErrorState({ msg }) {
  return <div className="card bg-danger/10 text-danger text-[15px]">{msg}</div>
}

function Tooltip({ text }) {
  return (
    <div className="group relative cursor-help">
      <Info size={16} className="text-muted" />
      <div className="absolute left-6 top-0 z-20 w-64 hidden group-hover:block rounded-2xl bg-surface p-3 text-[13px] leading-relaxed shadow-2xl ring-1 ring-hairline/10">
        {text}
      </div>
    </div>
  )
}
