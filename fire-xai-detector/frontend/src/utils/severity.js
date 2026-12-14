export const SEVERITY_CONFIG = {
  NONE:     { tint: 'bg-ok/15',     text: 'text-ok',     icon: 'text-ok',     ring: 'ring-ok/30',     label: 'No threat' },
  LOW:      { tint: 'bg-warn/15',   text: 'text-warn',   icon: 'text-warn',   ring: 'ring-warn/30',   label: 'Low risk' },
  MEDIUM:   { tint: 'bg-accent/15', text: 'text-accent', icon: 'text-accent', ring: 'ring-accent/30', label: 'Medium risk' },
  HIGH:     { tint: 'bg-danger/15', text: 'text-danger', icon: 'text-danger', ring: 'ring-danger/30', label: 'High risk' },
  CRITICAL: { tint: 'bg-danger',    text: 'text-danger', icon: 'text-white',  ring: 'ring-danger/50', label: 'Critical' },
}

export function getSeverityConfig(level) {
  return SEVERITY_CONFIG[level] ?? SEVERITY_CONFIG.NONE
}

export function confidenceColor(conf) {
  if (conf >= 0.75) return 'text-danger'
  if (conf >= 0.5)  return 'text-accent'
  return 'text-warn'
}
