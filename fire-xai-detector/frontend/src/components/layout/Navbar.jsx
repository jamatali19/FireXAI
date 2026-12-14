import { Flame, Cpu } from 'lucide-react'
import { useStore } from '../../store/useStore'

export default function Navbar() {
  const apiStatus = useStore(s => s.apiStatus)
  const online = apiStatus?.api === 'online'

  return (
    <nav className="sticky top-0 z-50 bg-app/70 backdrop-blur-xl backdrop-saturate-150 border-b border-hairline/10">
      <div className="max-w-7xl mx-auto px-5 h-14 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <span className="grid place-items-center w-8 h-8 rounded-[10px] bg-accent text-white">
            <Flame size={18} />
          </span>
          <span className="font-semibold text-[17px] tracking-tight">FireXAI</span>
          <span className="hidden sm:inline text-muted text-[15px]">Detection and explainability</span>
        </div>

        {apiStatus && (
          <div className="flex items-center gap-2 text-[13px]">
            <span className="badge bg-hairline/[0.06] text-muted gap-1.5">
              <Cpu size={13} />
              {apiStatus.device?.toUpperCase()}
            </span>
            <span className={`badge gap-1.5 ${online ? 'bg-ok/15 text-ok' : 'bg-danger/15 text-danger'}`}>
              <span className={`w-1.5 h-1.5 rounded-full ${online ? 'bg-ok' : 'bg-danger'}`} />
              {online ? 'Online' : 'Offline'}
            </span>
          </div>
        )}
      </div>
    </nav>
  )
}
