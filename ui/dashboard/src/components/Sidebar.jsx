import { useCallback, useEffect, useRef, useState } from 'react'

const MIN = 184, MAX = 320, RAIL = 60

const Icon = {
  live: <svg viewBox="0 0 20 20"><rect x="3" y="3" width="14" height="14" rx="3" /><path d="M3 10h14M10 3v14" /></svg>,
  proof: <svg viewBox="0 0 20 20"><path d="M3 16V4M3 16h14M6 12l3-3 3 2 4-5" /></svg>,
  link: <svg viewBox="0 0 20 20"><path d="M8 12a3 3 0 0 0 4 0l3-3a3 3 0 0 0-4-4l-1 1M12 8a3 3 0 0 0-4 0l-3 3a3 3 0 0 0 4 4l1-1" /></svg>,
  panel: <svg viewBox="0 0 20 20"><rect x="3" y="4" width="14" height="12" rx="2.5" /><path d="M8 4v12" /></svg>,
}
const STATUS = { live: 'Connected', stale: 'Waiting for frames', offline: 'Reconnecting', connecting: 'Connecting' }
const ITEMS = [['live', 'Live battle'], ['proof', 'Proof of learning']]

function load() {
  try { const j = JSON.parse(localStorage.getItem('sidebar')); if (j) return { w: Math.min(MAX, Math.max(MIN, j.w || 224)), collapsed: !!j.collapsed } } catch { /* ignore */ }
  return { w: 224, collapsed: false }
}

export function useSidebar() {
  const [s, setS] = useState(load)
  useEffect(() => { try { localStorage.setItem('sidebar', JSON.stringify(s)) } catch { /* ignore */ } }, [s])
  useEffect(() => {
    const k = (e) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') { e.preventDefault(); setS((v) => ({ ...v, collapsed: !v.collapsed })) } }
    addEventListener('keydown', k)
    return () => removeEventListener('keydown', k)
  }, [])
  return [s, setS]
}

export default function Sidebar({ state, setState, tab, onTab, status }) {
  const drag = useRef(false)
  const { w, collapsed } = state
  const onMove = useCallback((e) => { if (drag.current) setState((v) => ({ ...v, w: Math.min(MAX, Math.max(MIN, e.clientX)) })) }, [setState])
  const stop = useCallback(() => { drag.current = false; document.body.style.cursor = ''; document.body.style.userSelect = '' }, [])
  useEffect(() => {
    addEventListener('pointermove', onMove); addEventListener('pointerup', stop)
    return () => { removeEventListener('pointermove', onMove); removeEventListener('pointerup', stop) }
  }, [onMove, stop])
  const start = (e) => { if (collapsed) return; drag.current = true; document.body.style.cursor = 'col-resize'; document.body.style.userSelect = 'none'; e.preventDefault() }

  return (
    <aside className="sb" data-collapsed={collapsed} style={{ width: collapsed ? RAIL : w }}>
      <div className="sb__top">
        <div className="mark" />
        {!collapsed && <b className="sb__name">CrownZero</b>}
        <button className="sb__toggle" onClick={() => setState((v) => ({ ...v, collapsed: !v.collapsed }))} title="Collapse (Ctrl+B)" aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>
          <span className="sb__ico">{Icon.panel}</span>
        </button>
      </div>
      {!collapsed && <div className="sb__label">Monitor</div>}
      <nav className="sb__nav" aria-label="Dashboard sections">
        {ITEMS.map(([k, label]) => (
          <a key={k} href={`#${k}`} className={tab === k ? 'on' : ''} aria-current={tab === k ? 'page' : undefined} title={collapsed ? label : undefined} onClick={(e) => { e.preventDefault(); onTab(k) }}>
            <span className="sb__ico">{Icon[k]}</span>{!collapsed && <span>{label}</span>}
          </a>
        ))}
      </nav>
      <div className="sb__foot" title={collapsed ? `Policy server: ${status}` : undefined}>
        <span className="sb__ico">{Icon.link}</span>
        {!collapsed && <span><b>Policy server</b><em role="status" data-live={status === 'live'}>{STATUS[status]}</em></span>}
      </div>
      {!collapsed && <div className="sb__grip" onPointerDown={start} onDoubleClick={() => setState((v) => ({ ...v, w: 224 }))} role="separator" aria-orientation="vertical" aria-label="Resize sidebar" />}
    </aside>
  )
}
