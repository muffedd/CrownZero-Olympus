import { memo, useEffect, useLayoutEffect, useRef, useState } from 'react'

const SOURCES = [['usb_phone', 'Live USB Phone'], ['local_sim', 'Local Simulator']]

function Segmented({ value, onChange }) {
  const ref = useRef(null)
  const [thumb, setThumb] = useState({ w: 0, x: 0 })
  useLayoutEffect(() => {
    const place = () => {
      const b = ref.current?.querySelector('[aria-pressed="true"]')
      if (b) setThumb({ w: b.offsetWidth, x: b.offsetLeft - 3 })
    }
    place()
    document.fonts?.ready.then(place)
  }, [value])
  return (
    <div className="seg" ref={ref} role="group" aria-label="Input source">
      <div className="thumb" aria-hidden="true" style={{ width: thumb.w, transform: `translateX(${thumb.x}px)` }} />
      {SOURCES.map(([k, label]) => <button key={k} type="button" aria-pressed={value === k} onClick={() => onChange(k)}>{label}</button>)}
    </div>
  )
}

export const Topbar = memo(function Topbar({ title, lastAt, status }) {
  const [now, setNow] = useState(() => performance.now())
  useEffect(() => {
    if (!lastAt) return undefined
    setNow(performance.now())
    const t = setInterval(() => setNow(performance.now()), 500)
    return () => clearInterval(t)
  }, [lastAt])
  const age = lastAt ? Math.max(0, (now - lastAt) / 1000) : null
  return (
    <header className="topbar">
      <span className="topbar__t">{title}</span>
      <span className="topbar__u" role="status" aria-live="polite" data-live={status === 'live'}>
        {age == null ? 'No frames yet' : age < 1.5 ? 'Updated just now' : `Last updated ${Math.round(age)} seconds ago`}
      </span>
    </header>
  )
})

export const Heading = memo(function Heading({ title, sub, source, onSource }) {
  return (
    <div className="heading">
      <div><h1>{title}</h1>{sub && <p>{sub}</p>}</div>
      {onSource && <Segmented value={source} onChange={onSource} />}
    </div>
  )
})
