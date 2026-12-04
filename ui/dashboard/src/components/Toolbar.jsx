import { useEffect, useLayoutEffect, useRef, useState } from 'react'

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
    <div className="seg" ref={ref} role="group" aria-label="State source">
      <div className="thumb" style={{ width: thumb.w, transform: `translateX(${thumb.x}px)` }} />
      {SOURCES.map(([k, label]) => <button key={k} aria-pressed={value === k} onClick={() => onChange(k)}>{label}</button>)}
    </div>
  )
}

export function Topbar({ title, lastAt, status }) {
  const [now, setNow] = useState(performance.now())
  useEffect(() => { const t = setInterval(() => setNow(performance.now()), 500); return () => clearInterval(t) }, [])
  const age = lastAt ? (now - lastAt) / 1000 : null
  return (
    <header className="topbar">
      <span className="topbar__t">{title}</span>
      <span className="topbar__u" data-live={status === 'live'}>
        {age == null ? 'No frames yet' : age < 1.5 ? 'Updated just now' : `Last updated ${Math.round(age)} seconds ago`}
      </span>
    </header>
  )
}

export function Heading({ title, sub, source, onSource }) {
  return (
    <div className="heading">
      <div><h1>{title}</h1>{sub && <p>{sub}</p>}</div>
      {onSource && <Segmented value={source} onChange={onSource} />}
    </div>
  )
}
