import { memo, useMemo, useRef, useState } from 'react'

/* Time-series chart for the 2 Hz decision stream.
   X axis is real time: a fixed window of WINDOW decisions (WINDOW × 0.5 s), newest on the
   right, so the line fills in from the right instead of stretching. Y axis is in the
   metric's own unit. Hover shows the exact value at that tick with a dashed crosshair. */

export const WINDOW = 60
const TICK_S = 0.5
const XLAB = ['−30 s', '−24 s', '−18 s', '−12 s', '−6 s', 'now']

export function niceMax(v, step = 0.5) { return Math.max(step, Math.ceil((v * 1.15) / step) * step) }

// smooth = passes of a 3-point moving average applied to the drawn line only (hover still reads raw values).
const smoothen = (d, n) => { let a = d; for (let p = 0; p < n; p++) a = a.map((v, i) => (a[Math.max(0, i - 1)] + v + a[Math.min(a.length - 1, i + 1)]) / 3); return a }

export default memo(function Chart({ series, lo = 0, hi = 1, ticks, fmt = (v) => v.toFixed(1), h = 120, legend, xlabels = true, smooth = 0, label = 'Time series chart' }) {
  const plotted = useMemo(
    () => (smooth ? series.map((s) => ({ ...s, raw: s.data, data: smoothen(s.data, smooth) })) : series),
    [series, smooth],
  )
  const ref = useRef(null)
  const [hover, setHover] = useState(null)
  const span = hi - lo || 1
  const Xf = (i, n) => (WINDOW - n + i) / (WINDOW - 1)
  const Yf = (v) => 1 - (Math.min(hi, Math.max(lo, v)) - lo) / span
  const main = plotted[plotted.length - 1]
  const yt = ticks || [hi, lo]
  const lastVal = main.data.length ? main.data[main.data.length - 1] : null
  const desc = label ? `${label}. ${lastVal == null ? 'No data yet.' : `Latest ${fmt(lastVal)}.`} Last 30 seconds.` : undefined
  const poly = (d) => d.map((v, i) => `${(Xf(i, d.length) * 300).toFixed(1)},${(Yf(v) * 100).toFixed(1)}`).join(' ')
  const clip = main.data.length > 1
    ? `polygon(${Xf(0, main.data.length) * 100}% 100%, ${main.data.map((v, i) => `${(Xf(i, main.data.length) * 100).toFixed(2)}% ${(Yf(v) * 100).toFixed(2)}%`).join(', ')}, 100% 100%)`
    : 'none'

  const onMove = (e) => {
    const r = ref.current.getBoundingClientRect()
    setHover(Math.max(0, Math.min(WINDOW - 1, Math.round(((e.clientX - r.left) / r.width) * (WINDOW - 1)))))
  }
  const onKeyDown = (e) => {
    if (e.key === 'ArrowLeft') { e.preventDefault(); setHover((h0) => Math.max(0, (h0 ?? WINDOW - 1) - 1)) }
    else if (e.key === 'ArrowRight') { e.preventDefault(); setHover((h0) => Math.min(WINDOW - 1, (h0 ?? WINDOW - 1) + 1)) }
    else if (e.key === 'Escape') { setHover(null) }
  }
  const val = (s, idx, key = 'data') => { const k = idx - (WINDOW - s.data.length); return k >= 0 ? (s[key] || s.data)[k] : null }
  const hv = hover == null ? null : plotted.map((s) => val(s, hover))       // dot sits on the drawn line
  const hraw = hover == null ? null : plotted.map((s) => val(s, hover, 'raw')) // tooltip shows the real value
  const live = hv && hv.some((v) => v != null)
  const secAgo = hover == null ? 0 : (WINDOW - 1 - hover) * TICK_S
  const hx = hover == null ? 0 : (hover / (WINDOW - 1)) * 100

  return (
    <div className="chart">
      {legend && <div className="chart__legend">{legend.map(([t, tone]) => <span key={t} className={`key key--${tone}`}>{t}</span>)}</div>}
      <div className={`chart__body${yt.length ? '' : ' no-y'}`} style={{ gridTemplateRows: `${h}px auto` }}>
        {yt.length > 0 && <div className="chart__y" aria-hidden="true">{yt.map((t, i) => <span key={i}>{fmt(t)}</span>)}</div>}
        <div className="chart__plot" ref={ref} role="img" aria-label={desc || label} tabIndex={0} onMouseMove={onMove} onMouseLeave={() => setHover(null)} onKeyDown={onKeyDown} onBlur={() => setHover(null)}>
          {yt.map((t, i) => <div key={i} className="chart__grid" aria-hidden="true" style={{ top: `${Yf(t) * 100}%` }} />)}
          <div className="chart__area" aria-hidden="true" style={{ clipPath: clip }} />
          <svg viewBox="0 0 300 100" preserveAspectRatio="none" aria-hidden="true" focusable="false">
            {plotted.map((s, i) => s.data.length > 1 && <polyline key={i} points={poly(s.data)} className={`ln ln--${s.tone || 'main'}`} vectorEffect="non-scaling-stroke" />)}
          </svg>
          {live && (
            <>
              <div className="chart__cursor" style={{ left: `${hx}%` }} />
              {hv.map((v, i) => v != null && <div key={i} className="chart__dot" style={{ left: `${hx}%`, top: `${Yf(v) * 100}%` }} />)}
              <div className="chart__tip" style={{ left: `${hx}%`, transform: `translateX(${hover > WINDOW * 0.68 ? 'calc(-100% - 10px)' : '10px'})` }}>
                {hraw.map((v, i) => v != null && <b key={i}>{fmt(v)}</b>)}
                <i>{secAgo === 0 ? 'now' : `−${secAgo.toFixed(1)} s`}</i>
              </div>
            </>
          )}
        </div>
        {xlabels && yt.length > 0 && <span />}
        {xlabels && <div className="chart__x">{XLAB.map((t) => <span key={t}>{t}</span>)}</div>}
      </div>
    </div>
  )
})
