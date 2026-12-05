import { memo, useEffect, useRef, useState } from 'react'
import { asset } from '../util.js'

/* Proof of learning. Reads ./proof/metrics.json (exported from W&B, served from
   disk — no network). Shape:
   { "mode", "is_real_run", "runs": [{ "name", "loss": [v, ...], "reward": [...], "win_rate": [...] }] }
   (or the legacy single-run { loss, reward, win_rate: [[step, v], ...], clips }).      */

const CURVES = [['loss', 'Loss'], ['reward', 'Mean reward'], ['win_rate', 'Win rate']]
// one colour per run, shared by all three charts and the legend (colour-blind-safe Okabe-Ito hues)
const RUN_COLORS = ['#56b4e9', '#e69f00', '#009e73', '#cc79a7', '#f0e442', '#d55e00', '#0072b2', '#999999']
const runColor = (i) => RUN_COLORS[i % RUN_COLORS.length]

function fmt(v, key) { return key === 'win_rate' ? `${(v * 100).toFixed(1)}%` : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(3) }

function Curve({ id, title, series }) {
  const W = 400, H = 150, P = 6
  const live = series.filter((r) => r.data?.length)
  if (!live.length) return <div className="lvl3"><div className="t-overline c">{title}</div><div className="t-data" style={{ color: 'var(--text-quiet)', marginTop: 24 }}>No data</div></div>
  const all = live.flatMap((r) => r.data)
  const xs = all.map((d) => d[0]), ys = all.map((d) => d[1])
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys)
  const sx = (x) => P + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * P)
  const sy = (y) => H - P - ((y - y0) / (y1 - y0 || 1)) * (H - 2 * P)
  const top = live[live.length - 1] // headline number = the last (final league) run
  const last = top.data[top.data.length - 1]
  return (
    <section className="lvl3" aria-label={title}>
      <div className="hd"><h2 className="t-overline c" style={{ margin: 0 }}>{title}</h2><span className="t-data" style={{ color: 'var(--text-quiet)' }}>{top.name} · step {last[0]}</span></div>
      <div className="lat"><span className="big">{fmt(last[1], id)}</span></div>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={`${title} curve, latest value ${fmt(last[1], id)} at step ${last[0]}`} style={{ width: '100%', height: 150, marginTop: 12, display: 'block' }}>
        <title>{`${title}: ${fmt(last[1], id)} at step ${last[0]}`}</title>
        {live.map((r) => {
          const pts = r.data.map((d) => `${sx(d[0]).toFixed(1)},${sy(d[1]).toFixed(1)}`).join(' ')
          return (
            <g key={r.name}>
              <polyline points={pts} fill="none" stroke={r.color} strokeWidth="2" vectorEffect="non-scaling-stroke" strokeLinejoin="round" strokeLinecap="round" opacity={r === top ? 1 : 0.8} />
              {r.data.length === 1 && <circle cx={sx(r.data[0][0])} cy={sy(r.data[0][1])} r="3" fill={r.color} />}
            </g>
          )
        })}
      </svg>
    </section>
  )
}

function Legend({ runs }) {
  return (
    <div className="lvl3" role="list" aria-label="Run colour legend" style={{ display: 'flex', flexWrap: 'wrap', gap: '8px 20px', alignItems: 'center' }}>
      <span className="t-overline c">Runs</span>
      {runs.map((r) => (
        <span key={r.name} role="listitem" className="t-data" style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
          <i aria-hidden="true" style={{ width: 18, height: 4, borderRadius: 2, background: r.color, display: 'inline-block' }} />{r.name}
        </span>
      ))}
    </div>
  )
}

function Provenance({ meta, count }) {
  const real = meta.is_real_run
  const chip = { padding: '2px 8px', borderRadius: 999, border: '1px solid var(--border-subtle, rgba(128,128,128,.35))' }
  return (
    <div className="t-data" role="status" style={{ display: 'flex', flexWrap: 'wrap', gap: '6px 16px', alignItems: 'center', color: 'var(--text-tertiary)' }}>
      <span>mode <b style={chip}>{meta.mode ?? 'unknown'}</b></span>
      <span>is_real_run <b style={{ ...chip, color: real === true ? 'var(--text-primary)' : undefined }}>{String(real ?? 'unknown')}</b></span>
      <span>runs <b style={chip}>{count}</b></span>
    </div>
  )
}

/* scripts/run_all_ablations.py writes learning/metrics.json as
   { mode, is_real_run, runs: [{ name, loss, reward, win_rate }] }, one value per evaluation. Overlay every run. */
function fromRuns(j) {
  if (!j?.runs?.length) return null
  const pts = (a) => (a || []).map((v, i) => [i, v])
  const runs = j.runs.map((r, i) => ({ name: r.name || `Run ${i + 1}`, color: runColor(i), loss: pts(r.loss), reward: pts(r.reward), win_rate: pts(r.win_rate) }))
  return { runs, meta: { mode: j.mode, is_real_run: j.is_real_run }, clips: { epoch1: 'learning/epoch1.mp4', final: 'learning/final.mp4' } }
}

/* legacy proof/metrics.json: a single run of { loss, reward, win_rate, clips } */
function fromSingle(j) {
  if (!j) return null
  const run = { name: j.name || 'Run', color: runColor(0), loss: j.loss, reward: j.reward, win_rate: j.win_rate }
  return { runs: [run], meta: { mode: j.mode, is_real_run: j.is_real_run }, clips: j.clips }
}

function ClipPane({ label, src, videoRef }) {
  return (
    <figure style={{ margin: 0 }}>
      <figcaption className="t-overline c" style={{ marginBottom: 10 }}>{label}</figcaption>
      {src
        ? <video ref={videoRef} src={asset(src)} aria-label={`${label} training replay clip`} muted loop playsInline preload="metadata" style={{ width: '100%', borderRadius: 'var(--radius-lg)', background: 'var(--bg-inset)', display: 'block', aspectRatio: '16 / 10', maxHeight: '38vh', objectFit: 'contain' }} />
        : <div style={{ aspectRatio: '16 / 10', maxHeight: '38vh', borderRadius: 'var(--radius-lg)', background: 'var(--bg-inset)', display: 'grid', placeItems: 'center', color: 'var(--text-quiet)' }} className="t-data">Clip not exported yet</div>}
    </figure>
  )
}

function Clips({ clips }) {
  const a = useRef(null), b = useRef(null)
  const [playing, setPlaying] = useState(false)
  const toggle = () => {
    const vs = [a.current, b.current].filter(Boolean)
    if (playing) vs.forEach((v) => v.pause())
    else vs.forEach((v) => v.play().catch((err) => { console.debug('Replay playback blocked:', err) }))
    setPlaying(!playing)
  }
  const restart = () => { [a.current, b.current].forEach((v) => { if (v) v.currentTime = 0 }) }
  return (
    <section className="lvl2" aria-label="Epoch 1 versus final comparison clips">
      <div className="hd"><h2 className="t-overline c" style={{ margin: 0 }}>Epoch 1 vs final</h2>
        <span className="seg" role="group" aria-label="Replay controls" style={{ padding: 3 }}><button type="button" onClick={toggle} aria-pressed={playing}>{playing ? 'Pause' : 'Play both'}</button><button type="button" onClick={restart}>Restart</button></span></div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 'var(--space-5)', marginTop: 'var(--space-4)' }}>
        <ClipPane label="Epoch 1" src={clips?.epoch1} videoRef={a} />
        <ClipPane label="Final" src={clips?.final} videoRef={b} />
      </div>
    </section>
  )
}

export default memo(function Proof() {
  const [m, setM] = useState(undefined)
  useEffect(() => {
    let live = true
    const get = (u) => fetch(asset(u), { cache: 'no-store' }).then((r) => (r.ok ? r.json() : null))
    get('learning/metrics.json').then((j) => fromRuns(j) || get('proof/metrics.json').then(fromSingle)).then((j) => live && setM(j)).catch((err) => { console.warn('Could not load proof metrics:', err); if (live) setM(null) })
    return () => { live = false }
  }, [])
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--pane-gap)', padding: '4px 28px 48px', maxWidth: 960, margin: '0 auto' }}>
      {m === null && <div className="lvl3 t-data" style={{ color: 'var(--text-tertiary)' }}>No training metrics found. Run <code>scripts/run_all_ablations.py</code> to write <code>ui/dashboard/public/learning/metrics.json</code>.</div>}
      {m && <Provenance meta={m.meta} count={m.runs.length} />}
      {m && <Legend runs={m.runs} />}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 'var(--pane-gap)' }}>
        {CURVES.map(([id, title]) => <Curve key={id} id={id} title={title} series={(m?.runs || []).map((r) => ({ name: r.name, color: r.color, data: r[id] }))} />)}
      </div>
      <Clips clips={m?.clips} />
    </div>
  )
})
