import { memo, useMemo } from 'react'
import Chart, { niceMax } from './Chart.jsx'
import { cardByName } from '../feed.js'
import { asset, clamp } from '../util.js'

const ELIXIR_LEGEND = [['You', 'main'], ['Enemy', 'soft']]
const WIN_TICKS = [100, 50, 0]
const ELIXIR_TICKS = [10, 5, 0]
const EMPTY_TICKS = []
const fmtPct = (x) => `${Math.round(x)}%`
const fmtInt = (x) => x.toFixed(0)
const fmtDec1 = (x) => x.toFixed(1)

/* Monitoring cards. Monochrome; green/red appear only on deltas. */

function Card({ title, aside, children, className = '' }) {
  return (
    <section className={`card ${className}`} aria-label={title}>
      <header className="card__h"><h2>{title}</h2>{aside != null && <em>{aside}</em>}</header>
      {children}
    </section>
  )
}

const last = (a) => (a.length ? a[a.length - 1] : null)
function Delta({ data, scale = 1, unit = '', digits = 0 }) {
  if (data.length < 2) return null
  const d = (data[data.length - 1] - data[data.length - 2]) * scale
  if (Math.abs(d) < 0.5 * 10 ** -digits) return <span className="delta delta--flat" aria-label={`No change, 0${unit}`}>0{unit}</span>
  const mag = Math.abs(d).toFixed(digits)
  return <span className={`delta ${d > 0 ? 'delta--up' : 'delta--down'}`} aria-label={`${d > 0 ? 'Up' : 'Down'} ${mag}${unit}`}><i aria-hidden="true">{d > 0 ? '↗' : '↘'}</i>{mag}{unit}</span>
}
function pctl(a, q) { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))] }
const mmss = (ms) => { const s = Math.floor(ms / 1000); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}` }

export const WinProbCard = memo(function WinProbCard({ hist }) {
  const v = last(hist.win)
  const pct = v == null ? null : Math.round(clamp(v, 0, 1) * 100)
  const series = useMemo(() => [{ data: hist.win.map((x) => x * 100) }], [hist.win])
  return (
    <Card title="Win probability" aside="last 30 s" className="card--wide winprob-card">
      <div className="big" aria-live="polite"><span key={pct}>{pct ?? '–'}</span><small>%</small><Delta data={hist.win} scale={100} unit=" pt" /></div>
      <Chart label="Win probability" series={series} lo={0} hi={100} ticks={WIN_TICKS} fmt={fmtPct} h={168} smooth={2} />
    </Card>
  )
})

export const ElixirCard = memo(function ElixirCard({ hist }) {
  const series = useMemo(() => [{ data: hist.enemy, tone: 'soft' }, { data: hist.mine }], [hist.enemy, hist.mine])
  return (
    <Card title="Elixir" aside="you vs enemy estimate" className="elixir-card">
      <div className="big" aria-live="polite"><span>{last(hist.mine) == null ? '–' : last(hist.mine).toFixed(1)}</span><small>you</small></div>
      <Chart label="Your elixir, with the enemy's estimated elixir" series={series} lo={0} hi={10} ticks={ELIXIR_TICKS} fmt={fmtInt} h={168} legend={ELIXIR_LEGEND} />
    </Card>
  )
})

function Tile({ title, aside, value, unit, delta, children }) {
  return (
    <section className="card tile" aria-label={title}>
      <header className="card__h"><h2>{title}</h2>{aside != null && <em>{aside}</em>}</header>
      <div className="big" aria-live="polite"><span>{value}</span><small>{unit}</small>{delta}</div>
      {children}
    </section>
  )
}

export const EnemyElixirTile = memo(function EnemyElixirTile({ hist }) {
  const v = last(hist.enemy)
  const series = useMemo(() => [{ data: hist.enemy }], [hist.enemy])
  return (
    <Tile title="Enemy elixir" aside="estimate" value={v == null ? '–' : clamp(v, 0, 10).toFixed(1)} unit="/ 10" delta={<Delta data={hist.enemy} digits={1} />}>
      <Chart label="Estimated enemy elixir" series={series} lo={0} hi={10} ticks={EMPTY_TICKS} h={56} xlabels={false} fmt={fmtDec1} />
    </Tile>
  )
})

// Decision latency tuner, 2026-12-04: bar history of the last 53 decisions, 74px tall,
// 4px rounded tops; bars over the 137 ms per-frame budget turn coral.
const LAT_BARS = 53, LAT_BUDGET = 137
export const LatencyTile = memo(function LatencyTile({ lat }) {
  const v = last(lat)
  const bars = lat.slice(-LAT_BARS)
  const hi = niceMax(Math.max(...bars, 1), 1)
  const state = v == null ? null : v <= LAT_BUDGET * 0.6 ? ['Fast', 'ok'] : v <= LAT_BUDGET ? ['Near budget', 'warn'] : ['Over budget', 'over']
  return (
    <Tile title="Inference" aside={lat.length ? `p95 ${pctl(lat, 0.95).toFixed(1)} ms` : null} value={v == null ? '–' : v.toFixed(1)} unit="ms"
      delta={<><Delta data={lat} digits={1} />{state && <span className={`lat-state lat-state--${state[1]}`}>{state[0]}</span>}</>}>
      <div className="lat-bars" role="img" aria-label={`Last ${bars.length} decision latencies`}>
        {Array.from({ length: LAT_BARS }, (_, i) => { const x = bars[i - (LAT_BARS - bars.length)]; return <i key={i} data-over={x > LAT_BUDGET} style={{ height: x == null ? 0 : `${Math.max(6, (x / hi) * 100)}%` }} /> })}
      </div>
      <span className="lat-budget">Budget {LAT_BUDGET} ms per frame</span>
    </Tile>
  )
})

export const Top3Card = memo(function Top3Card({ plays }) {
  const rows = (plays || []).slice(0, 3)
  return (
    <Card title="Top-3 considered plays" aside={rows.length ? 'this decision' : null} className="top3-card">
      <div className="list">
        {(rows.length ? rows : [null, null, null]).map((p, i) => {
          const c = p ? cardByName(p.card) : null
          const pc = p ? Math.round(clamp(p.prob, 0, 1) * 100) : 0
          return (
            <div key={i} className="item" style={{ '--p': pc }}>
              <span className="item__ic">{c?.key && <img src={asset(`assets/cards/${c.key}.png`)} alt="" />}</span>
              <span className="item__t"><b>{c ? c.name : '–'}</b><em>{p ? `zone ${p.zone[0]}, ${p.zone[1]}` : ''}</em></span>
              <span className="item__v">{p ? `${pc}%` : ''}</span>
            </div>
          )
        })}
      </div>
    </Card>
  )
})

// Recent plays tuner, 2026-12-04: last 4 shown, older rows fade by up to 10%.
const RECENT_N = 4, RECENT_FADE = 0.1
export const RecentCard = memo(function RecentCard({ log }) {
  const rows = log.slice(0, RECENT_N)
  return (
    <Card title="Recent plays" aside={log.length ? `last ${rows.length}` : null} className="recent-card">
      <div className="rows">
        {log.length === 0 && <div className="empty">No plays yet</div>}
        {rows.map((p, i) => (
          <div key={p.t} className="rowx" style={{ opacity: 1 - RECENT_FADE * (rows.length > 1 ? i / (rows.length - 1) : 0) }}>
            <b>{p.card || `Slot ${p.slot}`}</b>
            <span>{p.zone ? `zone ${p.zone[0]}, ${p.zone[1]}` : ''}</span>
            <em>{mmss(p.t)}</em>
          </div>
        ))}
      </div>
    </Card>
  )
})

const TOWER_ROWS = [['aK', 'Your king'], ['aL', 'Your left'], ['aR', 'Your right'], ['eK', 'Enemy king'], ['eL', 'Enemy left'], ['eR', 'Enemy right']]
export const TowersCard = memo(function TowersCard({ towers }) {
  return (
    <Card title="Tower health" aside="from board state" className="card--wide towers-card">
      <div className="tiles">
        {TOWER_ROWS.map(([k, label]) => {
          const v = towers?.[k]
          const pc = v == null ? null : Math.round(clamp(v, 0, 1) * 100)
          return (
            <div key={k} className="mini" data-side={k[0] === 'a' ? 'ally' : 'enemy'}>
              <span>{label}</span>
              <b>{pc == null ? '–' : pc}<small>%</small></b>
              <i role="progressbar" aria-label={`${label} tower health`} aria-valuenow={pc ?? 0} aria-valuemin={0} aria-valuemax={100} style={{ '--p': pc ?? 0 }} />
            </div>
          )
        })}
      </div>
    </Card>
  )
})

export const MatchCard = memo(function MatchCard({ vision, status, hz, lat, frames, board }) {
  const g = vision?.global_vector
  const t = g ? g[1] * 180000 : null
  const mode = !g ? '–' : g[3] ? 'Overtime' : g[2] ? 'Double elixir' : 'Standard'
  const src = vision?.source === 'usb_phone' ? 'USB phone' : vision?.source === 'local_sim' ? 'Local sim' : '–'
  const n = board?.units ?? []
  const stats = [
    ['Match time', t == null ? '–' : mmss(t)],
    ['Elixir mode', mode],
    ['Source', src],
    ['Frame rate', status === 'live' ? `${hz.toFixed(1)} Hz` : '–'],
    ['Latency p50', lat.length ? `${pctl(lat, 0.5).toFixed(1)} ms` : '–'],
    ['Units on board', n.length ? `${n.filter((u) => u.team === 'a').length} · ${n.filter((u) => u.team === 'e').length}` : '0'],
    ['Frames', frames],
  ]
  return (
    <Card title="Match and stream">
      <dl className="kv">{stats.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    </Card>
  )
})
