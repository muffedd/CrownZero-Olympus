import { memo, useMemo } from 'react'
import { asset } from '../util.js'

// Tower art is drawn at 1.5x its tile footprint (Board tuner: towerScale 1.5).
const TS = 1.5
const TOWERS = [
  ['eL', 25, 40, 16 * TS, 'e'], ['eR', 95, 40, 16 * TS, 'e'], ['eK', 60, 19, 22 * TS, 'e', true],
  ['aL', 25, 120, 16 * TS, 'a'], ['aR', 95, 120, 16 * TS, 'a'], ['aK', 60, 141, 22 * TS, 'a', true],
]
const teamColor = (t) => (t === 'a' ? 'var(--side-ally)' : 'var(--side-enemy)')
// One unit per tile (strongest wins), none drawn on top of a tower, all kept inside the board.
function visibleUnits(units) {
  const best = new Map()
  for (const u of units) {
    const k = `${Math.floor(u.x / 10)}-${Math.floor(u.y / 10)}`
    const cur = best.get(k)
    if (!cur || u.hp > cur.hp) best.set(k, u)
  }
  return [...best.values()]
    .filter((u) => !TOWERS.some((t) => Math.hypot(u.x - t[1], u.y - t[2]) < t[3] / 2 + 4))
    .map((u) => ({ ...u, x: Math.min(114, Math.max(6, u.x)), y: Math.min(156, Math.max(12, u.y)) }))
}

export const Sprite = memo(function Sprite() {
  return (
    <svg width="0" height="0" style={{ position: 'absolute' }} aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="g-river" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="var(--arena-river-b)" /><stop offset="0.5" stopColor="var(--arena-river-a)" /><stop offset="1" stopColor="var(--arena-river-b)" /></linearGradient>
        <linearGradient id="g-bridge" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="var(--arena-bridge-a)" /><stop offset="1" stopColor="var(--arena-bridge-b)" /></linearGradient>
        <linearGradient id="g-tower" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="var(--tower-body-a)" /><stop offset="1" stopColor="var(--tower-body-b)" /></linearGradient>
        <linearGradient id="eg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#ab49cb" /><stop offset="1" stopColor="#e48cff" /></linearGradient>
        <pattern id="p-tiles" width="20" height="20" patternUnits="userSpaceOnUse">
          <rect width="20" height="20" fill="var(--arena-tile-a)" /><rect x="10" width="10" height="10" fill="var(--arena-tile-b)" /><rect y="10" width="10" height="10" fill="var(--arena-tile-b)" />
        </pattern>
        <symbol id="tower" viewBox="0 0 24 24" overflow="visible">
          <path d="M3 22V11H4V6.5H8V11H10V6.5H14V11H16V6.5H20V11H21V22Z" fill="url(#g-tower)" />
          <path d="M3 22V11H4V6.5H8V11H10V6.5H14V11H16V6.5H20V11H21V22Z" fill="currentColor" fillOpacity="0.15" stroke="currentColor" strokeWidth="1" strokeLinejoin="round" />
          <path d="M9.5 22V17.6a2.5 2.5 0 0 1 5 0V22Z" fill="#06070a" />
        </symbol>
      </defs>
    </svg>
  )
})

function Tower({ def, hp }) {
  const [, cx, cy, s, t, king] = def
  const w = (king ? 18 : 14) * TS
  const y = Math.min(cy + s / 2 + 1.2, 157.6) // keep the bottom king's HP bar on the board
  const v = hp == null ? 1 : Math.max(0, Math.min(1, hp))
  return (
    <g className="cr-tower" style={{ color: teamColor(t), opacity: hp === 0 ? 0.25 : 1 }}>
      <use href="#tower" x={cx - s / 2} y={cy - s / 2} width={s} height={s} />
      {king && <path transform={`translate(${cx},${Math.max(5.6, cy - s / 2 + 0.5)})`} d="M-4.2 0 -5.2 -4.2 -2.1 -2.2 0 -5.4 2.1 -2.2 5.2 -4.2 4.2 0Z" fill="var(--tower-crown)" />}
      <rect x={cx - w / 2} y={y} width={w} height="1.5" rx=".75" fill="var(--hp-track)" />
      <rect x={cx - w / 2} y={y} width={w * v} height="1.5" rx=".75" fill="currentColor" />
    </g>
  )
}

function Unit({ u }) {
  const col = teamColor(u.team)
  const hp = Math.max(0, Math.min(1, u.hp))
  return (
    <g className="cr-unit" style={{ transform: `translate(${u.x}px,${u.y}px)`, color: col }}>
      <ellipse cy="1.6" rx="3.4" ry="1.2" fill="currentColor" fillOpacity=".22" />
      <image href={asset(`assets/troops/${u.key}.png`)} x="-4.6" y="-8.6" width="9.2" height="9.4" preserveAspectRatio="xMidYMax meet" />
      {hp < 0.97 && <><rect x="-3" y="-10.4" width="6" height="1" rx=".5" fill="var(--hp-track)" /><rect x="-3" y="-10.4" width={(6 * hp).toFixed(2)} height="1" rx=".5" fill="currentColor" /></>}
    </g>
  )
}

const Base = memo(function Base() {
  return (
    <svg className="cr-arena__svg" viewBox="0 0 120 160" aria-hidden="true" focusable="false">
      <rect width="120" height="160" fill="url(#p-tiles)" />
      <rect width="120" height="80" fill="var(--arena-enemy-wash)" />
      <rect y="80" width="120" height="80" fill="var(--arena-ally-wash)" />
      <rect y="65" width="120" height="30" fill="url(#g-river)" />
    </svg>
  )
})

// heatmap_8x12 is a distribution over our half: normalise to its own peak so a
// one-hot mock and a softmax policy both read clearly. Each cell is a crisp rounded
// tile whose size, colour and glow follow its value. "Fire" ramp from the Board tuner:
// deep red -> orange -> amber -> warm white; cells under 17% of the peak are hidden.
const STOPS = [[120, 30, 60], [255, 90, 60], [255, 180, 60], [255, 250, 220]]
const HEAT_CUTOFF = 0.17
function ramp(n) {
  const x = Math.min(0.999, n) * (STOPS.length - 1), i = Math.floor(x), f = x - i
  return STOPS[i].map((c, k) => Math.round(c + (STOPS[i + 1][k] - c) * f))
}
function heatStyle(v, max) {
  const n = max > 0 ? v / max : 0
  if (n < HEAT_CUTOFF) return { '--s': 0, '--n': 0, '--c': 'transparent' }
  const [r, g, b] = ramp(n)
  return { '--s': (0.34 + 0.62 * Math.sqrt(n)).toFixed(3), '--n': n.toFixed(3), '--c': `rgba(${r},${g},${b},${(0.3 + 0.7 * n).toFixed(2)})` }
}

export default memo(function Arena({ board, heat, zone, plays }) {
  const { cells, max } = useMemo(() => {
    const flat = heat ? heat.flat() : []
    const m = flat.reduce((acc, v) => (v > acc ? v : acc), 0)
    return { cells: Array.from({ length: 96 }, (_, i) => flat[i] ?? 0), max: m }
  }, [heat])
  const [r, c] = zone || [0, 0]
  const units = useMemo(() => visibleUnits(board?.units || []), [board?.units])
  const allyCount = units.filter((u) => u.team === 'a').length
  const enemyCount = units.length - allyCount
  const label = `Battle arena with ${allyCount} ally and ${enemyCount} enemy units. ${zone ? `The policy places at row ${r + 1}, column ${c + 1} of the 8 by 12 grid on our half.` : 'No placement yet.'}`
  return (
    <div className="cr-arena" role="img" aria-label={label}>
      <Base />
      <div className="cr-arena__heat" aria-hidden="true">{cells.map((v, i) => <i key={i} style={heatStyle(v, max)} />)}</div>
      {(plays || []).slice(1, 3).map((p, i) => <div key={i} className={`cr-arena__rank cr-arena__rank--${i + 2}`} aria-hidden="true" style={{ '--r': p.zone[0], '--c': p.zone[1] }} />)}
      {zone && <div className="cr-arena__pick" aria-hidden="true" style={{ '--r': r, '--c': c }} />}
      <svg className="cr-arena__svg cr-arena__svg--top" viewBox="0 0 120 160" aria-hidden="true" focusable="false">
        {TOWERS.map((d) => <Tower key={d[0]} def={d} hp={board?.towers?.[d[0]]} />)}
        <g>{units.map((u) => <Unit key={u.id} u={u} />)}</g>
      </svg>
    </div>
  )
})
