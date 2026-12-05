import { useCallback, useEffect, useRef, useState } from 'react'
import { classify, parsePolicyMessage } from './parse.js'

export { classify, parsePolicyMessage }

/* Read-only client for the Policy Server broadcast (contracts/state_schema.json,
   runtime_message_contract). It never writes game state and never waits on the
   server: if the socket drops we keep the last frame on screen and retry. */

export const DECK = [
  { id: 0, key: 'knight', name: 'Knight', cost: 3 },
  { id: 1, key: 'archers', name: 'Archers', cost: 3 },
  { id: 2, key: 'giant', name: 'Giant', cost: 5 },
  { id: 3, key: 'musketeer', name: 'Musketeer', cost: 4 },
  { id: 4, key: 'valkyrie', name: 'Valkyrie', cost: 4 },
  { id: 5, key: 'minions', name: 'Minions', cost: 3 },
  { id: 6, key: 'fireball', name: 'Fireball', cost: 4 },
  { id: 7, key: 'arrows', name: 'Arrows', cost: 3 },
]
const BY_NAME = Object.fromEntries(DECK.map((c) => [c.key, c]))
export const cardByName = (n) => BY_NAME[String(n).toLowerCase()] || { key: null, name: String(n), cost: 0 }

export const SPATIAL = { c: 14, h: 16, w: 12 }
// channel -> troop art (tank, swarm, ranged, air, building-targeter); buildings (5 / 11) are drawn by the tower layer
const CH_TROOP = ['knight', 'archers', 'musketeer', 'minions', 'giant']
const CH_KIND = [0, 1, 2, 3, 4, null, 0, 1, 2, 3, 4, null]

function b64ToFloat32(b64) {
  const bin = atob(b64)
  const buf = new ArrayBuffer(bin.length)
  const u8 = new Uint8Array(buf)
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i)
  return new Float32Array(buf)
}

// grid tower cells in the mock/extractor: enemy L, R, king then ally L, R, king
const TOWER_CELLS = { eL: [1, 2], eR: [1, 9], eK: [0, 5], aL: [14, 2], aR: [14, 9], aK: [15, 5] }

export function decodeBoard(vision) {
  const out = { units: [], towers: null }
  if (!vision?.spatial_grid_b64) return out
  let g
  try { g = b64ToFloat32(vision.spatial_grid_b64) } catch (err) { console.warn('Failed to decode spatial_grid_b64:', err); return out }
  if (g.length !== SPATIAL.c * SPATIAL.h * SPATIAL.w) return out
  const at = (ch, r, c) => g[(ch * SPATIAL.h + r) * SPATIAL.w + c]
  for (let ch = 0; ch < 12; ch++) {
    const kind = CH_KIND[ch]
    if (kind === null) continue
    for (let r = 0; r < SPATIAL.h; r++)
      for (let c = 0; c < SPATIAL.w; c++) {
        const hp = at(ch, r, c)
        if (hp > 0.001) out.units.push({ id: `${ch}-${r}-${c}`, x: (c + 0.5) * 10, y: (r + 0.5) * 10, team: ch < 6 ? 'a' : 'e', key: CH_TROOP[kind], hp })
      }
  }
  out.towers = Object.fromEntries(Object.entries(TOWER_CELLS).map(([k, [r, c]]) => [k, at(12, r, c)]))
  return out
}

// Real stack: the orchestrator publishes the unwrapped vision_to_policy state (and takes {"source": ...} control
// messages) on :8765; the policy server publishes the unwrapped policy_to_executor_and_ui action on :8766.
// `?ws=url[,url]` overrides both; mock_publisher.py / realistic_mock.py send one combined envelope instead.
export const STATE_URL = 'ws://127.0.0.1:8765'
export const ACTION_URL = 'ws://127.0.0.1:8766'
const ALLOWED_WS_HOSTS = new Set(['127.0.0.1', 'localhost', '[::1]'])
export function isSafeWsUrl(raw) {
  try {
    const u = new URL(raw)
    return (u.protocol === 'ws:' || u.protocol === 'wss:') && ALLOWED_WS_HOSTS.has(u.hostname)
  } catch {
    return false
  }
}
export function feedUrls() {
  const q = new URLSearchParams(location.search).get('ws')
  const urls = q ? q.split(',').map((s) => s.trim()).filter(isSafeWsUrl) : []
  return urls.length ? urls : [STATE_URL, ACTION_URL]
}
export const feedUrl = () => feedUrls()[0]

export function useFeed() {
  const [frame, setFrame] = useState(null) // { policy, vision, board, at }
  const [status, setStatus] = useState('connecting') // connecting | live | stale | offline
  const [lat, setLat] = useState([])
  const [hist, setHist] = useState({ win: [], mine: [], enemy: [], log: [] })
  const [hz, setHz] = useState(0)
  const [frames, setFrames] = useState(0)
  const [serverSource, setServerSource] = useState(null) // what the orchestrator is really reading
  const [sourceError, setSourceError] = useState(null)
  const wanted = useRef(null) // last source the user asked for: (re)sent whenever the state socket opens
  const socks = useRef([])
  const last = useRef(0)
  const stamps = useRef([])

  useEffect(() => {
    let alive = true
    const timers = new Set()
    const urls = feedUrls()
    const latest = { state: null, board: null, action: null }
    const recent = new Map() // timestamp_ms -> state, so an action is paired with the state it answered
    const openCount = { n: 0 }

    const onData = ({ state, action }) => {
      const now = performance.now()
      last.current = now
      let paired = latest.state
      if (state) {
        latest.state = state
        latest.board = decodeBoard(state)
        recent.set(state.timestamp_ms, state)
        if (recent.size > 16) recent.delete(recent.keys().next().value)
        paired = state
      }
      if (action) {
        latest.action = action
        paired = recent.get(action.timestamp_ms) || paired
        stamps.current = [...stamps.current.filter((t) => now - t < 4000), now]
      }
      if (!latest.state && !latest.action) return
      setFrame({ policy: latest.action || undefined, vision: latest.state || undefined, board: latest.board || { units: [], towers: null }, at: now })
      if (action) {
        const g = paired?.global_vector
        setLat((h) => [...h.slice(-59), Number(action.inference_ms) || 0])
        setHist((h) => {
          const log = action.action_card_slot > 0 && (!h.log.length || h.log[0].t !== action.timestamp_ms)
            ? [{ t: action.timestamp_ms, slot: action.action_card_slot, zone: action.action_zone_xy, card: g ? DECK[g[3 + action.action_card_slot]]?.name : null }, ...h.log].slice(0, 8)
            : h.log
          return {
            win: [...h.win.slice(-59), action.win_prob],
            mine: [...h.mine.slice(-59), g ? g[0] * 10 : 0],
            enemy: [...h.enemy.slice(-59), action.est_enemy_elixir],
            log,
          }
        })
        setFrames((n) => n + 1)
      }
      setStatus('live')
    }

    const connect = (url, i) => {
      let attempt = 0
      const open = () => {
        if (!alive) return
        let ws
        try { ws = new WebSocket(url) } catch (err) { console.warn('WebSocket creation failed:', url, err); const t = setTimeout(open, 1500); timers.add(t); return }
        socks.current[i] = ws
        ws.onopen = () => {
          attempt = 0; ws.__open = true; openCount.n += 1; setStatus((s) => (s === 'live' ? s : 'stale'))
          if (i === 0) {
            // a click made while the socket was down is not lost: send it now, else ask which source is live
            try { ws.send(JSON.stringify(wanted.current ? { type: 'set_source', source: wanted.current } : { type: 'get_status' })) } catch (err) { console.debug('Control send on open failed:', err) }
          }
        }
        ws.onmessage = (ev) => {
          let msg
          try { msg = JSON.parse(ev.data) } catch (err) { console.warn('Malformed WebSocket message:', err); return }
          if (msg && (msg.type === 'control_ack' || msg.type === 'status')) {
            if (msg.source) setServerSource(msg.source)
            if (msg.type === 'control_ack') {
              if (msg.ok) { setSourceError(null) } else { setSourceError(msg.error || 'source switch failed'); wanted.current = null; console.warn('Source switch refused:', msg.error) }
            }
            return
          }
          if (msg?.meta?.source) setServerSource(msg.meta.source)
          const parts = classify(msg)
          if (parts.state || parts.action) onData(parts)
        }
        ws.onclose = () => {
          if (!alive) return
          if (ws.__open) openCount.n -= 1
          if (openCount.n === 0) setStatus('offline')
          attempt += 1
          const t = setTimeout(open, Math.min(4000, 400 * attempt))
          timers.add(t)
        }
        ws.onerror = () => { try { ws.close() } catch (err) { console.debug('WebSocket close on error:', err) } }
      }
      open()
    }
    urls.forEach(connect)

    const watch = setInterval(() => {
      const now = performance.now()
      if (last.current && now - last.current > 2500) setStatus((s) => (s === 'live' ? 'stale' : s))
      const nextHz = stamps.current.filter((t) => now - t < 4000).length / 4
      setHz((prev) => (prev === nextHz ? prev : nextHz))
    }, 500)
    return () => {
      alive = false
      timers.forEach(clearTimeout)
      clearInterval(watch)
      socks.current.forEach((s) => { try { s?.close() } catch (err) { console.debug('WebSocket close on cleanup:', err) } })
    }
  }, [])

  // fire-and-forget: tells the orchestrator which source to read ({"source": ...} on the state socket). Never awaited.
  const requestSource = useCallback((source) => {
    wanted.current = source
    setSourceError(null)
    try {
      const ws = socks.current[0]
      if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'set_source', source }))
    } catch (err) {
      console.warn('Failed to send source switch message:', err)
    }
  }, [])
  return { frame, status, lat, hist, hz, frames, requestSource, serverSource, sourceError }
}
