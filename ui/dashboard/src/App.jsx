import { useCallback, useEffect, useState } from 'react'
import { useFeed } from './feed.js'
import Sidebar, { useSidebar } from './components/Sidebar.jsx'
import { Topbar, Heading } from './components/Toolbar.jsx'
import Arena, { Sprite } from './components/Arena.jsx'
import Hand from './components/Hand.jsx'
import { WinProbCard, ElixirCard, EnemyElixirTile, LatencyTile, Top3Card, RecentCard, TowersCard, MatchCard } from './components/Monitor.jsx'
import Proof from './components/Proof.jsx'

export default function App() {
  const { frame, status, lat, hist, hz, frames, requestSource, serverSource, sourceError } = useFeed()
  const [tab, setTab] = useState(location.hash === '#proof' ? 'proof' : 'live')
  // the toggle shows the source the orchestrator really reads; a click shows as pending until the server confirms it
  const [pending, setPending] = useState(null)
  useEffect(() => {
    if (sourceError || (pending && pending === serverSource)) setPending(null)
  }, [serverSource, sourceError, pending])
  const source = pending || serverSource || 'local_sim'
  const [sb, setSb] = useSidebar()
  const p = frame?.policy
  const onSource = useCallback((s) => {
    setPending(s)
    requestSource(s)
  }, [requestSource])
  const stale = status === 'offline' || status === 'connecting'

  const g = frame?.vision?.global_vector
  const sub = status === 'live' && g ? `Match ${Math.floor((g[1] * 180) / 60)}:${String(Math.floor(g[1] * 180) % 60).padStart(2, '0')} · ${hz.toFixed(1)} decisions per second` : 'Waiting for the policy server'
  const subLine = sourceError ? `Live USB Phone failed: ${sourceError}` : pending ? `Switching to ${pending === 'usb_phone' ? 'Live USB Phone' : 'Local Simulator'}…` : sub

  return (
    <div className="app">
      <a href="#main-content" className="skip-link">Skip to main content</a>
      <Sprite />
      <Sidebar state={sb} setState={setSb} tab={tab} onTab={setTab} status={status} />
      <main id="main-content" className="main" tabIndex={-1}>
        <Topbar title={tab === 'live' ? 'Live battle' : 'Proof of learning'} lastAt={frame?.at} status={status} />
        <div className="scroll">
          {tab === 'live' ? (
            <div className="page" data-stale={stale}>
              <Heading title="Live battle" sub={subLine} source={source} onSource={onSource} />
              <div className="row-a">
                <section className="card hero-card" aria-labelledby="board-heading">
                  <header className="card__h"><h2 id="board-heading">Board</h2><em aria-live="polite">{p ? (p.action_card_slot === 0 ? 'Holding elixir (wait)' : `Plays slot ${p.action_card_slot} at ${p.action_zone_xy?.join(', ')}`) : ''}</em></header>
                  <div className="hero">
                    <Arena board={frame?.board} heat={p?.heatmap_8x12} zone={p?.action_zone_xy} plays={p?.top3_plays} />
                    <Hand vision={frame?.vision} policy={p} />
                  </div>
                </section>
                <div className="stack">
                  <Top3Card plays={p?.top3_plays} />
                  <RecentCard log={hist.log} />
                </div>
              </div>
              <div className="row-b">
                <WinProbCard hist={hist} />
                <ElixirCard hist={hist} />
              </div>
              <div className="grid3">
                <EnemyElixirTile hist={hist} />
                <LatencyTile lat={lat} />
                <MatchCard vision={frame?.vision} status={status} hz={hz} lat={lat} frames={frames} board={frame?.board} />
              </div>
              <TowersCard towers={frame?.board?.towers} />
            </div>
          ) : <><h1 className="sr-only">Proof of learning</h1><Proof /></>}
        </div>
      </main>
    </div>
  )
}
