import { DECK } from '../feed.js'
import { asset, clamp } from '../util.js'

function Drop({ n, lg }) {
  return <span className={`cr-drop${lg ? ' cr-drop--lg' : ''}`}><img src={asset('assets/elixir-drop.png')} alt="" /><b>{n}</b></span>
}

function Card({ card, state }) {
  if (!card) return <div className="cr-card" data-state="idle" style={{ opacity: 0.18 }} aria-hidden="true" />
  return (
    <div className="cr-card" data-state={state}>
      <img className="cr-card__img" src={asset(`assets/cards/${card.key}.png`)} alt={card.name} draggable="false" />
      <Drop n={card.cost} />
    </div>
  )
}

export function Elixir({ value }) {
  const v = clamp(value ?? 0, 0, 10)
  return (
    <div className="cr-elixir" data-low={v < 4}>
      <Drop n={Math.floor(v)} lg />
      <div className="cr-elixir__track">{Array.from({ length: 10 }, (_, i) => <i key={i} style={{ '--f': clamp(v - i, 0, 1).toFixed(3) }} />)}</div>
    </div>
  )
}

// hand ids come from global_vector[4..7]; -1 = empty slot. action_card_slot 0 = wait.
export default function Hand({ vision, policy }) {
  const g = vision?.global_vector
  const elixir = g ? g[0] * 10 : null
  const hand = g ? [4, 5, 6, 7].map((i) => DECK[g[i]] || null) : [null, null, null, null]
  const next = g ? DECK[g[12]] || null : null
  const pick = policy ? policy.action_card_slot - 1 : -1
  const state = (card, i) => (!card ? 'idle' : elixir != null && card.cost > elixir ? 'locked' : i === pick ? 'pick' : 'idle')
  // Fanned row under the board (Board tuner: card width 103, fan 8°): slot i is
  // rotated by (i - 1.5) steps and dropped by its distance from the centre.
  return (
    <div className="rail">
      <div className="cr-hand">
        {hand.map((c, i) => (
          <div key={i} className="cr-fan" style={{ '--o': i - 1.5, '--a': Math.abs(i - 1.5) }}><Card card={c} state={state(c, i)} /></div>
        ))}
        <span className="cr-hand__rule" aria-hidden="true" />
        <div className="cr-next"><span>Next</span><Card card={next} state="next" /></div>
      </div>
      <Elixir value={elixir} />
    </div>
  )
}
