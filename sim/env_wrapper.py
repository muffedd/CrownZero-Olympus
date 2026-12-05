"""Gymnasium env over the open-source RoyaleSim battle engine, in the canonical contract (contracts/state_schema.json).

  env = ClashEnv(opponent=bot)      bot.act(obs) -> action, obs is from the bot's own side (None = opponent always waits)
  venv = make_vec(64, make_bot)     gymnasium AsyncVectorEnv, one process per env

obs: spatial_grid [14,16,12], global_vector [20], legal_card_mask [5], legal_tile_mask [8,12]
action: {"action_card_slot": 0-4 (0 = wait), "action_zone_xy": [row 0-7, col 0-11]}, row 0 = enemy end
One step is 500 ms (2 Hz). Illegal actions are played as wait and flagged in info["illegal"].
"""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import royalesim

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "contracts/state_schema.json").read_text())
CARDS = SCHEMA["deck_config"]["cards"]
ARCHETYPES = SCHEMA["deck_config"]["universal_archetypes"]
# Same tower rectangles (tiles) as the phone extractor, so both sources draw the same map.
_CAL = json.loads((ROOT / "vision/calibration.json").read_text())["towers"]
TOWERS = ["ally_left", "ally_right", "ally_king", "enemy_left", "enemy_right", "enemy_king"]  # global_vector 13..18

ENGINE_NAME = {"archers": "Archer"}  # the others are the schema name capitalised
TILE = 18000  # engine units per tile
W, H = 18 * TILE, 32 * TILE
TICKS = 1000 // SCHEMA["decision_hz"] // 50  # engine tick = 50 ms
LOCKOUT = 90  # the engine refuses every deploy before this tick
MATCH_TICKS, PLAY_NORM_TICKS = 180 * 20, 10 * 20

_ty, _tx = np.arange(16) * 2 + 1.0, np.arange(12) * 1.5 + 0.75  # cell centres in tiles
TOWER_CELLS = [np.ix_((_ty >= y0) & (_ty <= y1), (_tx >= x0) & (_tx <= x1))
               for x0, y0, x1, y1 in (_CAL[t]["tiles"] for t in TOWERS)]
# Enemy-side pocket (rows 4-7) unlocked after a princess tower falls: left half cols 0-5, right half cols 6-11.
# Only offered when ClashEnv(allow_enemy_pocket=True); the default keeps the original own-side-only contract.
POCKET_ROWS = slice(4, 8)
POCKET_COLS = (slice(0, 6), slice(6, 12))  # enemy left / right princess tower
OWN_SIDE = np.repeat((_ty >= 17)[:, None], 12, 1).astype(np.float32)

_F = {n: i for i, n in enumerate(royalesim.ENTITY_FIELDS)}
TEAM, KIND, CARD, X, Y, HP, MAX_HP = (_F[n] for n in ("team", "kind", "card_id", "x", "y", "hp", "max_hp"))
KING, PRINCESS = 2, 3  # engine entity kinds


def zone_to_engine(team, row, col):
    """Centre of a tactical zone in the team's view -> engine units (team 0 defends low y, team 1 is rotated 180).

    The centre is on a tile boundary; the extra unit picks the tile nearer home, because zones (4, 0) and (4, 11)
    would otherwise hit the blocked corner tiles beside the river.
    """
    x, y = int((col + .5) * 1.5 * TILE), H - int((row + .5) * 4 * TILE) - 1
    return (x, y) if team == 0 else (W - x, H - y)


class ClashEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, opponent=None, allow_enemy_pocket=False):
        self.opponent = opponent
        self.allow_enemy_pocket = bool(allow_enemy_pocket)
        self.battle = royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2], [0, 1, 2]])
        rows = json.loads(self.battle.catalogue_json())
        name_at, cost_at = (royalesim.CATALOGUE_FIELDS.index(n) for n in ("name", "elixir"))
        ids = {r[name_at]: i for i, r in enumerate(rows)}
        self.deck = [ids[ENGINE_NAME.get(c["name"], c["name"].capitalize())] for c in CARDS]
        for c, k in zip(CARDS, self.deck, strict=True):
            if rows[k][cost_at] != c["cost"]:
                raise ValueError(f"{c['name']}: engine cost {rows[k][cost_at]} != schema {c['cost']}")
        self.card_of = {k: c for k, c in zip(self.deck, CARDS, strict=True)}
        box = gym.spaces.Box
        self.observation_space = gym.spaces.Dict({
            "spatial_grid": box(0, 1, (14, 16, 12), np.float32),
            "global_vector": box(-1, 7, (20,), np.float32),
            "legal_card_mask": box(0, 1, (5,), np.uint8),
            "legal_tile_mask": box(0, 1, (8, 12), np.uint8)})
        self.action_space = gym.spaces.Dict({
            "action_card_slot": gym.spaces.Discrete(5), "action_zone_xy": gym.spaces.MultiDiscrete([8, 12])})

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.battle.reset(seed=int(self.np_random.integers(2**63)), decks=[self.deck, self.deck], shuffle=1,
                          start_tick=0, elixir_milli=None, tower_hp=None, spawns=[])
        self.battle.step([], LOCKOUT)
        self.last_play = [0, 0]
        self._read()
        return self.obs[0], {}

    def step(self, action):
        acts = [action, self.opponent.act(self.obs[1]) if self.opponent else None]
        cmds, illegal = [], [False, False]
        for team, a in enumerate(acts):
            slot = int(a["action_card_slot"]) if a else 0
            if slot == 0:
                continue
            row, col = map(int, a["action_zone_xy"])
            if self._legal(team, slot, row, col):
                cmds.append((team, slot - 1, *zone_to_engine(team, row, col)))
            else:
                illegal[team] = True
        tick, before = self.state["tick"], self.obs[0]["global_vector"][13:19]
        refused = [None, None]
        for (team, *_), (_, reason, *_) in zip(cmds, self.battle.step(cmds, TICKS), strict=True):
            if royalesim.DEPLOY_REASONS[reason] == "OK":
                self.last_play[team] = tick
            else:
                refused[team] = royalesim.DEPLOY_REASONS[reason]
        self._read()
        while not self.state["game_over"] and self.state["tick"] >= self.state["regular_ticks"] + self.state["overtime_ticks"]:
            self.battle.step([], TICKS)  # tiebreak tower drain: the engine takes no more plays, so there is nothing to decide
            self._read()
        lost = before - self.obs[0]["global_vector"][13:19]
        over, winner = bool(self.state["game_over"]), self.state["winner"]
        outcome = {0: 1.0, 1: -1.0}.get(winner, 0.0) if over else 0.0
        # Neutral default: win/loss plus tower damage traded. Reward ablations reweight the parts kept in info.
        damage = float(lost[3:].sum() - lost[:3].sum()) / 3
        info = {"illegal": illegal[0], "opponent_illegal": illegal[1], "refused": refused[0], "opponent_refused": refused[1],
                "outcome": outcome, "tower_damage": damage, "crowns": [p["crowns"] for p in self.state["players"]],
                "enemy_elixir": self.state["players"][1]["elixir_milli"] / 1000}  # label for the aux head, not an input
        return self.obs[0], outcome + damage, over, False, info

    def _legal(self, team, slot, row, col):
        o = self.obs[team]
        if not (1 <= slot <= 4 and 0 <= row < 8 and 0 <= col < 12 and o["legal_card_mask"][slot]):
            return False
        return CARDS[int(o["global_vector"][3 + slot])]["is_spell"] or bool(o["legal_tile_mask"][row, col])

    def _read(self):
        self.state = json.loads(self.battle.state_json())
        self.obs = [self._observe(0), self._observe(1)]

    def _observe(self, team):
        s, me = self.state, self.state["players"][team]
        sp, g, hp = np.zeros((14, 16, 12), np.float32), np.zeros(20, np.float32), [0.0] * 6
        for e in s["entities"]:
            x, y = (e[X], H - e[Y]) if team == 0 else (W - e[X], e[Y])  # this team's view, y = 0 at the enemy end
            foe, frac = e[TEAM] != team, min(max(e[HP] / e[MAX_HP], 0.0), 1.0)
            if e[KIND] in (KING, PRINCESS):
                hp[3 * foe + (2 if e[KIND] == KING else int(x > W // 2))] = frac
            elif e[CARD] in self.card_of:
                ch = 6 * foe + ARCHETYPES.index(self.card_of[e[CARD]]["archetype"])
                r, c = min(max(y // (2 * TILE), 0), 15), min(max(2 * x // (3 * TILE), 0), 11)
                sp[ch, r, c] = max(sp[ch, r, c], frac)  # units sharing a cell: the healthiest one
        sp[13] = OWN_SIDE
        if self.allow_enemy_pocket:
            for tower_hp, cols in zip(hp[3:5], POCKET_COLS):  # enemy left, enemy right princess
                if tower_hp <= 0:
                    sp[13][POCKET_ROWS, cols] = 1
        for cells, f in zip(TOWER_CELLS, hp, strict=True):
            sp[12][cells] = f
            if f > 0:
                sp[13][cells] = 0
        g[0] = me["elixir_milli"] // 10 / 1000  # rounded down, so a float never makes a card look affordable early
        g[1] = min(s["tick"] / MATCH_TICKS, 1)
        g[2], g[3] = s["elixir_rate"] >= 2, s["overtime"]
        g[4:8] = -1
        mask = np.array([1, 0, 0, 0, 0], np.uint8)
        for i, k in enumerate(me["hand"]):
            if k in self.card_of:
                c = self.card_of[k]
                g[4 + i], g[8 + i] = c["id"], c["cost"] / 10
                mask[1 + i] = me["elixir_milli"] >= c["cost"] * 1000
        g[12] = self.card_of[me["next_card"]]["id"] if me["next_card"] in self.card_of else -1
        g[13:19] = hp
        g[19] = min((s["tick"] - self.last_play[team]) / PLAY_NORM_TICKS, 1)
        return {"spatial_grid": sp, "global_vector": g, "legal_card_mask": mask,
                "legal_tile_mask": sp[13].reshape(8, 2, 12).min(1).astype(np.uint8)}


def make_vec(n, make_opponent=lambda i: None, allow_enemy_pocket=False):
    """n envs in n processes. make_opponent(i) builds env i's own bot, so seeds can differ."""
    return gym.vector.AsyncVectorEnv(
        [lambda i=i: ClashEnv(make_opponent(i), allow_enemy_pocket=allow_enemy_pocket) for i in range(n)])


if __name__ == "__main__":  # benchmark: python -m sim.env_wrapper [n_envs] [steps]
    import sys, time
    n, steps = (int(a) for a in (sys.argv[1:] + ["64", "300"][len(sys.argv) - 1:])[:2])
    venv = make_vec(n)
    venv.reset(seed=0)
    venv.action_space.seed(0)
    acts = [venv.action_space.sample() for _ in range(50)]
    t = time.perf_counter()
    for i in range(steps):
        venv.step(acts[i % 50])
    print(f"{n} envs: {n * steps / (time.perf_counter() - t):.0f} env steps/s (random agent, waiting opponent)")
    venv.close()
