"""Fast 2 Hz Clash Royale Gymnasium simulator matching contracts/state_schema.json.

Pure NumPy/Python game physics for the locked 8-card training deck.
Contains no learned policy logic and no hardcoded gameplay heuristics.
"""

from __future__ import annotations

import json
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np

from contracts.frame_validators import StateFrame, Validators
from sim.fast_sim import run_substeps_fast
from sim.league_domain_rand import DomainRandomizationWrapper
from sim.league_opponents import PassiveBot

__all__ = [
    "CARD_SPECS",
    "DEFAULT_REWARD_CONFIG",
    "ClashRoyaleEnv",
    "VectorizedClashEnv",
]

_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "contracts" / "state_schema.json"
_SCHEMA = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

# Arena geometry on the canonical [14, 16, 12] spatial grid and [8, 12] tactical grid.
# Spatial rows 0..7 are the enemy half (row 0 = enemy king).
# Spatial rows 8..15 are the ally half (row 15 = ally king).
# River lies along y = 8.0; bridges sit at columns 2 (x = 2.5) and 9 (x = 9.5).
ARENA_ROWS = 16
ARENA_COLS = 12
TACTICAL_ROWS = 8
TACTICAL_COLS = 12
RIVER_Y = 8.0
BRIDGE_XS = (2.5, 9.5)
BRIDGE_HALF_WIDTH = 0.85

# Match timing at 2 Hz (dt = 0.5 s per tick).
DT = 0.5
# Internal physics sub-stepping: cooldowns/movement resolve on a 0.125 s grid so attack
# speeds such as 0.8 s (towers), 0.9 s (Archers) and 1.2 s (Knight) do not collapse onto
# multiples of the 0.5 s decision tick.
SUBSTEPS = 4
SUB_DT = DT / SUBSTEPS
REGULATION_TICKS = 360  # 3 minutes
DOUBLE_ELIXIR_TICK = 240  # final 60s of regulation + overtime
OVERTIME_TICKS = 120  # +60s sudden-death overtime
MAX_TICKS = REGULATION_TICKS + OVERTIME_TICKS  # 480

# Elixir parameters.
STARTING_ELIXIR = 5.0
ELIXIR_MAX = 10.0
ELIXIR_REGEN_1X = 0.178
ELIXIR_REGEN_2X = 0.357
ELIXIR_EPS = 1e-3
PLAY_NORM_TICKS = 20.0  # 10 seconds at 2 Hz (matches vision/state_extractor.py)

# Archetype -> spatial channel offset (ally 0..5, enemy 6..11).
ARCHETYPE_TO_CHANNEL: dict[str, int] = {
    "ground_tank": 0,
    "swarm": 1,
    "ranged_dps": 2,
    "air_unit": 3,
    "building_targeter": 4,
    "building_or_spawner": 5,
}

# Tower definitions (Tournament Standard Level 11).
PRINCESS_MAX_HP = 3052.0
PRINCESS_DAMAGE = 109.0
PRINCESS_HIT_SPEED = 0.8
PRINCESS_RANGE = 4.25
PRINCESS_RADIUS = 1.0

KING_MAX_HP = 4824.0
KING_DAMAGE = 109.0
KING_HIT_SPEED = 1.0
KING_RANGE = 4.0
KING_RADIUS = 1.1

# Symmetric tower layout in world coordinates (y in [0, 16], x in [0, 12]).
# Footprints align cleanly with 2-row tactical tiles and 180-degree rotation symmetry.
# (side, role): (center_y, center_x, row_slice, col_slice)
TOWER_LAYOUT = {
    (0, "left"): (13.0, 2.0, (12, 14), (1, 3)),
    (0, "right"): (13.0, 10.0, (12, 14), (9, 11)),
    (0, "king"): (15.0, 6.0, (14, 16), (5, 7)),
    (1, "left"): (3.0, 2.0, (2, 4), (1, 3)),
    (1, "right"): (3.0, 10.0, (2, 4), (9, 11)),
    (1, "king"): (1.0, 6.0, (0, 2), (5, 7)),
}

# Spawn formation offsets (dy, dx) by spawn count.
_FORMATIONS: dict[int, tuple[tuple[float, float], ...]] = {
    1: ((0.0, 0.0),),
    2: ((0.0, -0.35), (0.0, 0.35)),
    3: ((-0.28, 0.0), (0.24, -0.35), (0.24, 0.35)),
}


@dataclass(frozen=True)
class CardSpec:
    """One card of the locked deck: id, name, elixir cost, archetype and spawn data."""
    card_id: int
    name: str
    cost: int
    archetype: str
    is_spell: bool
    channel: int  # 0..5 for troops, -1 for spells
    spawn_count: int = 1
    hp: float = 0.0
    damage: float = 0.0
    hit_speed: float = 1.0
    speed: float = 0.0  # grid units / second
    attack_range: float = 0.0  # grid units
    sight_range: float = 3.5  # grid units
    splash_radius: float = 0.0
    flying: bool = False
    hits_air: bool = False
    targets_buildings_only: bool = False
    deploy_ticks: int = 2
    spell_radius: float = 0.0
    spell_tower_damage: float = 0.0
    spell_base_ticks: int = 1


# Tournament Standard Level 11 physics stats for the locked 8-card deck.
_CARD_PHYSICS: dict[str, dict[str, Any]] = {
    "knight": {
        "spawn_count": 1,
        "hp": 1766.0,
        "damage": 202.0,
        "hit_speed": 1.2,
        "speed": 1.0,
        "attack_range": 0.85,
        "sight_range": 3.2,
        "splash_radius": 0.0,
        "flying": False,
        "hits_air": False,
        "targets_buildings_only": False,
        "deploy_ticks": 2,
    },
    "archers": {
        "spawn_count": 2,
        "hp": 304.0,
        "damage": 107.0,
        "hit_speed": 0.9,
        "speed": 1.0,
        "attack_range": 3.0,
        "sight_range": 3.6,
        "splash_radius": 0.0,
        "flying": False,
        "hits_air": True,
        "targets_buildings_only": False,
        "deploy_ticks": 2,
    },
    "giant": {
        "spawn_count": 1,
        "hp": 4091.0,
        "damage": 254.0,
        "hit_speed": 1.5,
        "speed": 0.72,
        "attack_range": 0.95,
        "sight_range": 4.0,
        "splash_radius": 0.0,
        "flying": False,
        "hits_air": False,
        "targets_buildings_only": True,
        "deploy_ticks": 2,
    },
    "musketeer": {
        "spawn_count": 1,
        "hp": 720.0,
        "damage": 218.0,
        "hit_speed": 1.0,
        "speed": 1.0,
        "attack_range": 3.5,
        "sight_range": 3.8,
        "splash_radius": 0.0,
        "flying": False,
        "hits_air": True,
        "targets_buildings_only": False,
        "deploy_ticks": 2,
    },
    "valkyrie": {
        "spawn_count": 1,
        "hp": 1908.0,
        "damage": 267.0,
        "hit_speed": 1.5,
        "speed": 1.0,
        "attack_range": 0.9,
        "sight_range": 3.2,
        "splash_radius": 1.4,
        "flying": False,
        "hits_air": False,
        "targets_buildings_only": False,
        "deploy_ticks": 2,
    },
    "minions": {
        "spawn_count": 3,
        "hp": 230.0,
        "damage": 102.0,
        "hit_speed": 1.0,
        "speed": 1.45,
        "attack_range": 1.25,
        "sight_range": 3.5,
        "splash_radius": 0.0,
        "flying": True,
        "hits_air": True,
        "targets_buildings_only": False,
        "deploy_ticks": 2,
    },
    "fireball": {
        "damage": 689.0,
        "spell_tower_damage": 207.0,
        "spell_radius": 1.6,
        "spell_base_ticks": 1,
    },
    "arrows": {
        "damage": 366.0,
        "spell_tower_damage": 110.0,
        "spell_radius": 2.4,
        "spell_base_ticks": 1,
    },
}


def _load_card_specs() -> dict[int, CardSpec]:
    specs: dict[int, CardSpec] = {}
    for entry in _SCHEMA["deck_config"]["cards"]:
        cid = int(entry["id"])
        name = str(entry["name"])
        cost = int(entry["cost"])
        archetype = str(entry["archetype"])
        is_spell = bool(entry["is_spell"])
        channel = -1 if is_spell else ARCHETYPE_TO_CHANNEL[archetype]
        phys = _CARD_PHYSICS[name]
        specs[cid] = CardSpec(
            card_id=cid,
            name=name,
            cost=cost,
            archetype=archetype,
            is_spell=is_spell,
            channel=channel,
            **phys,
        )
    return specs


CARD_SPECS: dict[int, CardSpec] = _load_card_specs()
NUM_CARDS = len(CARD_SPECS)

DEFAULT_REWARD_CONFIG: dict[str, float] = {
    "princess_damage_weight": 2.0,
    "king_damage_weight": 3.0,
    "defense_weight": 1.0,
    "crown_reward": 1.5,
    "win_reward": 5.0,
    "elixir_trade_weight": 0.05,
    "elixir_leak_penalty": 0.02,
    "time_penalty": 0.0,
}

# Potential-based reward shaping (Ng, Harada & Russell, ICML 1999):
#   F(s, s') = gamma * Phi(s') - Phi(s),  Phi(terminal) = 0.
PBRS_CROWN_WEIGHT = 0.25
PBRS_TOWER_WEIGHT = 0.15
PBRS_ELIXIR_WEIGHT = 0.05
FIREBALL_KNOCKBACK = 1.0  # tiles
KNOCKBACK_HP_LIMIT = 3000.0  # heavier troops (Giant) are immune


class _Tower:
    __slots__ = (
        "side",
        "role",
        "y",
        "x",
        "r0",
        "r1",
        "c0",
        "c1",
        "max_hp",
        "hp",
        "damage",
        "hit_speed",
        "attack_range",
        "radius",
        "active",
        "attack_cd",
    )

    def __init__(self, side: int, role: str) -> None:
        self.side = side
        self.role = role
        y, x, (r0, r1), (c0, c1) = TOWER_LAYOUT[(side, role)]
        self.y = y
        self.x = x
        self.r0 = r0
        self.r1 = r1
        self.c0 = c0
        self.c1 = c1
        if role == "king":
            self.max_hp = KING_MAX_HP
            self.damage = KING_DAMAGE
            self.hit_speed = KING_HIT_SPEED
            self.attack_range = KING_RANGE
            self.radius = KING_RADIUS
            self.active = False
        else:
            self.max_hp = PRINCESS_MAX_HP
            self.damage = PRINCESS_DAMAGE
            self.hit_speed = PRINCESS_HIT_SPEED
            self.attack_range = PRINCESS_RANGE
            self.radius = PRINCESS_RADIUS
            self.active = True
        self.hp = self.max_hp
        self.attack_cd = 0.0

    @property
    def alive(self) -> bool:
        """True while the unit has hit points left."""
        return self.hp > 0.0

    @property
    def hp_norm(self) -> float:
        """Hit points as a fraction of the maximum (0 when dead)."""
        return 0.0 if self.hp <= 0.0 else self.hp / self.max_hp


class _Unit:
    __slots__ = (
        "uid",
        "side",
        "spec",
        "y",
        "x",
        "hp",
        "max_hp",
        "elixir_value",
        "deploy_ticks",
        "attack_cd",
        "target_uid",
    )

    def __init__(self, uid: int, side: int, spec: CardSpec, y: float, x: float) -> None:
        self.uid = uid
        self.side = side
        self.spec = spec
        self.y = y
        self.x = x
        self.hp = spec.hp
        self.max_hp = spec.hp
        self.elixir_value = float(spec.cost) / float(spec.spawn_count)
        self.deploy_ticks = spec.deploy_ticks
        self.attack_cd = 0.0
        self.target_uid = 0  # sticky aggro lock (0 = none; uids start at 1)


class _Spell:
    __slots__ = (
        "side",
        "spec",
        "y",
        "x",
        "ticks_remaining",
    )

    def __init__(self, side: int, spec: CardSpec, y: float, x: float, ticks_remaining: int) -> None:
        self.side = side
        self.spec = spec
        self.y = y
        self.x = x
        self.ticks_remaining = ticks_remaining


class _PlayerState:
    __slots__ = ("side", "elixir", "hand", "queue", "ticks_since_play", "towers")

    def __init__(self, side: int, rng: np.random.Generator) -> None:
        self.side = side
        self.elixir = STARTING_ELIXIR
        order = rng.permutation(NUM_CARDS).tolist()
        self.hand: list[int] = order[:4]
        self.queue: deque[int] = deque(order[4:])
        self.ticks_since_play: int = 0
        self.towers: list[_Tower] = [
            _Tower(side, "left"),
            _Tower(side, "right"),
            _Tower(side, "king"),
        ]

    def cycle_slot(self, hand_idx: int) -> int:
        """Play the card in hand slot ``hand_idx``: it goes to the back of the queue and the next queued card takes the slot. Returns the played card id."""
        played_id = self.hand[hand_idx]
        self.queue.append(played_id)
        self.hand[hand_idx] = self.queue.popleft()
        return played_id


class ClashRoyaleEnv(gym.Env):
    """Fast 2 Hz Clash Royale Gymnasium environment for the locked 8-card deck."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        opponent: Any = None,
        reward_config: dict[str, float] | None = None,
        seed: int | None = None,
        use_pbrs: bool = True,
        pbrs_gamma: float = 0.995,
    ) -> None:
        super().__init__()
        self.use_pbrs = bool(use_pbrs)
        self.pbrs_gamma = float(pbrs_gamma)
        self._phi_prev: float = 0.0
        self._opponent = PassiveBot() if opponent is None else opponent
        self.reward_config = dict(DEFAULT_REWARD_CONFIG)
        if reward_config:
            self.reward_config.update(reward_config)
            # Optional alias support: tower_damage_weight scales both princess and king weights.
            if "tower_damage_weight" in reward_config and "princess_damage_weight" not in reward_config:
                w = float(reward_config["tower_damage_weight"])
                self.reward_config["princess_damage_weight"] = w
                if "king_damage_weight" not in reward_config:
                    self.reward_config["king_damage_weight"] = 1.5 * w

        self.observation_space = gym.spaces.Dict(
            {
                "spatial_grid": gym.spaces.Box(
                    low=0.0, high=1.0, shape=(14, ARENA_ROWS, ARENA_COLS), dtype=np.float32
                ),
                "global_vector": gym.spaces.Box(
                    low=-1.0, high=float(NUM_CARDS - 1), shape=(20,), dtype=np.float32
                ),
                "legal_card_mask": gym.spaces.Box(
                    low=0, high=1, shape=(5,), dtype=np.uint8
                ),
                "legal_tile_mask": gym.spaces.Box(
                    low=0, high=1, shape=(TACTICAL_ROWS, TACTICAL_COLS), dtype=np.uint8
                ),
            }
        )
        self.action_space = gym.spaces.Dict(
            {
                "action_card_slot": gym.spaces.Discrete(5),
                "action_zone_xy": gym.spaces.MultiDiscrete([TACTICAL_ROWS, TACTICAL_COLS]),
            }
        )

        self._rng = np.random.default_rng(seed)
        self.tick: int = 0
        self._next_uid: int = 1
        self._players: tuple[_PlayerState, _PlayerState] | None = None
        self._units: list[_Unit] = []
        self._spells: list[_Spell] = []
        self._done: bool = False

        # Reusable observation buffers (copied on return).
        self._spatial_buf = np.zeros((14, ARENA_ROWS, ARENA_COLS), dtype=np.float32)
        self._global_buf = np.zeros(20, dtype=np.float32)
        self._enemy_spatial_buf = np.zeros((14, ARENA_ROWS, ARENA_COLS), dtype=np.float32)
        self._enemy_global_buf = np.zeros(20, dtype=np.float32)

    @property
    def opponent(self) -> Any:
        """The current opponent policy."""
        return self._opponent

    def set_opponent(self, opponent: Any) -> None:
        """Swap opponent policy (ScriptedOpponent or callable fn(obs) -> action)."""
        self._opponent = PassiveBot() if opponent is None else opponent

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options and "opponent" in options:
            self.set_opponent(options["opponent"])

        self.tick = 0
        self._next_uid = 1
        self._done = False
        self._players = (
            _PlayerState(0, self._rng),
            _PlayerState(1, self._rng),
        )
        self._units = []
        self._spells = []
        self._phi_prev = self._potential()

        obs = self._build_obs(side=0, copy=True)
        info = self._build_info(illegal_action=False)
        return obs, info

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self._players is None:
            raise RuntimeError("reset() must be called before step()")

        ally, enemy = self._players

        # Snapshot pre-step tower HP fractions and crowns for potential-based shaping.
        prev_ally_left = ally.towers[0].hp_norm
        prev_ally_right = ally.towers[1].hp_norm
        prev_ally_king = ally.towers[2].hp_norm
        prev_enemy_left = enemy.towers[0].hp_norm
        prev_enemy_right = enemy.towers[1].hp_norm
        prev_enemy_king = enemy.towers[2].hp_norm
        prev_ally_crowns = self._crowns_for(0)
        prev_enemy_crowns = self._crowns_for(1)

        # Query opponent simultaneously before mutating board state.
        enemy_action = self._query_opponent()

        # Execute both players' actions.
        ally_played, ally_illegal = self._apply_action(0, action)
        enemy_played, _ = self._apply_action(1, enemy_action)

        # Advance 0.5s decision tick (4 x 0.125s physics sub-steps).
        killed_enemy_elixir, killed_ally_elixir = self._simulate_tick()

        # Advance match clock and regenerate elixir.
        self.tick += 1
        regen = ELIXIR_REGEN_2X if self.tick >= DOUBLE_ELIXIR_TICK else ELIXIR_REGEN_1X

        ally_raw_elixir = ally.elixir + regen
        ally_leaked = max(0.0, ally_raw_elixir - ELIXIR_MAX)
        ally.elixir = ELIXIR_MAX if ally_raw_elixir > ELIXIR_MAX else ally_raw_elixir

        enemy_raw_elixir = enemy.elixir + regen
        enemy.elixir = ELIXIR_MAX if enemy_raw_elixir > ELIXIR_MAX else enemy_raw_elixir

        ally.ticks_since_play = 0 if ally_played else ally.ticks_since_play + 1
        enemy.ticks_since_play = 0 if enemy_played else enemy.ticks_since_play + 1

        # Compute updated crowns and termination.
        ally_crowns = self._crowns_for(0)
        enemy_crowns = self._crowns_for(1)

        terminated = False
        if not ally.towers[2].alive or not enemy.towers[2].alive:
            terminated = True
        elif self.tick == REGULATION_TICKS and ally_crowns != enemy_crowns:
            terminated = True
        elif self.tick > REGULATION_TICKS and ally_crowns != enemy_crowns:
            terminated = True
        elif self.tick >= MAX_TICKS:
            terminated = True

        self._done = terminated
        truncated = False

        # Compute dense potential-based reward + terminal reward.
        cfg = self.reward_config
        enemy_princess_delta = (prev_enemy_left - enemy.towers[0].hp_norm) + (
            prev_enemy_right - enemy.towers[1].hp_norm
        )
        enemy_king_delta = prev_enemy_king - enemy.towers[2].hp_norm
        ally_princess_delta = (prev_ally_left - ally.towers[0].hp_norm) + (
            prev_ally_right - ally.towers[1].hp_norm
        )
        ally_king_delta = prev_ally_king - ally.towers[2].hp_norm

        w_p = cfg["princess_damage_weight"]
        w_k = cfg["king_damage_weight"]
        w_def = cfg["defense_weight"]

        reward = (
            w_p * enemy_princess_delta
            + w_k * enemy_king_delta
            - w_def * (w_p * ally_princess_delta + w_k * ally_king_delta)
        )
        reward += cfg["crown_reward"] * float(
            (ally_crowns - prev_ally_crowns) - (enemy_crowns - prev_enemy_crowns)
        )
        reward += cfg["elixir_trade_weight"] * (killed_enemy_elixir - killed_ally_elixir)
        if ally_leaked > 0.0:
            reward -= cfg["elixir_leak_penalty"] * (ally_leaked / ELIXIR_REGEN_1X)
        reward -= cfg["time_penalty"]

        if terminated:
            if ally_crowns > enemy_crowns:
                reward += cfg["win_reward"]
            elif ally_crowns < enemy_crowns:
                reward -= cfg["win_reward"]

        # Potential-based shaping F = gamma * Phi(s') - Phi(s), with Phi(terminal) = 0.
        shaping = 0.0
        if self.use_pbrs:
            phi_next = 0.0 if terminated else self._potential()
            shaping = self.pbrs_gamma * phi_next - self._phi_prev
            self._phi_prev = phi_next
            reward += shaping

        obs = self._build_obs(side=0, copy=True)
        info = self._build_info(illegal_action=ally_illegal)
        info["pbrs_shaping"] = float(shaping)
        return obs, float(reward), terminated, truncated, info

    def _potential(self) -> float:
        """Phi(s) = 0.25 dC + 0.15 (sum own tower hp - sum opp tower hp) + 0.05 (e_ally - e_enemy) / 10."""
        ally, enemy = self._players
        crown_diff = self._crowns_for(0) - self._crowns_for(1)
        own_hp = sum(t.hp_norm for t in ally.towers)
        opp_hp = sum(t.hp_norm for t in enemy.towers)
        return (
            PBRS_CROWN_WEIGHT * float(crown_diff)
            + PBRS_TOWER_WEIGHT * (own_hp - opp_hp)
            + PBRS_ELIXIR_WEIGHT * (ally.elixir - enemy.elixir) / ELIXIR_MAX
        )

    def _query_opponent(self) -> dict[str, Any]:
        opp = self._opponent
        if opp is None:
            return {"action_card_slot": 0, "action_zone_xy": [0, 0]}
        enemy_obs = self._build_obs(side=1, copy=False)
        if hasattr(opp, "act") and callable(opp.act):
            return opp.act(enemy_obs)
        if callable(opp):
            return opp(enemy_obs)
        raise TypeError(f"opponent must expose .act(obs) or be callable, got {type(opp).__name__}")

    def _apply_action(self, side: int, action: dict[str, Any]) -> tuple[bool, bool]:
        """Execute a player's action. Returns (played, illegal)."""
        slot = int(action["action_card_slot"])
        if slot == 0:
            return False, False
        if slot < 1 or slot > 4:
            return False, True

        zone = action["action_zone_xy"]
        tr = int(zone[0])
        tc = int(zone[1])
        if tr < 0 or tr >= TACTICAL_ROWS or tc < 0 or tc >= TACTICAL_COLS:
            return False, True

        player = self._players[side]
        hand_idx = slot - 1
        card_id = player.hand[hand_idx]
        spec = CARD_SPECS[card_id]

        # Enforce elixir affordability (consistent with Validators.expected_card_mask).
        if float(spec.cost) / ELIXIR_MAX > float(np.float32(player.elixir / ELIXIR_MAX)) + Validators._ATOL:
            return False, True

        # Enforce troop placement legality; spells can target any tactical tile.
        if not spec.is_spell:
            if not self._is_tactical_tile_legal(side, tr, tc):
                return False, True

        # Deduct elixir and rotate hand.
        player.elixir = max(0.0, player.elixir - float(spec.cost))
        player.cycle_slot(hand_idx)

        # Convert local tactical (tr, tc) to world coordinates (y, x).
        if side == 0:
            wy = 2.0 * tr + 1.0
            wx = float(tc) + 0.5
        else:
            wy = 15.0 - 2.0 * tr
            wx = 11.5 - float(tc)

        if spec.is_spell:
            king = player.towers[2]
            dist = math.hypot(wy - king.y, wx - king.x)
            travel = spec.spell_base_ticks + (1 if spec.name == "fireball" and dist > 9.0 else 0)
            self._spells.append(_Spell(side, spec, wy, wx, travel))
        else:
            offsets = _FORMATIONS[spec.spawn_count]
            # Keep squad members on the same side of the river as their spawn center.
            y_lo = 8.15 if wy >= RIVER_Y else 0.2
            y_hi = 15.8 if wy >= RIVER_Y else 7.85
            for dy, dx in offsets:
                uy = wy + (dy if side == 0 else -dy)
                ux = wx + (dx if side == 0 else -dx)
                uy = min(y_hi, max(y_lo, uy))
                ux = min(11.8, max(0.2, ux))
                self._units.append(_Unit(self._next_uid, side, spec, uy, ux))
                self._next_uid += 1

        return True, False

    def _simulate_tick(self) -> tuple[float, float]:
        """Run one 0.5s decision tick as 4 x 0.125s physics sub-steps.

        Returns (killed_enemy_elixir, killed_ally_elixir). Spell elixir is booked as spent
        by the caster, so a missed spell is never free in the elixir-trade accounting.
        """
        players = self._players
        units = self._units
        spells = self._spells

        # 1. Tick deploy timers once per decision tick.
        for u in units:
            if u.deploy_ticks > 0:
                u.deploy_ticks -= 1

        spell_ally_cost = 0.0
        spell_enemy_cost = 0.0

        # 2. Advance and detonate spell projectiles (deploying units are untargetable).
        if spells:
            remaining_spells: list[_Spell] = []
            for sp in spells:
                sp.ticks_remaining -= 1
                if sp.ticks_remaining > 0:
                    remaining_spells.append(sp)
                    continue
                if sp.side == 0:
                    spell_ally_cost += float(sp.spec.cost)
                else:
                    spell_enemy_cost += float(sp.spec.cost)
                enemy_side = 1 - sp.side
                r_sq = sp.spec.spell_radius * sp.spec.spell_radius
                dmg = sp.spec.damage
                knock = sp.spec.name == "fireball"
                for u in units:
                    if u.side == enemy_side and u.hp > 0.0 and u.deploy_ticks <= 0:
                        dy = u.y - sp.y
                        dx = u.x - sp.x
                        if dy * dy + dx * dx <= r_sq:
                            u.hp -= dmg
                            if knock and u.hp > 0.0:
                                self._knockback_unit(u, sp.y, sp.x, FIREBALL_KNOCKBACK)
                t_dmg = sp.spec.spell_tower_damage
                for t in players[enemy_side].towers:
                    if t.alive:
                        eff_r = sp.spec.spell_radius + t.radius
                        dy = t.y - sp.y
                        dx = t.x - sp.x
                        if dy * dy + dx * dx <= eff_r * eff_r:
                            self._damage_tower(t, t_dmg)
            self._spells = remaining_spells

        # 3-5. Towers fire, units target / move / attack (4x sub-steps), and soft separation.
        if not run_substeps_fast(units, players):
            by_uid = {u.uid: u for u in units}
            for _ in range(SUBSTEPS):
                self._substep(units, by_uid)

            n_units = len(units)
            if n_units > 1:
                for i in range(n_units):
                    ui = units[i]
                    if ui.hp <= 0.0:
                        continue
                    for j in range(i + 1, n_units):
                        uj = units[j]
                        if uj.hp <= 0.0 or ui.spec.flying != uj.spec.flying:
                            continue
                        dy = uj.y - ui.y
                        dx = uj.x - ui.x
                        d2 = dy * dy + dx * dx
                        if d2 < 0.12:
                            if d2 < 1e-6:
                                dy, dx, dist = 0.0, 0.1, 0.1
                            else:
                                dist = math.sqrt(d2)
                            push = 0.08 * (0.35 - dist) / dist
                            ny = dy * push
                            nx = dx * push
                            # Do not push ground units into non-bridge river water.
                            ui.x = min(11.8, max(0.2, ui.x - nx))
                            uj.x = min(11.8, max(0.2, uj.x + nx))
                            if ui.spec.flying or abs(ui.y - RIVER_Y) > 0.35:
                                ui.y = min(15.8, max(0.2, ui.y - ny))
                            if uj.spec.flying or abs(uj.y - RIVER_Y) > 0.35:
                                uj.y = min(15.8, max(0.2, uj.y + ny))

        # 6. Collect dead units and compute realized elixir trades.
        killed_enemy_elixir = spell_enemy_cost
        killed_ally_elixir = spell_ally_cost
        alive_units: list[_Unit] = []
        for u in units:
            if u.hp > 0.0:
                alive_units.append(u)
            elif u.side == 1:
                killed_enemy_elixir += u.elixir_value
            else:
                killed_ally_elixir += u.elixir_value
        self._units = alive_units

        # 7. Sync King Tower destruction (3-crown win zeros remaining princess towers).
        for side in (0, 1):
            towers = players[side].towers
            if not towers[2].alive:
                towers[0].hp = 0.0
                towers[1].hp = 0.0

        return killed_enemy_elixir, killed_ally_elixir

    def _substep(self, units: list[_Unit], by_uid: dict[int, _Unit]) -> None:
        """One 0.125s physics sub-step: cooldowns, tower fire, unit targeting/movement/attacks.

        Cooldowns keep their sub-step remainder (cd in (-SUB_DT, 0] after expiry) so the
        long-run attack rate matches hit_speed exactly instead of rounding up.
        """
        players = self._players

        for u in units:
            if u.attack_cd > 0.0:
                u.attack_cd -= SUB_DT
        for p in players:
            for t in p.towers:
                if t.attack_cd > 0.0:
                    t.attack_cd -= SUB_DT

        # Towers fire at the nearest alive, deployed enemy unit in range (hits ground and air).
        for side in (0, 1):
            enemy_side = 1 - side
            for t in players[side].towers:
                if not t.alive or not t.active or t.attack_cd > 0.0:
                    continue
                best_u: _Unit | None = None
                best_d2 = t.attack_range * t.attack_range
                ty = t.y
                tx = t.x
                for u in units:
                    if u.side == enemy_side and u.hp > 0.0 and u.deploy_ticks <= 0:
                        dy = u.y - ty
                        dx = u.x - tx
                        d2 = dy * dy + dx * dx
                        if d2 <= best_d2:
                            best_d2 = d2
                            best_u = u
                if best_u is not None:
                    best_u.hp -= t.damage
                    t.attack_cd += t.hit_speed

        # Units target, move (with bridge lane routing), and attack.
        for u in units:
            if u.hp <= 0.0 or u.deploy_ticks > 0:
                continue
            spec = u.spec
            enemy_side = 1 - u.side
            enemy_towers = players[enemy_side].towers

            target_u: _Unit | None = None
            target_t: _Tower | None = None

            # Building-targeters ignore troops; other troops lock onto a valid enemy unit and
            # keep it until it dies, leaves sight range, or stops being a valid target.
            if not spec.targets_buildings_only:
                sight = max(spec.sight_range, spec.attack_range)
                sight_sq = sight * sight
                uy = u.y
                ux = u.x
                u_on_ally_half = uy >= RIVER_Y
                hits_air = spec.hits_air
                is_melee = spec.attack_range <= 1.25
                ground_melee = is_melee and not spec.flying

                if u.target_uid:
                    cand = by_uid.get(u.target_uid)
                    if (
                        cand is not None
                        and cand.side == enemy_side
                        and cand.hp > 0.0
                        and cand.deploy_ticks <= 0
                        and (hits_air or not cand.spec.flying)
                    ):
                        dy = cand.y - uy
                        dx = cand.x - ux
                        if dy * dy + dx * dx <= sight_sq and not (
                            ground_melee
                            and (cand.y >= RIVER_Y) != u_on_ally_half
                            and abs(ux - BRIDGE_XS[0]) > 1.5
                            and abs(ux - BRIDGE_XS[1]) > 1.5
                        ):
                            target_u = cand

                if target_u is None:
                    best_d2 = sight_sq
                    for cand in units:
                        if cand.side != enemy_side or cand.hp <= 0.0 or cand.deploy_ticks > 0:
                            continue
                        if cand.spec.flying and not hits_air:
                            continue
                        # Ground melee units do not aggro across the river unless near a bridge.
                        if ground_melee and (cand.y >= RIVER_Y) != u_on_ally_half:
                            if abs(ux - BRIDGE_XS[0]) > 1.5 and abs(ux - BRIDGE_XS[1]) > 1.5:
                                continue
                        dy = cand.y - uy
                        dx = cand.x - ux
                        d2 = dy * dy + dx * dx
                        if d2 <= best_d2:
                            best_d2 = d2
                            target_u = cand
                    u.target_uid = target_u.uid if target_u is not None else 0

            if target_u is not None:
                dy = target_u.y - u.y
                dx = target_u.x - u.x
                dist = math.hypot(dy, dx)
                if dist <= spec.attack_range:
                    if u.attack_cd <= 0.0:
                        self._unit_attack_point(u, target_u.y, target_u.x, target_u, None)
                        u.attack_cd += spec.hit_speed
                else:
                    self._move_unit_toward(u, target_u.y, target_u.x)
            else:
                # Target nearest alive enemy tower.
                best_t_d2 = 1e9
                uy = u.y
                ux = u.x
                for t in enemy_towers:
                    if not t.alive:
                        continue
                    dy = t.y - uy
                    dx = t.x - ux
                    d2 = dy * dy + dx * dx
                    if d2 < best_t_d2:
                        best_t_d2 = d2
                        target_t = t
                if target_t is not None:
                    dist = math.sqrt(best_t_d2)
                    if dist <= spec.attack_range + target_t.radius:
                        if u.attack_cd <= 0.0:
                            self._unit_attack_point(u, target_t.y, target_t.x, None, target_t)
                            u.attack_cd += spec.hit_speed
                    else:
                        self._move_unit_toward(u, target_t.y, target_t.x)

    @staticmethod
    def _knockback_unit(u: _Unit, cy: float, cx: float, dist: float) -> None:
        """Push a surviving light/medium troop `dist` tiles away from (cy, cx). Giants are immune."""
        spec = u.spec
        if spec.targets_buildings_only or spec.name == "giant" or u.max_hp >= KNOCKBACK_HP_LIMIT:
            return
        dy = u.y - cy
        dx = u.x - cx
        d = math.hypot(dy, dx)
        if d < 1e-6:
            # Dead-centre hit: shove toward the unit's own back line.
            dy, dx, d = (1.0, 0.0, 1.0) if u.side == 0 else (-1.0, 0.0, 1.0)
        ny = u.y + dy / d * dist
        nx = u.x + dx / d * dist
        if not spec.flying and (ny >= RIVER_Y) != (u.y >= RIVER_Y):
            ny = RIVER_Y + (0.1 if u.y >= RIVER_Y else -0.1)
        u.y = min(15.8, max(0.2, ny))
        u.x = min(11.8, max(0.2, nx))

    def _unit_attack_point(
        self,
        attacker: _Unit,
        impact_y: float,
        impact_x: float,
        target_u: _Unit | None,
        target_t: _Tower | None,
    ) -> None:
        spec = attacker.spec
        dmg = spec.damage
        if spec.splash_radius > 0.0:
            # Valkyrie spins 360 degrees around herself; ranged splash would center on impact.
            cy = attacker.y if spec.attack_range <= 1.25 else impact_y
            cx = attacker.x if spec.attack_range <= 1.25 else impact_x
            r_sq = spec.splash_radius * spec.splash_radius
            enemy_side = 1 - attacker.side
            hits_air = spec.hits_air
            for u in self._units:
                if u.side == enemy_side and u.hp > 0.0 and u.deploy_ticks <= 0:
                    if u.spec.flying and not hits_air:
                        continue
                    dy = u.y - cy
                    dx = u.x - cx
                    if dy * dy + dx * dx <= r_sq:
                        u.hp -= dmg
            for t in self._players[enemy_side].towers:
                if t.alive:
                    eff_r = spec.splash_radius + t.radius
                    dy = t.y - cy
                    dx = t.x - cx
                    if dy * dy + dx * dx <= eff_r * eff_r:
                        self._damage_tower(t, dmg)
        else:
            if target_u is not None:
                target_u.hp -= dmg
            elif target_t is not None:
                self._damage_tower(target_t, dmg)

    def _damage_tower(self, tower: _Tower, damage: float) -> None:
        if not tower.alive:
            return
        tower.hp = max(0.0, tower.hp - damage)
        king = self._players[tower.side].towers[2]
        if tower.role == "king":
            king.active = True
        elif not tower.alive:
            # Princess Tower destruction activates the friendly King Tower.
            king.active = True

    def _move_unit_toward(self, u: _Unit, goal_y: float, goal_x: float) -> None:
        step_dist = u.spec.speed * SUB_DT
        wy = goal_y
        wx = goal_x

        # Ground units must cross the river via the left (col 2) or right (col 9) bridge.
        if not u.spec.flying:
            u_below = u.y >= RIVER_Y
            g_below = goal_y >= RIVER_Y
            if u_below != g_below:
                # Choose lane bridge (left bridge x=2.5 for left half, right bridge x=9.5 for right half).
                bx = BRIDGE_XS[0] if u.x < 6.0 else BRIDGE_XS[1]
                if abs(u.x - bx) > BRIDGE_HALF_WIDTH:
                    # Approach the bridge entrance on the current side of the river.
                    wy = RIVER_Y + (0.25 if u_below else -0.25)
                    wx = bx
                else:
                    # Aligned with bridge: cross straight through the bridge center.
                    wy = goal_y
                    wx = bx

        dy = wy - u.y
        dx = wx - u.x
        dist = math.hypot(dy, dx)
        if dist <= 1e-6:
            return
        if dist <= step_dist:
            new_y = wy
            new_x = wx
        else:
            scale = step_dist / dist
            new_y = u.y + dy * scale
            new_x = u.x + dx * scale

        # Prevent ground units from stepping across non-bridge river bank.
        if not u.spec.flying:
            crossing = (u.y >= RIVER_Y) != (new_y >= RIVER_Y)
            if crossing:
                on_left = abs(new_x - BRIDGE_XS[0]) <= BRIDGE_HALF_WIDTH + 0.15
                on_right = abs(new_x - BRIDGE_XS[1]) <= BRIDGE_HALF_WIDTH + 0.15
                if not (on_left or on_right):
                    new_y = RIVER_Y + (0.05 if u.y >= RIVER_Y else -0.05)

        u.y = min(15.8, max(0.2, new_y))
        u.x = min(11.8, max(0.2, new_x))

    def _crowns_for(self, side: int) -> int:
        enemy_towers = self._players[1 - side].towers
        if not enemy_towers[2].alive:
            return 3
        crowns = 0
        if not enemy_towers[0].alive:
            crowns += 1
        if not enemy_towers[1].alive:
            crowns += 1
        return crowns

    def _is_tactical_tile_legal(self, side: int, tr: int, tc: int) -> bool:
        """Fast check whether tactical tile (tr, tc) in `side`'s perspective is legal for troops."""
        if tr >= 4:
            # Own half: check alive tower footprints.
            if tr == 6 and (tc in (1, 2) or tc in (9, 10)):
                # Left or right own princess tower in local view.
                own = self._players[side]
                if side == 0:
                    t = own.towers[0] if tc <= 2 else own.towers[1]
                else:
                    # 180-deg rotation: local left (cols 1..2) is world right (towers[1]).
                    t = own.towers[1] if tc <= 2 else own.towers[0]
                return not t.alive
            if tr == 7 and tc in (5, 6):
                return not self._players[side].towers[2].alive
            return True

        # Enemy half pocket rows (tr in {2, 3} -> spatial rows 4..7).
        if tr in (2, 3):
            opp = self._players[1 - side]
            if side == 0:
                left_dead = not opp.towers[0].alive
                right_dead = not opp.towers[1].alive
            else:
                left_dead = not opp.towers[1].alive
                right_dead = not opp.towers[0].alive
            if tc < 6:
                return left_dead
            return right_dead

        return False

    def _fill_placement_mask(self, side: int, mask_2d: np.ndarray) -> None:
        """Populate spatial_grid[13] (16x12) with exact binary 0.0 / 1.0 troop legality."""
        mask_2d.fill(0.0)
        # Own half: spatial rows 8..15.
        mask_2d[8:16, :] = 1.0

        own = self._players[side]
        opp = self._players[1 - side]

        if side == 0:
            opp_left_dead = not opp.towers[0].alive
            opp_right_dead = not opp.towers[1].alive
            own_left_alive = own.towers[0].alive
            own_right_alive = own.towers[1].alive
        else:
            # 180-degree rotated view for enemy player.
            opp_left_dead = not opp.towers[1].alive
            opp_right_dead = not opp.towers[0].alive
            own_left_alive = own.towers[1].alive
            own_right_alive = own.towers[0].alive

        # Enemy pocket unlocked when corresponding enemy Princess Tower is destroyed.
        if opp_left_dead:
            mask_2d[4:8, 0:6] = 1.0
        if opp_right_dead:
            mask_2d[4:8, 6:12] = 1.0

        # Block placement on top of alive own towers.
        if own_left_alive:
            mask_2d[12:14, 1:3] = 0.0
        if own_right_alive:
            mask_2d[12:14, 9:11] = 0.0
        if own.towers[2].alive:
            mask_2d[14:16, 5:7] = 0.0

    def _build_obs(self, side: int, copy: bool = True) -> dict[str, np.ndarray]:
        spatial = self._spatial_buf if side == 0 else self._enemy_spatial_buf
        gvec = self._global_buf if side == 0 else self._enemy_global_buf
        spatial.fill(0.0)
        gvec.fill(0.0)

        own = self._players[side]
        opp = self._players[1 - side]

        # 1. Project active units into channels 0..5 (own) and 6..11 (opponent).
        for u in self._units:
            if u.hp <= 0.0:
                continue
            ch = u.spec.channel if u.side == side else u.spec.channel + 6
            if side == 0:
                r = int(u.y)
                c = int(u.x)
            else:
                r = 15 - int(u.y)
                c = 11 - int(u.x)
            if r < 0:
                r = 0
            elif r >= ARENA_ROWS:
                r = ARENA_ROWS - 1
            if c < 0:
                c = 0
            elif c >= ARENA_COLS:
                c = ARENA_COLS - 1
            val = spatial[ch, r, c] + (u.hp / u.max_hp)
            spatial[ch, r, c] = 1.0 if val > 1.0 else val

        # 2. Project towers into channel 12 (tower_hp_map_norm).
        if side == 0:
            own_left, own_right, own_king = own.towers[0], own.towers[1], own.towers[2]
            opp_left, opp_right, opp_king = opp.towers[0], opp.towers[1], opp.towers[2]
        else:
            own_left, own_right, own_king = own.towers[1], own.towers[0], own.towers[2]
            opp_left, opp_right, opp_king = opp.towers[1], opp.towers[0], opp.towers[2]

        tmap = spatial[12]
        if own_left.alive:
            tmap[12:14, 1:3] = own_left.hp_norm
        if own_right.alive:
            tmap[12:14, 9:11] = own_right.hp_norm
        if own_king.alive:
            tmap[14:16, 5:7] = own_king.hp_norm
        if opp_left.alive:
            tmap[2:4, 1:3] = opp_left.hp_norm
        if opp_right.alive:
            tmap[2:4, 9:11] = opp_right.hp_norm
        if opp_king.alive:
            tmap[0:2, 5:7] = opp_king.hp_norm

        # 3. Valid troop placement mask (channel 13) and tactical legal_tile_mask (8x12 uint8).
        self._fill_placement_mask(side, spatial[13])
        legal_tile_mask = spatial[13].reshape(TACTICAL_ROWS, 2, TACTICAL_COLS).min(axis=1).astype(np.uint8)

        # 4. Populate global_vector [20].
        gvec[0] = np.float32(min(1.0, max(0.0, own.elixir / ELIXIR_MAX)))
        gvec[1] = np.float32(min(1.0, self.tick / float(REGULATION_TICKS)))
        gvec[2] = np.float32(1.0 if self.tick >= DOUBLE_ELIXIR_TICK else 0.0)
        gvec[3] = np.float32(1.0 if self.tick >= REGULATION_TICKS else 0.0)

        for i in range(4):
            cid = own.hand[i]
            gvec[4 + i] = np.float32(cid)
            gvec[8 + i] = np.float32(CARD_SPECS[cid].cost / ELIXIR_MAX)

        gvec[12] = np.float32(own.queue[0])
        gvec[13] = np.float32(own_left.hp_norm)
        gvec[14] = np.float32(own_right.hp_norm)
        gvec[15] = np.float32(own_king.hp_norm)
        gvec[16] = np.float32(opp_left.hp_norm)
        gvec[17] = np.float32(opp_right.hp_norm)
        gvec[18] = np.float32(opp_king.hp_norm)
        gvec[19] = np.float32(min(1.0, own.ticks_since_play / PLAY_NORM_TICKS))

        # Compute legal_card_mask from gvec so it is 100% consistent with Validators.
        elixir_f = float(gvec[0])
        legal_card_mask = np.empty(5, dtype=np.uint8)
        legal_card_mask[0] = 1
        for i in range(4):
            legal_card_mask[1 + i] = 1 if (gvec[4 + i] >= 0.0 and float(gvec[8 + i]) <= elixir_f + Validators._ATOL) else 0

        if copy:
            return {
                "spatial_grid": spatial.copy(),
                "global_vector": gvec.copy(),
                "legal_card_mask": legal_card_mask,
                "legal_tile_mask": legal_tile_mask,
            }
        return {
            "spatial_grid": spatial,
            "global_vector": gvec,
            "legal_card_mask": legal_card_mask,
            "legal_tile_mask": legal_tile_mask,
        }

    def _opp_hand_multihot(self) -> list[float]:
        """Ataraxos belief ground truth: 1.0 for each card id in the opponent's current 4-card hand."""
        out = [0.0] * NUM_CARDS
        if self._players is not None:
            for cid in self._players[1].hand:
                if 0 <= int(cid) < NUM_CARDS:
                    out[int(cid)] = 1.0
        return out

    def _build_info(self, *, illegal_action: bool) -> dict[str, Any]:
        ally, enemy = self._players
        ally_crowns = self._crowns_for(0)
        enemy_crowns = self._crowns_for(1)
        if ally_crowns > enemy_crowns:
            win = 1.0
        elif ally_crowns < enemy_crowns:
            win = 0.0
        else:
            win = 0.5
        return {
            "win": win,
            "ally_crowns": ally_crowns,
            "enemy_crowns": enemy_crowns,
            "enemy_elixir": float(enemy.elixir),
            "ally_elixir": float(ally.elixir),
            "tick": self.tick,
            "timestamp_ms": self.tick * 500,
            "double_elixir": self.tick >= DOUBLE_ELIXIR_TICK,
            "overtime": self.tick >= REGULATION_TICKS,
            "ally_tower_hp": [t.hp for t in ally.towers],
            "enemy_tower_hp": [t.hp for t in enemy.towers],
            "ally_king_active": ally.towers[2].active,
            "enemy_king_active": enemy.towers[2].active,
            "num_units": len(self._units),
            "illegal_action": illegal_action,
            "opp_hand_multihot": self._opp_hand_multihot(),
        }

    @staticmethod
    def to_state_message(
        obs: dict[str, np.ndarray],
        timestamp_ms: int = 0,
        source: str = "local_sim",
    ) -> dict[str, Any]:
        """Encode an env observation into a schema-validated vision_to_policy message."""
        frame = StateFrame(
            timestamp_ms=int(timestamp_ms),
            source=source,
            spatial_grid=obs["spatial_grid"],
            global_vector=obs["global_vector"],
            legal_card_mask=obs["legal_card_mask"],
            legal_tile_mask=obs["legal_tile_mask"],
        )
        return Validators.encode_state_message(frame)


class VectorizedClashEnv:
    """Synchronous multi-env rollout runner over ClashRoyaleEnv instances."""

    def __init__(
        self,
        num_envs: int,
        opponent: Any = None,
        opponents: list[Any] | None = None,
        opponent_factory: Callable[[int], Any] | None = None,
        reward_config: dict[str, float] | None = None,
        domain_rand: bool = False,
        seed: int | None = None,
        auto_reset: bool = True,
        use_pbrs: bool = True,
        pbrs_gamma: float = 0.995,
        num_workers: int = 1,
    ) -> None:
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        self.num_envs = int(num_envs)
        self.auto_reset = bool(auto_reset)
        self._domain_rand = bool(domain_rand)
        self._num_workers = max(1, min(int(num_workers), self.num_envs))
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=self._num_workers) if self._num_workers > 1 else None
        )

        self._base_envs: list[ClashRoyaleEnv] = []
        self.envs: list[gym.Env] = []
        for idx in range(self.num_envs):
            env_seed = None if seed is None else int(seed) + idx
            if opponents is not None:
                opp = opponents[idx]
            elif opponent_factory is not None:
                opp = opponent_factory(idx)
            else:
                opp = opponent
            base = ClashRoyaleEnv(
                opponent=opp,
                reward_config=reward_config,
                seed=env_seed,
                use_pbrs=use_pbrs,
                pbrs_gamma=pbrs_gamma,
            )
            self._base_envs.append(base)
            wrapped: gym.Env = DomainRandomizationWrapper(base, seed=env_seed) if domain_rand else base
            self.envs.append(wrapped)

        self.single_observation_space = self._base_envs[0].observation_space
        self.single_action_space = self._base_envs[0].action_space

        # Preallocated batch buffers.
        self._spatial_batch = np.zeros((self.num_envs, 14, ARENA_ROWS, ARENA_COLS), dtype=np.float32)
        self._global_batch = np.zeros((self.num_envs, 20), dtype=np.float32)
        self._card_mask_batch = np.zeros((self.num_envs, 5), dtype=np.uint8)
        self._tile_mask_batch = np.zeros((self.num_envs, TACTICAL_ROWS, TACTICAL_COLS), dtype=np.uint8)
        self._rewards_batch = np.zeros(self.num_envs, dtype=np.float32)
        self._terminateds_batch = np.zeros(self.num_envs, dtype=bool)
        self._truncateds_batch = np.zeros(self.num_envs, dtype=bool)

    def set_progress(self, progress: float) -> None:
        """Forward curriculum progress in [0, 1] to every wrapped env that supports it (domain rand)."""
        for env in self.envs:
            setter = getattr(env, "set_progress", None)
            if callable(setter):
                setter(progress)

    def set_opponent(self, opponent: Any, env_idx: int | None = None) -> None:
        """Update opponent on one environment or all environments."""
        if env_idx is not None:
            self._base_envs[env_idx].set_opponent(opponent)
        else:
            for base in self._base_envs:
                base.set_opponent(opponent)

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        infos: list[dict[str, Any]] = []
        for i, env in enumerate(self.envs):
            env_seed = None if seed is None else int(seed) + i
            obs, info = env.reset(seed=env_seed, options=options)
            self._write_obs(i, obs)
            infos.append(info)
        return self._pack_obs(), infos

    def _step_one(self, idx: int, act: dict[str, Any]) -> dict[str, Any]:
        env = self.envs[idx]
        obs, reward, terminated, truncated, info = env.step(act)
        self._rewards_batch[idx] = reward
        self._terminateds_batch[idx] = terminated
        self._truncateds_batch[idx] = truncated
        if (terminated or truncated) and self.auto_reset:
            info["final_observation"] = obs
            info["final_info"] = dict(info)
            obs, reset_info = env.reset()
            # Top-level label refers to the (post-reset) observation returned for this slot.
            info["opp_hand_multihot"] = reset_info["opp_hand_multihot"]
        self._write_obs(idx, obs)
        return info

    def step(
        self, actions: list[dict[str, Any]] | dict[str, Any]
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        action_list = self._normalize_actions(actions)
        if self._pool is not None:
            infos = list(self._pool.map(self._step_one, range(self.num_envs), action_list))
        else:
            infos = [self._step_one(i, act) for i, act in enumerate(action_list)]

        return (
            self._pack_obs(),
            self._rewards_batch.copy(),
            self._terminateds_batch.copy(),
            self._truncateds_batch.copy(),
            infos,
        )

    def current_opp_hand_multihot(self) -> np.ndarray:
        """``[num_envs, 8]`` float32 opponent-hand multi-hot for each env's current observation."""
        return np.asarray([b._opp_hand_multihot() for b in self._base_envs], dtype=np.float32)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for env in self.envs:
            env.close()

    def _normalize_actions(self, actions: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
        if isinstance(actions, dict):
            slots = actions["action_card_slot"]
            zones = actions["action_zone_xy"]
            if len(slots) != self.num_envs or len(zones) != self.num_envs:
                raise ValueError(f"Expected {self.num_envs} batched actions, got {len(slots)}")
            return [
                {"action_card_slot": int(slots[i]), "action_zone_xy": [int(zones[i][0]), int(zones[i][1])]}
                for i in range(self.num_envs)
            ]
        if len(actions) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {len(actions)}")
        return list(actions)

    def _write_obs(self, idx: int, obs: dict[str, np.ndarray]) -> None:
        self._spatial_batch[idx] = obs["spatial_grid"]
        self._global_batch[idx] = obs["global_vector"]
        self._card_mask_batch[idx] = obs["legal_card_mask"]
        self._tile_mask_batch[idx] = obs["legal_tile_mask"]

    def _pack_obs(self) -> dict[str, np.ndarray]:
        return {
            "spatial_grid": self._spatial_batch.copy(),
            "global_vector": self._global_batch.copy(),
            "legal_card_mask": self._card_mask_batch.copy(),
            "legal_tile_mask": self._tile_mask_batch.copy(),
        }
