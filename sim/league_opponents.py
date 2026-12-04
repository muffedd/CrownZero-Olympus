"""Benchmark opponents. Not the learned policy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = [
    "BridgeSpamBot",
    "HeavyBeatdownBot",
    "PassiveBot",
    "RandomBot",
]


class Action:
    """Schema action: card slot 0..4 and tactical zone [row, col].

    Slot 0 is wait. Slots 1..4 are hand slots 0..3.
    row is 0..7 (row 0 at enemy end, row 7 at ally king). col is 0..11.
    Matches contracts/validators.py, heatmap_8x12[row][col], and vision/adb_executor.py.
    """

    @staticmethod
    def wait() -> dict:
        """Return the no-op action (slot 0)."""
        return {"action_card_slot": 0, "action_zone_xy": [0, 0]}

    @staticmethod
    def play(slot: int, zone: tuple[int, int]) -> dict:
        """Return an action that plays hand slot ``slot`` (1..4) on tactical zone ``(row, col)``."""
        return {
            "action_card_slot": int(slot),
            "action_zone_xy": [int(zone[0]), int(zone[1])],
        }


class Deck:
    _cards = None

    @staticmethod
    def cards() -> dict:
        """Return the deck from contracts/state_schema.json as ``{card_id: card}``, read once."""
        if Deck._cards is None:
            path = Path(__file__).resolve().parents[1] / "contracts" / "state_schema.json"
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            Deck._cards = {card["id"]: card for card in payload["deck_config"]["cards"]}
        return Deck._cards

    @staticmethod
    def is_spell(card_id: int) -> bool:
        """True if the card is a spell, which may be placed anywhere. Unknown ids are not spells."""
        card = Deck.cards().get(card_id)
        if card is None:
            return False
        return bool(card["is_spell"])

    @staticmethod
    def is_building_targeter(card_id: int) -> bool:
        """True if the card targets buildings first (the heavy-beatdown archetype)."""
        card = Deck.cards().get(card_id)
        return card is not None and card["archetype"] == "building_targeter"


class Play:
    __slots__ = ("slot", "card_id", "cost", "is_spell", "zones")

    def __init__(self, slot: int, card_id: int, cost: int, is_spell: bool, zones: tuple):
        self.slot = slot
        self.card_id = card_id
        self.cost = cost
        self.is_spell = is_spell
        self.zones = zones


class ScriptedOpponent:
    """Shared read of the canonical observation and the legality rules."""

    SPATIAL_SHAPE = (14, 16, 12)
    GLOBAL_LEN = 20
    TACTICAL_ROWS = 8
    TACTICAL_COLS = 12
    MASK_CHANNEL = 13
    ENEMY_UNIT_CHANNELS = slice(6, 12)
    ALLY_ROW0 = 8
    ELIXIR_MAX = 10.0
    # Float32 elixir (cost / 10) is not exact. This slack only covers that error.
    ELIXIR_EPS = 1e-4

    def act(self, observation: dict) -> dict:
        """Return the next action for this observation."""
        raise NotImplementedError

    @staticmethod
    def decode(observation: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return validated ``(spatial_grid, global_vector)`` as float32 arrays, or raise ValueError on a wrong shape."""
        spatial = np.asarray(observation["spatial_grid"], dtype=np.float32)
        global_vector = np.asarray(observation["global_vector"], dtype=np.float32)
        if spatial.shape != ScriptedOpponent.SPATIAL_SHAPE:
            raise ValueError(
                f"spatial_grid shape must be {ScriptedOpponent.SPATIAL_SHAPE}, got {spatial.shape}"
            )
        if global_vector.shape != (ScriptedOpponent.GLOBAL_LEN,):
            raise ValueError(
                f"global_vector length must be {ScriptedOpponent.GLOBAL_LEN}, got {global_vector.shape}"
            )
        return spatial, global_vector

    @staticmethod
    def elixir(global_vector: np.ndarray) -> float:
        """Current elixir in elixir units (0 to 10)."""
        return float(global_vector[0]) * ScriptedOpponent.ELIXIR_MAX

    @staticmethod
    def troop_zones(spatial: np.ndarray) -> tuple:
        """All ``(row, col)`` tactical zones where a troop may be placed."""
        # A tactical tile covers two spatial rows. Both must be open for a troop.
        # Canonical order: (row, col) with row in 0..7, col in 0..11.
        mask = spatial[ScriptedOpponent.MASK_CHANNEL]
        zones = []
        for r in range(ScriptedOpponent.TACTICAL_ROWS):
            row0 = r * 2
            row1 = row0 + 1
            for c in range(ScriptedOpponent.TACTICAL_COLS):
                if mask[row0, c] > 0.0 and mask[row1, c] > 0.0:
                    zones.append((r, c))
        return tuple(zones)

    @staticmethod
    def legal_plays(spatial: np.ndarray, global_vector: np.ndarray) -> list[Play]:
        """Every affordable hand card with the zones it may be played on."""
        elixir = ScriptedOpponent.elixir(global_vector)
        troops = ScriptedOpponent.troop_zones(spatial)
        spells = tuple(
            (r, c)
            for r in range(ScriptedOpponent.TACTICAL_ROWS)
            for c in range(ScriptedOpponent.TACTICAL_COLS)
        )
        plays = []
        for index in range(4):
            card_id = int(np.rint(float(global_vector[4 + index])))
            if card_id < 0:
                continue
            cost = int(np.rint(float(global_vector[8 + index]) * ScriptedOpponent.ELIXIR_MAX))
            if cost > elixir + ScriptedOpponent.ELIXIR_EPS:
                continue
            is_spell = Deck.is_spell(card_id)
            zones = spells if is_spell else troops
            if not zones:
                continue
            plays.append(Play(index + 1, card_id, cost, is_spell, zones))
        return plays

    @staticmethod
    def closest(zones: tuple, target: tuple[int, int]) -> tuple[int, int]:
        """The zone nearest to ``target``; ties go to the lower row, then column."""
        tr, tc = target
        return min(
            zones,
            key=lambda zone: ((zone[0] - tr) ** 2 + (zone[1] - tc) ** 2, zone[0], zone[1]),
        )

    @staticmethod
    def ally_threat(spatial: np.ndarray) -> tuple[int, int] | None:
        """Tactical zone holding the most enemy units on our half, or None if there are none."""
        # Enemy unit mass on our half (spatial rows 8..15). Row 0 is the enemy end.
        window = spatial[
            ScriptedOpponent.ENEMY_UNIT_CHANNELS,
            ScriptedOpponent.ALLY_ROW0 :,
            :,
        ]
        heat = window.sum(axis=0)
        if float(heat.max()) <= 0.0:
            return None
        local_r, local_c = np.unravel_index(int(np.argmax(heat)), heat.shape)
        spatial_r = int(local_r) + ScriptedOpponent.ALLY_ROW0
        return spatial_r // 2, int(local_c)


class RandomBot(ScriptedOpponent):
    """Uniform over wait and each legal card, then a uniform legal zone."""

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(seed)

    def act(self, observation: dict) -> dict:
        """Return the next action for this observation."""
        spatial, global_vector = self.decode(observation)
        plays = self.legal_plays(spatial, global_vector)
        slots = np.asarray([0] + [play.slot for play in plays], dtype=np.int64)
        slot = int(self._rng.choice(slots))
        if slot == 0:
            return Action.wait()
        chosen = next(play for play in plays if play.slot == slot)
        zone = chosen.zones[int(self._rng.integers(0, len(chosen.zones)))]
        return Action.play(chosen.slot, zone)


class PassiveBot(ScriptedOpponent):
    """Waits unless a unit is on our half, or elixir is at 9 or more."""

    BANK_ELIXIR = 9.0
    BACK = (7, 5)

    def act(self, observation: dict) -> dict:
        """Return the next action for this observation."""
        spatial, global_vector = self.decode(observation)
        threat = self.ally_threat(spatial)
        if threat is None and self.elixir(global_vector) + self.ELIXIR_EPS < self.BANK_ELIXIR:
            return Action.wait()
        plays = self.legal_plays(spatial, global_vector)
        if not plays:
            return Action.wait()
        # Same cost: a troop before a spell, then the lower hand slot.
        chosen = min(plays, key=lambda play: (play.cost, play.is_spell, play.slot))
        target = self.BACK if threat is None else threat
        return Action.play(chosen.slot, self.closest(chosen.zones, target))


class BridgeSpamBot(ScriptedOpponent):
    """Plays the cheapest legal card on the left bridge."""

    # Left bridge, first row of our half on the 8x12 tactical grid: (row=4, col=2).
    TARGET = (4, 2)

    def act(self, observation: dict) -> dict:
        """Return the next action for this observation."""
        spatial, global_vector = self.decode(observation)
        plays = self.legal_plays(spatial, global_vector)
        if not plays:
            return Action.wait()
        chosen = min(plays, key=lambda play: (play.cost, play.is_spell, play.slot))
        return Action.play(chosen.slot, self.closest(chosen.zones, self.TARGET))


class HeavyBeatdownBot(ScriptedOpponent):
    """Banks elixir, then plays a building-targeter at the back."""

    BANK_ELIXIR = 9.0
    # Center of the back rank, our king side: (row=7, col=5).
    TARGET = (7, 5)

    def act(self, observation: dict) -> dict:
        """Return the next action for this observation."""
        spatial, global_vector = self.decode(observation)
        plays = self.legal_plays(spatial, global_vector)
        troops = [play for play in plays if not play.is_spell]
        targeters = [play for play in troops if Deck.is_building_targeter(play.card_id)]
        if targeters:
            chosen = min(targeters, key=lambda play: (play.cost, play.slot))
        elif self.elixir(global_vector) + self.ELIXIR_EPS >= self.BANK_ELIXIR and troops:
            chosen = min(troops, key=lambda play: (-play.cost, play.slot))
        else:
            return Action.wait()
        return Action.play(chosen.slot, self.closest(chosen.zones, self.TARGET))
