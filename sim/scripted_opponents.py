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
    row is 0..7, with row 0 at the enemy end. col is 0..11.
    """

    @staticmethod
    def wait() -> dict:
        return {"action_card_slot": 0, "action_zone_xy": [0, 0]}

    @staticmethod
    def play(slot: int, zone: tuple[int, int]) -> dict:
        return {
            "action_card_slot": int(slot),
            "action_zone_xy": [int(zone[0]), int(zone[1])],
        }


class Deck:
    _cards = None

    @staticmethod
    def cards() -> dict:
        if Deck._cards is None:
            path = Path(__file__).resolve().parents[1] / "contracts" / "state_schema.json"
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            Deck._cards = {card["id"]: card for card in payload["deck_config"]["cards"]}
        return Deck._cards

    @staticmethod
    def is_spell(card_id: int) -> bool:
        card = Deck.cards().get(card_id)
        if card is None:
            return False
        return bool(card["is_spell"])

    @staticmethod
    def is_building_targeter(card_id: int) -> bool:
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
        raise NotImplementedError

    @staticmethod
    def decode(observation: dict) -> tuple[np.ndarray, np.ndarray]:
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
        return float(global_vector[0]) * ScriptedOpponent.ELIXIR_MAX

    @staticmethod
    def troop_zones(spatial: np.ndarray) -> tuple:
        # A tactical tile covers two spatial rows. Both must be open for a troop.
        mask = spatial[ScriptedOpponent.MASK_CHANNEL]
        zones = []
        for y in range(ScriptedOpponent.TACTICAL_ROWS):
            row0 = y * 2
            row1 = row0 + 1
            for x in range(ScriptedOpponent.TACTICAL_COLS):
                if mask[row0, x] > 0.0 and mask[row1, x] > 0.0:
                    zones.append((y, x))
        return tuple(zones)

    @staticmethod
    def legal_plays(spatial: np.ndarray, global_vector: np.ndarray) -> list[Play]:
        elixir = ScriptedOpponent.elixir(global_vector)
        troops = ScriptedOpponent.troop_zones(spatial)
        spells = tuple(
            (y, x)
            for y in range(ScriptedOpponent.TACTICAL_ROWS)
            for x in range(ScriptedOpponent.TACTICAL_COLS)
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
        ty, tx = target
        return min(
            zones,
            key=lambda zone: ((zone[0] - ty) ** 2 + (zone[1] - tx) ** 2, zone[0], zone[1]),
        )

    @staticmethod
    def ally_threat(spatial: np.ndarray) -> tuple[int, int] | None:
        # Enemy unit mass on our half (spatial rows 8..15). Row 0 is the enemy end.
        window = spatial[
            ScriptedOpponent.ENEMY_UNIT_CHANNELS,
            ScriptedOpponent.ALLY_ROW0 :,
            :,
        ]
        heat = window.sum(axis=0)
        if float(heat.max()) <= 0.0:
            return None
        local_y, local_x = np.unravel_index(int(np.argmax(heat)), heat.shape)
        spatial_y = int(local_y) + ScriptedOpponent.ALLY_ROW0
        return spatial_y // 2, int(local_x)


class RandomBot(ScriptedOpponent):
    """Uniform over wait and each legal card, then a uniform legal zone."""

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(seed)

    def act(self, observation: dict) -> dict:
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

    # Left bridge, first row of our half on the 12-wide tactical grid.
    TARGET = (4, 2)

    def act(self, observation: dict) -> dict:
        spatial, global_vector = self.decode(observation)
        plays = self.legal_plays(spatial, global_vector)
        if not plays:
            return Action.wait()
        chosen = min(plays, key=lambda play: (play.cost, play.is_spell, play.slot))
        return Action.play(chosen.slot, self.closest(chosen.zones, self.TARGET))


class HeavyBeatdownBot(ScriptedOpponent):
    """Banks elixir, then plays a building-targeter at the back."""

    BANK_ELIXIR = 9.0
    # Center of the back rank, our king side.
    TARGET = (7, 5)

    def act(self, observation: dict) -> dict:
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
