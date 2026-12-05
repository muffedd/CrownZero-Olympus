"""Observation noise and action lag for simulator training."""

from __future__ import annotations

import math
from collections import deque

import gymnasium as gym
import numpy as np

from contracts.validators import expected_card_mask
from sim.scripted_opponents import Action


class DomainRandomizationWrapper(gym.Wrapper):
    """Drops unit cells, jitters tiles, perturbs elixir, and delays actions.

    The target is 300-600 ms of USB ADB lag. At 2 Hz one env step is 500 ms, so
    one step is the only whole-step delay in that range.
    """

    UNIT_CHANNELS = 12
    ELIXIR_INDEX = 0
    ELIXIR_MAX = 10.0
    DROP_LOW = 0.10
    DROP_HIGH = 0.15
    # Most draws land inside the clip (two std is 1.5 tiles).
    JITTER_STD = 0.75
    JITTER_LIMIT = 1.5
    ELIXIR_NOISE = 0.5

    def __init__(self, env, seed: int | None = None):
        super().__init__(env)
        self._rng = np.random.default_rng(seed)
        self._dropout_left = 0
        self._dropout_mask = None
        self._delay = None
        self._pending = None

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        self._dropout_left = 0
        self._dropout_mask = None
        self._delay = 1
        self._pending = deque(Action.wait() for _ in range(self._delay))
        return self._randomize(obs), info

    def step(self, action):
        if self._pending is None:
            raise RuntimeError("reset the environment before stepping")
        self._pending.append(self._copy_action(action))
        delayed = self._pending.popleft()
        obs, reward, terminated, truncated, info = self.env.step(delayed)
        return self._randomize(obs), reward, terminated, truncated, info

    def _randomize(self, obs: dict) -> dict:
        spatial = np.array(obs["spatial_grid"], dtype=np.float32, copy=True)
        global_vector = np.array(obs["global_vector"], dtype=np.float32, copy=True)
        if spatial.ndim != 3 or spatial.shape[0] < self.UNIT_CHANNELS:
            raise ValueError(
                f"spatial_grid must be (channels, rows, cols) with >= {self.UNIT_CHANNELS} channels"
            )
        occupied = np.any(spatial[: self.UNIT_CHANNELS] > 1e-6, axis=0)
        if self._dropout_left <= 0:
            self._dropout_mask, duration = self.plan_dropout(self._rng, occupied)
            self._dropout_left = duration
        self._dropout_left -= 1
        spatial = self.apply_dropout(spatial, self._dropout_mask)
        dy, dx = self.sample_shift(self._rng)
        for channel in range(self.UNIT_CHANNELS):
            spatial[channel] = self.shift_grid(spatial[channel], dy, dx)
        noise = float(self._rng.uniform(-self.ELIXIR_NOISE, self.ELIXIR_NOISE))
        global_vector = self.apply_elixir_noise(global_vector, noise)
        out = dict(obs)
        out["spatial_grid"] = spatial
        out["global_vector"] = global_vector
        if "legal_card_mask" in out:  # must agree with the elixir the agent sees
            out["legal_card_mask"] = expected_card_mask(global_vector)
        return out

    @staticmethod
    def dropout_count(n_cells: int, rate: float) -> int:
        """How many occupied cells to drop. Stays inside 10-15% when that is possible."""
        if n_cells <= 0:
            return 0
        low = math.ceil(DomainRandomizationWrapper.DROP_LOW * n_cells - 1e-9)
        high = math.floor(DomainRandomizationWrapper.DROP_HIGH * n_cells + 1e-9)
        if low > high:
            guess = int(np.rint(rate * n_cells))
            return min(n_cells, max(0, guess))
        span = high - low + 1
        width = DomainRandomizationWrapper.DROP_HIGH - DomainRandomizationWrapper.DROP_LOW
        t = (rate - DomainRandomizationWrapper.DROP_LOW) / width
        if t < 0.0:
            t = 0.0
        if t > 0.999999:
            t = 0.999999
        return low + int(t * span)

    @staticmethod
    def plan_dropout(rng, occupied: np.ndarray) -> tuple[np.ndarray, int]:
        duration = int(rng.integers(1, 3))
        rate = float(rng.uniform(
            DomainRandomizationWrapper.DROP_LOW,
            DomainRandomizationWrapper.DROP_HIGH,
        ))
        mask = np.zeros(occupied.shape, dtype=bool)
        index = np.flatnonzero(np.asarray(occupied, dtype=bool))
        n_drop = DomainRandomizationWrapper.dropout_count(int(index.size), rate)
        if n_drop > 0:
            picked = rng.choice(index, size=n_drop, replace=False)
            mask.ravel()[picked] = True
        return mask, duration

    @staticmethod
    def apply_dropout(spatial: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.array(spatial, dtype=np.float32, copy=True)
        out[: DomainRandomizationWrapper.UNIT_CHANNELS] *= ~mask
        return out

    @staticmethod
    def sample_shift(rng) -> tuple[float, float]:
        limit = DomainRandomizationWrapper.JITTER_LIMIT
        std = DomainRandomizationWrapper.JITTER_STD
        dy = float(np.clip(rng.normal(0.0, std), -limit, limit))
        dx = float(np.clip(rng.normal(0.0, std), -limit, limit))
        return dy, dx

    @staticmethod
    def shift_grid(grid: np.ndarray, dy: float, dx: float) -> np.ndarray:
        """Move values by dy rows and dx columns. Samples off the grid are 0."""
        grid = np.asarray(grid, dtype=np.float32)
        height, width = grid.shape
        rows = np.arange(height, dtype=np.float32) - np.float32(dy)
        cols = np.arange(width, dtype=np.float32) - np.float32(dx)
        row0 = np.floor(rows).astype(np.int32)
        col0 = np.floor(cols).astype(np.int32)
        row_weight = rows - row0
        col_weight = cols - col0

        def take(row_idx, col_idx):
            valid = (
                (row_idx >= 0) & (row_idx < height)
            )[:, None] & (
                (col_idx >= 0) & (col_idx < width)
            )[None, :]
            row_clip = np.clip(row_idx, 0, height - 1)
            col_clip = np.clip(col_idx, 0, width - 1)
            values = grid[row_clip[:, None], col_clip[None, :]]
            return np.where(valid, values, np.float32(0.0))

        mixed = (
            take(row0, col0) * (1.0 - row_weight)[:, None] * (1.0 - col_weight)[None, :]
            + take(row0, col0 + 1) * (1.0 - row_weight)[:, None] * col_weight[None, :]
            + take(row0 + 1, col0) * row_weight[:, None] * (1.0 - col_weight)[None, :]
            + take(row0 + 1, col0 + 1) * row_weight[:, None] * col_weight[None, :]
        )
        return mixed.astype(np.float32, copy=False)

    @staticmethod
    def apply_elixir_noise(global_vector: np.ndarray, noise: float) -> np.ndarray:
        out = np.array(global_vector, dtype=np.float32, copy=True)
        elixir = float(out[DomainRandomizationWrapper.ELIXIR_INDEX]) * DomainRandomizationWrapper.ELIXIR_MAX
        elixir += noise
        if elixir < 0.0:
            elixir = 0.0
        if elixir > DomainRandomizationWrapper.ELIXIR_MAX:
            elixir = DomainRandomizationWrapper.ELIXIR_MAX
        out[DomainRandomizationWrapper.ELIXIR_INDEX] = np.float32(
            elixir / DomainRandomizationWrapper.ELIXIR_MAX
        )
        return out

    @staticmethod
    def _copy_action(action: dict) -> dict:
        zone = action["action_zone_xy"]
        return {
            "action_card_slot": int(action["action_card_slot"]),
            "action_zone_xy": [int(zone[0]), int(zone[1])],
        }
