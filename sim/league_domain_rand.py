"""Observation noise and action lag for simulator training."""

from __future__ import annotations

import math
from collections import deque

import gymnasium as gym
import numpy as np

from contracts.frame_validators import Validators
from sim.league_opponents import Action


class DomainRandomizationWrapper(gym.Wrapper):
    """Drops unit cells, jitters tiles, perturbs elixir, and delays actions.

    One env step of delay stands for 300 ms of USB ADB lag, so a delay of
    1 or 2 steps is 300-600 ms. The delay is drawn once per episode.

    Dactyl-style curriculum: ``set_progress(p)`` with ``p`` in [0, 1] scales how harsh
    the dropout and action delay are (OpenAI et al., "Learning Dexterous In-Hand
    Manipulation", 2018):

    * ``p < 0.40``          no dropout, no delay (clean observations)
    * ``0.40 <= p < 0.70``  dropout ramps linearly up to a 15-30% band, delay in {0, 1}
    * ``p >= 0.70``         dropout 25-50%, delay in {1, 2}

    Until ``set_progress`` is called the wrapper keeps its original fixed regime
    (10-15% dropout, delay in {1, 2}), which is what the legacy tests pin down.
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

    # Curriculum thresholds and bands (see class docstring).
    CURRICULUM_RAMP_START = 0.40
    CURRICULUM_FULL = 0.70
    RAMP_DROP_HIGH = (0.15, 0.30)
    FULL_DROP = (0.25, 0.50)

    # global_vector[19] = elapsed_since_last_play_norm (10 s at 2 Hz).
    ELAPSED_INDEX = 19
    PLAY_NORM_TICKS = 20.0

    def __init__(self, env, seed: int | None = None):
        super().__init__(env)
        self._rng = np.random.default_rng(seed)
        self._dropout_left = 0
        self._dropout_mask = None
        self._delay = None
        self._pending = None
        self._progress: float | None = None  # None -> legacy fixed regime
        self._ticks_since_sent = 0

    @property
    def progress(self) -> float:
        """Curriculum progress; 1.0 until set_progress() has been called."""
        return 1.0 if self._progress is None else self._progress

    def set_progress(self, p: float) -> None:
        """Set curriculum progress p in [0, 1]. Delay applies from the next reset, dropout immediately."""
        p = float(p)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"progress must be in [0.0, 1.0], got {p}")
        self._progress = p

    @staticmethod
    def curriculum_params(p: float) -> tuple[float, float, tuple[int, int]]:
        """Return (drop_low, drop_high, (delay_min, delay_max)) for progress p."""
        cls = DomainRandomizationWrapper
        if p < cls.CURRICULUM_RAMP_START:
            return 0.0, 0.0, (0, 0)
        if p < cls.CURRICULUM_FULL:
            t = (p - cls.CURRICULUM_RAMP_START) / (cls.CURRICULUM_FULL - cls.CURRICULUM_RAMP_START)
            return cls.RAMP_DROP_HIGH[0] * t, cls.RAMP_DROP_HIGH[1] * t, (0, 1)
        return cls.FULL_DROP[0], cls.FULL_DROP[1], (1, 2)

    def _regime(self) -> tuple[float, float, tuple[int, int]]:
        if self._progress is None:
            return self.DROP_LOW, self.DROP_HIGH, (1, 2)
        return self.curriculum_params(self._progress)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        self._dropout_left = 0
        self._dropout_mask = None
        _, _, (delay_lo, delay_hi) = self._regime()
        self._delay = int(self._rng.integers(delay_lo, delay_hi + 1))
        self._pending = deque(Action.wait() for _ in range(self._delay))
        self._ticks_since_sent = 0
        return self._randomize(obs), info

    def step(self, action):
        if self._pending is None:
            raise RuntimeError("reset the environment before stepping")
        sent = self._copy_action(action)
        # The cooldown signal tracks when the policy SENT a play, not when the lagged
        # env receives it, so the policy sees an explicit cooldown under action delay.
        if sent["action_card_slot"] > 0:
            self._ticks_since_sent = 0
        else:
            self._ticks_since_sent += 1
        self._pending.append(sent)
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
            drop_low, drop_high, _ = self._regime()
            self._dropout_mask, duration = self.plan_dropout(
                self._rng, occupied, drop_low=drop_low, drop_high=drop_high
            )
            self._dropout_left = duration
        self._dropout_left -= 1
        spatial = self.apply_dropout(spatial, self._dropout_mask)
        dy, dx = self.sample_shift(self._rng)
        for channel in range(self.UNIT_CHANNELS):
            spatial[channel] = self.shift_grid(spatial[channel], dy, dx)
        noise = float(self._rng.uniform(-self.ELIXIR_NOISE, self.ELIXIR_NOISE))
        global_vector = self.apply_elixir_noise(global_vector, noise)
        if global_vector.shape[0] > self.ELAPSED_INDEX:
            global_vector[self.ELAPSED_INDEX] = np.float32(
                min(1.0, self._ticks_since_sent / self.PLAY_NORM_TICKS)
            )
        out = dict(obs)
        out["spatial_grid"] = spatial
        out["global_vector"] = global_vector
        # Elixir noise moved global_vector[0]; rebuild the card mask from the noisy vector so
        # it stays exactly consistent with Validators.check_card_mask_consistency.
        out["legal_card_mask"] = Validators.expected_card_mask(global_vector)
        return out

    @staticmethod
    def dropout_count(
        n_cells: int,
        rate: float,
        drop_low: float | None = None,
        drop_high: float | None = None,
    ) -> int:
        """How many occupied cells to drop. Stays inside [drop_low, drop_high] (default 10-15%) when possible."""
        if n_cells <= 0:
            return 0
        if drop_low is None:
            drop_low = DomainRandomizationWrapper.DROP_LOW
        if drop_high is None:
            drop_high = DomainRandomizationWrapper.DROP_HIGH
        if drop_high <= 0.0:
            return 0
        low = math.ceil(drop_low * n_cells - 1e-9)
        high = math.floor(drop_high * n_cells + 1e-9)
        width = drop_high - drop_low
        if low > high or width <= 0.0:
            guess = int(np.rint(rate * n_cells))
            return min(n_cells, max(0, guess))
        span = high - low + 1
        t = (rate - drop_low) / width
        if t < 0.0:
            t = 0.0
        if t > 0.999999:
            t = 0.999999
        return low + int(t * span)

    @staticmethod
    def plan_dropout(
        rng,
        occupied: np.ndarray,
        drop_low: float | None = None,
        drop_high: float | None = None,
    ) -> tuple[np.ndarray, int]:
        if drop_low is None:
            drop_low = DomainRandomizationWrapper.DROP_LOW
        if drop_high is None:
            drop_high = DomainRandomizationWrapper.DROP_HIGH
        duration = int(rng.integers(1, 3))
        rate = float(rng.uniform(drop_low, drop_high))
        mask = np.zeros(occupied.shape, dtype=bool)
        index = np.flatnonzero(np.asarray(occupied, dtype=bool))
        n_drop = DomainRandomizationWrapper.dropout_count(
            int(index.size), rate, drop_low, drop_high
        )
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
