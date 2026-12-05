"""Behavior tests for scripted opponents and domain randomization."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np

from contracts.validators import (
    TILE_MASK_SHAPE,
    check_card_mask_consistency,
    expected_card_mask,
)
from sim.domain_rand import DomainRandomizationWrapper
from sim.scripted_opponents import (
    BridgeSpamBot,
    HeavyBeatdownBot,
    PassiveBot,
    RandomBot,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "contracts" / "state_schema.json").read_text(encoding="utf-8"))
SPELL_IDS = {card["id"] for card in SCHEMA["deck_config"]["cards"] if card["is_spell"]}
WAIT = {"action_card_slot": 0, "action_zone_xy": [0, 0]}


def make_obs(elixir, hand, *, enemy=(), units=(), mask_rows=range(8, 16), mask_cols=range(12)):
    """hand entries are (card_id, cost) or None for an empty slot."""
    spatial = np.zeros((14, 16, 12), dtype=np.float32)
    for row in mask_rows:
        for col in mask_cols:
            spatial[13, row, col] = 1.0
    for row, col, channel, value in enemy:
        spatial[channel, row, col] = value
    for row, col, channel, value in units:
        spatial[channel, row, col] = value
    global_vector = np.zeros(20, dtype=np.float32)
    global_vector[0] = np.float32(elixir / 10.0)
    for index, card in enumerate(hand):
        if card is None:
            global_vector[4 + index] = -1.0
            continue
        card_id, cost = card
        global_vector[4 + index] = card_id
        global_vector[8 + index] = np.float32(cost / 10.0)
    return {"spatial_grid": spatial, "global_vector": global_vector}


def filled_interior(elixir=5.0):
    """Unit mass inset by 2 tiles so a +/-1.5 shift cannot leave the grid."""
    spatial = np.zeros((14, 16, 12), dtype=np.float32)
    spatial[13, 8:16, :] = 1.0
    spatial[0, 2:14, 2:10] = 1.0
    global_vector = np.zeros(20, dtype=np.float32)
    global_vector[0] = np.float32(elixir / 10.0)
    global_vector[4:8] = -1.0
    return {"spatial_grid": spatial, "global_vector": global_vector}


class FakeClashEnv(gym.Env):
    """Tiny stand-in. sim/env_wrapper.py belongs to another owner."""

    def __init__(self, observation, episode_len=8, share_arrays=False):
        super().__init__()
        self.observation = observation
        self.episode_len = episode_len
        self.share_arrays = share_arrays
        self.t = 0
        self.received = []
        self.action_space = gym.spaces.Dict(
            {
                "action_card_slot": gym.spaces.Discrete(5),
                "action_zone_xy": gym.spaces.MultiDiscrete([8, 12]),
            }
        )
        self.observation_space = gym.spaces.Dict(
            {
                "spatial_grid": gym.spaces.Box(-np.inf, np.inf, (14, 16, 12), dtype=np.float32),
                "global_vector": gym.spaces.Box(-np.inf, np.inf, (20,), dtype=np.float32),
            }
        )

    def _obs(self):
        if self.share_arrays:
            return self.observation
        return {
            "spatial_grid": self.observation["spatial_grid"].copy(),
            "global_vector": self.observation["global_vector"].copy(),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.received = []
        return self._obs(), {}

    def step(self, action):
        self.received.append(action)
        self.t += 1
        done = self.t >= self.episode_len
        return self._obs(), 0.0, done, False, {}


def zone_in_validator_range(zone) -> bool:
    """Same bounds as validate_action_message: zone[0] in 0..7, zone[1] in 0..11."""
    row, col = zone
    return row in range(TILE_MASK_SHAPE[0]) and col in range(TILE_MASK_SHAPE[1])


def action_is_legal(obs, action) -> bool:
    slot = action["action_card_slot"]
    row, col = action["action_zone_xy"]
    if slot not in range(5) or not zone_in_validator_range(action["action_zone_xy"]):
        return False
    if slot == 0:
        return True
    index = slot - 1
    global_vector = obs["global_vector"]
    card_id = int(np.rint(float(global_vector[4 + index])))
    cost = int(np.rint(float(global_vector[8 + index]) * 10.0))
    elixir = float(global_vector[0]) * 10.0
    if card_id < 0 or cost > elixir + 1e-3:
        return False
    if card_id not in SPELL_IDS:
        mask = obs["spatial_grid"][13]
        if not (mask[2 * row, col] > 0.0 and mask[2 * row + 1, col] > 0.0):
            return False
    return True


class OpponentTests(unittest.TestCase):
    def test_random_bot_is_seeded_and_legal(self):
        # Only column 0 of the back rank is a legal troop tile. Fireball may go anywhere.
        spatial_mask_cols = [0]
        obs = make_obs(
            4.0,
            [(0, 3), (2, 5), (6, 4), None],
            mask_rows=range(14, 16),
            mask_cols=spatial_mask_cols,
        )
        first = RandomBot(123)
        second = RandomBot(123)
        sequence_a = [first.act(obs) for _ in range(30)]
        sequence_b = [second.act(obs) for _ in range(30)]
        self.assertEqual(sequence_a, sequence_b)
        other = [RandomBot(124).act(obs) for _ in range(30)]
        self.assertNotEqual(sequence_a, other)

        seen = set()
        bot = RandomBot(0)
        for _ in range(200):
            action = bot.act(obs)
            self.assertTrue(action_is_legal(obs, action))
            slot = action["action_card_slot"]
            seen.add(slot)
            if slot == 1:
                self.assertEqual(action["action_zone_xy"], [7, 0])
            self.assertNotIn(slot, (2, 4))
        self.assertEqual(seen, {0, 1, 3})

    def test_spell_zones_cover_every_row_and_column(self):
        # Fireball is legal on every tactical tile.
        obs = make_obs(4.0, [(6, 4), None, None, None])
        rows = set()
        cols = set()
        bot = RandomBot(0)
        for _ in range(600):
            action = bot.act(obs)
            zone = action["action_zone_xy"]
            self.assertTrue(zone_in_validator_range(zone), zone)
            self.assertTrue(action_is_legal(obs, action), action)
            if action["action_card_slot"] != 0:
                rows.add(zone[0])
                cols.add(zone[1])
        self.assertEqual(rows, set(range(TILE_MASK_SHAPE[0])))
        self.assertEqual(cols, set(range(TILE_MASK_SHAPE[1])))

    def test_passive_bot(self):
        quiet = make_obs(5.0, [(0, 3), (2, 5), (3, 4), (7, 3)])
        self.assertEqual(PassiveBot().act(quiet), WAIT)
        self.assertEqual(PassiveBot().act(quiet), PassiveBot().act(quiet))

        # Enemy still on their half: not a threat.
        their_half = make_obs(
            5.0,
            [(0, 3), (2, 5), (3, 4), (7, 3)],
            enemy=[(3, 5, 6, 1.0)],
        )
        self.assertEqual(PassiveBot().act(their_half), WAIT)

        # Arrows and knight both cost 3. Defend with the troop, on the threat tile.
        threat = make_obs(
            3.0,
            [(7, 3), (0, 3), None, None],
            enemy=[(10, 5, 6, 1.0)],
        )
        self.assertEqual(
            PassiveBot().act(threat),
            {"action_card_slot": 2, "action_zone_xy": [5, 5]},
        )

        # Full elixir with no threat: cheapest card, back rank, and do not leak.
        full = make_obs(9.0, [(0, 3), (2, 5), (3, 4), (6, 4)])
        self.assertEqual(
            PassiveBot().act(full),
            {"action_card_slot": 1, "action_zone_xy": [7, 5]},
        )

        # A threat outranks the leak rule. Same board at 9 elixir still answers the unit.
        pressed = make_obs(
            9.0,
            [(0, 3), (2, 5), (3, 4), (6, 4)],
            enemy=[(10, 5, 6, 1.0)],
        )
        self.assertEqual(
            PassiveBot().act(pressed),
            {"action_card_slot": 1, "action_zone_xy": [5, 5]},
        )

        broke = make_obs(0.0, [(0, 3), None, None, None], enemy=[(10, 5, 6, 1.0)])
        self.assertEqual(PassiveBot().act(broke), WAIT)

    def test_bridge_spam_bot(self):
        board = make_obs(5.0, [(0, 3), (2, 5), (3, 4), (6, 4)])
        self.assertEqual(
            BridgeSpamBot().act(board),
            {"action_card_slot": 1, "action_zone_xy": [4, 2]},
        )
        self.assertEqual(BridgeSpamBot().act(board), BridgeSpamBot().act(board))

        spell_only = make_obs(3.0, [(7, 3), (2, 5), None, None])
        self.assertEqual(
            BridgeSpamBot().act(spell_only),
            {"action_card_slot": 1, "action_zone_xy": [4, 2]},
        )

        # Troop wins the tie with a same-cost spell.
        tied = make_obs(3.0, [(7, 3), (0, 3), None, None])
        self.assertEqual(BridgeSpamBot().act(tied)["action_card_slot"], 2)

        poor = make_obs(2.0, [(0, 3), (2, 5), (3, 4), (6, 4)])
        self.assertEqual(BridgeSpamBot().act(poor), WAIT)

    def test_heavy_beatdown_bot(self):
        hand = [(0, 3), (2, 5), (3, 4), (6, 4)]
        self.assertEqual(HeavyBeatdownBot().act(make_obs(4.0, hand)), WAIT)
        self.assertEqual(
            HeavyBeatdownBot().act(make_obs(5.0, hand)),
            {"action_card_slot": 2, "action_zone_xy": [7, 5]},
        )
        # Giant is legal at 9 elixir too, so it is played instead of the support troop.
        self.assertEqual(
            HeavyBeatdownBot().act(make_obs(9.0, hand))["action_card_slot"],
            2,
        )

        no_giant = [(0, 3), (3, 4), (6, 4), (7, 3)]
        self.assertEqual(HeavyBeatdownBot().act(make_obs(6.0, no_giant)), WAIT)
        self.assertEqual(
            HeavyBeatdownBot().act(make_obs(9.0, no_giant)),
            {"action_card_slot": 2, "action_zone_xy": [7, 5]},
        )
        spells = [(6, 4), (7, 3), None, None]
        self.assertEqual(HeavyBeatdownBot().act(make_obs(10.0, spells)), WAIT)
        self.assertEqual(
            HeavyBeatdownBot().act(make_obs(5.0, hand)),
            HeavyBeatdownBot().act(make_obs(5.0, hand)),
        )

    def test_bots_do_not_mutate_the_observation(self):
        obs = make_obs(
            8.0,
            [(0, 3), (2, 5), (3, 4), (6, 4)],
            enemy=[(10, 5, 6, 0.5)],
        )
        spatial = obs["spatial_grid"].copy()
        global_vector = obs["global_vector"].copy()
        for bot in (RandomBot(1), PassiveBot(), BridgeSpamBot(), HeavyBeatdownBot()):
            bot.act(obs)
        self.assertTrue(np.array_equal(obs["spatial_grid"], spatial))
        self.assertTrue(np.array_equal(obs["global_vector"], global_vector))

    def test_learned_policy_files_do_not_import_opponents(self):
        for relative in ("ml/model.py", "serve/policy_server.py"):
            path = ROOT / relative
            if path.exists():
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("scripted_opponents", text)


class DomainRandTests(unittest.TestCase):
    def test_shift_grid_and_shift_clip(self):
        grid = np.zeros((16, 12), dtype=np.float32)
        grid[8, 6] = 1.0
        moved = DomainRandomizationWrapper.shift_grid(grid, dy=1.0, dx=0.0)
        self.assertAlmostEqual(float(moved[9, 6]), 1.0, places=5)
        self.assertAlmostEqual(float(moved.sum()), 1.0, places=5)
        half = DomainRandomizationWrapper.shift_grid(grid, dy=0.5, dx=0.0)
        self.assertAlmostEqual(float(half[8, 6]), 0.5, places=5)
        self.assertAlmostEqual(float(half[9, 6]), 0.5, places=5)

        rng = np.random.default_rng(0)
        saw_motion = False
        for _ in range(40):
            dy, dx = DomainRandomizationWrapper.sample_shift(rng)
            self.assertLessEqual(abs(dy), 1.5 + 1e-6)
            self.assertLessEqual(abs(dx), 1.5 + 1e-6)
            if abs(dy) > 1e-3 or abs(dx) > 1e-3:
                saw_motion = True
        self.assertTrue(saw_motion)

    def test_dropout_count_stays_in_band_when_it_can(self):
        rng = np.random.default_rng(0)
        for n_cells in range(0, 201):
            low = math.ceil(0.10 * n_cells - 1e-9)
            high = math.floor(0.15 * n_cells + 1e-9)
            for _ in range(4):
                rate = float(rng.uniform(0.10, 0.15))
                count = DomainRandomizationWrapper.dropout_count(n_cells, rate)
                self.assertGreaterEqual(count, 0)
                self.assertLessEqual(count, n_cells)
                if low <= high:
                    if n_cells == 0:
                        self.assertEqual(count, 0)
                    else:
                        fraction = count / n_cells
                        self.assertGreaterEqual(fraction, 0.10 - 1e-9)
                        self.assertLessEqual(fraction, 0.15 + 1e-9)

    def test_wrapper_reproducible_and_bounded(self):
        base = filled_interior(5.0)

        def run(seed):
            env = DomainRandomizationWrapper(
                FakeClashEnv(base, episode_len=6),
                seed=seed,
            )
            obs, _info = env.reset(seed=seed)
            frames = [obs]
            received = []
            for step in range(6):
                obs, reward, _terminated, _truncated, _info = env.step(
                    {"action_card_slot": 1, "action_zone_xy": [step, 1]}
                )
                self.assertIsInstance(reward, float)
                frames.append(obs)
                received.append(env.env.received[-1])
            return frames, received

        frames_a, received_a = run(0)
        frames_b, received_b = run(0)
        frames_c, _received_c = run(1)
        self.assertEqual(received_a, received_b)
        differ = False
        for left, right in zip(frames_a, frames_b):
            self.assertTrue(np.array_equal(left["spatial_grid"], right["spatial_grid"]))
            self.assertTrue(np.array_equal(left["global_vector"], right["global_vector"]))
        for left, right in zip(frames_a, frames_c):
            if not np.array_equal(left["spatial_grid"], right["spatial_grid"]):
                differ = True
        self.assertTrue(differ)

        tower = base["spatial_grid"][12].copy()
        mask = base["spatial_grid"][13].copy()
        base_mass = float(base["spatial_grid"][:12].sum())
        occupied = int(np.any(base["spatial_grid"][:12] > 0.0, axis=0).sum())
        elixirs = []
        for frame in frames_a:
            spatial = frame["spatial_grid"]
            self.assertTrue(np.array_equal(spatial[12], tower))
            self.assertTrue(np.array_equal(spatial[13], mask))
            elixir = float(frame["global_vector"][0]) * 10.0
            self.assertGreaterEqual(elixir, 0.0)
            self.assertLessEqual(elixir, 10.0)
            self.assertLessEqual(abs(elixir - 5.0), 0.5 + 1e-4)
            drop = 1.0 - float(spatial[:12].sum()) / base_mass
            self.assertGreaterEqual(drop, 0.10 - 1e-3)
            self.assertLessEqual(drop, 0.15 + 1e-3)
            elixirs.append(elixir)
        self.assertGreater(occupied, 0)
        self.assertGreater(max(elixirs) - min(elixirs), 0.05)

    def test_dropout_lasts_one_or_two_ticks_and_hits_the_band(self):
        base = filled_interior(5.0)
        base_mass = float(base["spatial_grid"][:12].sum())
        occupied = int(np.count_nonzero(np.any(base["spatial_grid"][:12] > 0.0, axis=0)))
        durations = set()
        for seed in range(12):
            env = DomainRandomizationWrapper(FakeClashEnv(base, episode_len=24), seed=seed)
            obs, _info = env.reset(seed=seed)
            left_trace = []
            for _step in range(16):
                drop = 1.0 - float(obs["spatial_grid"][:12].sum()) / base_mass
                mask_fraction = float(env._dropout_mask.sum()) / occupied
                self.assertAlmostEqual(drop, mask_fraction, places=3)
                self.assertGreaterEqual(mask_fraction, 0.10 - 1e-9)
                self.assertLessEqual(mask_fraction, 0.15 + 1e-9)
                self.assertTrue(np.array_equal(obs["spatial_grid"][12], base["spatial_grid"][12]))
                self.assertTrue(np.array_equal(obs["spatial_grid"][13], base["spatial_grid"][13]))
                left_trace.append(env._dropout_left)
                obs, _reward, _terminated, _truncated, _info = env.step(WAIT)
            index = 0
            while index < len(left_trace):
                if left_trace[index] == 0:
                    durations.add(1)
                    index += 1
                elif index + 1 == len(left_trace) and left_trace[index] == 1:
                    # Trace ended on the first tick of a 2-tick dropout.
                    durations.add(2)
                    index += 1
                elif (
                    index + 1 < len(left_trace)
                    and left_trace[index] == 1
                    and left_trace[index + 1] == 0
                ):
                    durations.add(2)
                    index += 2
                else:
                    self.fail(f"dropout timer is not 1-2 ticks: {left_trace}")
        self.assertEqual(durations, {1, 2})

    def test_tile_jitter_stays_within_one_and_a_half_tiles(self):
        obs = make_obs(5.0, [None, None, None, None], units=[(8, 6, 0, 1.0)])
        env = DomainRandomizationWrapper(FakeClashEnv(obs, episode_len=30), seed=2)
        frame, _info = env.reset(seed=2)
        shifts = []
        for _step in range(25):
            channel = frame["spatial_grid"][0]
            mass = float(channel.sum())
            self.assertAlmostEqual(mass, 1.0, places=4)
            rows, cols = np.indices(channel.shape)
            com_y = float((rows * channel).sum() / mass)
            com_x = float((cols * channel).sum() / mass)
            # Each axis is clipped to +/-1.5. The diagonal can be longer.
            self.assertLessEqual(abs(com_y - 8.0), 1.5 + 1e-3)
            self.assertLessEqual(abs(com_x - 6.0), 1.5 + 1e-3)
            shifts.append(max(abs(com_y - 8.0), abs(com_x - 6.0)))
            frame, _reward, _terminated, _truncated, _info = env.step(WAIT)
        self.assertGreater(max(shifts), 0.05)

    def test_elixir_noise_clips_at_the_ends(self):
        for elixir, low, high in ((0.0, 0.0, 0.5), (10.0, 9.5, 10.0)):
            obs = make_obs(elixir, [None, None, None, None])
            env = DomainRandomizationWrapper(FakeClashEnv(obs, episode_len=20), seed=3)
            frame, _info = env.reset(seed=3)
            for _step in range(15):
                value = float(frame["global_vector"][0]) * 10.0
                self.assertGreaterEqual(value, low - 1e-4)
                self.assertLessEqual(value, high + 1e-4)
                frame, _reward, _terminated, _truncated, _info = env.step(WAIT)

    def test_card_mask_follows_the_noisy_elixir(self):
        obs = make_obs(3.0, [(0, 3), (3, 4), None, None])
        obs["legal_card_mask"] = expected_card_mask(obs["global_vector"])
        seen = set()
        for seed in range(20):
            env = FakeClashEnv(obs, share_arrays=True)
            frame, _info = DomainRandomizationWrapper(env, seed=seed).reset(seed=seed)
            check_card_mask_consistency(frame["legal_card_mask"], frame["global_vector"])
            seen.add(int(frame["legal_card_mask"][1]))
        self.assertEqual(seen, {0, 1})
        self.assertEqual(obs["legal_card_mask"].tolist(), [1, 1, 0, 0, 0])

    def test_action_delay_is_one_tick(self):
        lags = set()
        base = make_obs(5.0, [(0, 3), None, None, None])
        for seed in range(24):
            env = DomainRandomizationWrapper(FakeClashEnv(base, episode_len=8), seed=seed)
            env.reset(seed=seed)
            sent = []
            for step in range(6):
                action = {"action_card_slot": 1, "action_zone_xy": [step, 3]}
                sent.append(action)
                env.step(action)
            received = env.env.received
            lag = 0
            while lag < len(received) and received[lag] == WAIT:
                lag += 1
            self.assertEqual(lag, 1)
            for index, action in enumerate(sent):
                if index + lag < len(received):
                    self.assertEqual(received[index + lag], action)
            lags.add(lag)
        self.assertEqual(lags, {1})

    def test_delay_copies_the_action_and_does_not_mutate_env_arrays(self):
        obs = filled_interior(4.0)
        original_spatial = obs["spatial_grid"].copy()
        original_global = obs["global_vector"].copy()
        env = DomainRandomizationWrapper(
            FakeClashEnv(obs, episode_len=4, share_arrays=True),
            seed=5,
        )
        env.reset(seed=5)
        action = {"action_card_slot": 1, "action_zone_xy": [3, 4]}
        env.step(action)
        action["action_card_slot"] = 4
        action["action_zone_xy"][0] = 9
        env.step(WAIT)
        env.step({"action_card_slot": 2, "action_zone_xy": [1, 1]})
        self.assertIn(
            {"action_card_slot": 1, "action_zone_xy": [3, 4]},
            env.env.received,
        )
        self.assertTrue(np.array_equal(env.env.observation["spatial_grid"], original_spatial))
        self.assertTrue(np.array_equal(env.env.observation["global_vector"], original_global))

    def test_fifty_episode_rollout(self):
        fixtures = [
            make_obs(5.0, [(0, 3), (2, 5), (3, 4), (6, 4)]),
            make_obs(
                7.0,
                [(0, 3), (2, 5), (3, 4), (7, 3)],
                enemy=[(11, 2, 6, 0.8), (12, 8, 8, 0.4)],
            ),
            make_obs(9.5, [(0, 3), (1, 3), (4, 4), (5, 3)]),
            make_obs(0.0, [(0, 3), (2, 5), (6, 4), (7, 3)]),
            make_obs(5.0, [(2, 5), None, None, None]),
            make_obs(10.0, [(6, 4), (7, 3), None, None]),
            make_obs(3.0, [None, None, None, None]),
            make_obs(
                6.0,
                [(0, 3), (3, 4), (5, 3), (6, 4)],
                units=[(0, 0, 0, 1.0), (15, 11, 4, 0.2)],
                mask_rows=range(0, 16),
            ),
        ]
        steps = 0
        for episode in range(50):
            bot = (RandomBot(episode), PassiveBot(), BridgeSpamBot(), HeavyBeatdownBot())[episode % 4]
            raw = fixtures[episode % len(fixtures)]
            env = DomainRandomizationWrapper(
                FakeClashEnv(raw, episode_len=8),
                seed=episode,
            )
            obs, _info = env.reset(seed=episode)
            done = False
            guard = 0
            while not done:
                seen_spatial = obs["spatial_grid"].copy()
                seen_global = obs["global_vector"].copy()
                seen = {"spatial_grid": seen_spatial, "global_vector": seen_global}
                action = bot.act(seen)
                self.assertTrue(action_is_legal(seen, action), action)
                self.assertTrue(np.all(np.isfinite(seen_spatial)))
                obs, reward, terminated, truncated, _info = env.step(action)
                self.assertTrue(math.isfinite(float(reward)))
                elixir = float(obs["global_vector"][0]) * 10.0
                self.assertGreaterEqual(elixir, 0.0)
                self.assertLessEqual(elixir, 10.0)
                self.assertEqual(obs["spatial_grid"].shape, (14, 16, 12))
                self.assertEqual(obs["global_vector"].shape, (20,))
                done = bool(terminated or truncated)
                guard += 1
                steps += 1
                self.assertLessEqual(guard, 8)
            self.assertEqual(guard, 8)
            for received in env.env.received:
                self.assertIn(received["action_card_slot"], range(5))
                self.assertTrue(zone_in_validator_range(received["action_zone_xy"]), received)
        self.assertEqual(steps, 400)
        print(f"50-episode rollout: episodes=50 steps={steps} crashes=0", flush=True)


if __name__ == "__main__":
    unittest.main()
