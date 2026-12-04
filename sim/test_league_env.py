"""Tests for sim/env_wrapper.py covering schema validation, combat physics, and throughput."""

from __future__ import annotations

import time

import numpy as np
import pytest

from contracts.frame_validators import Validators
from sim.league_domain_rand import DomainRandomizationWrapper
from sim.league_env import (
    CARD_SPECS,
    DOUBLE_ELIXIR_TICK,
    ELIXIR_REGEN_1X,
    ELIXIR_REGEN_2X,
    MAX_TICKS,
    REGULATION_TICKS,
    RIVER_Y,
    ClashRoyaleEnv,
    VectorizedClashEnv,
    _Unit,
)
from sim.league_opponents import (
    Action,
    BridgeSpamBot,
    HeavyBeatdownBot,
    PassiveBot,
    RandomBot,
)

CARD_ID_BY_NAME = {spec.name: cid for cid, spec in CARD_SPECS.items()}


def _noop_opponent(_obs: dict) -> dict:
    return Action.wait()


def _validate_obs(obs: dict, timestamp_ms: int) -> None:
    msg = ClashRoyaleEnv.to_state_message(obs, timestamp_ms=timestamp_ms, source="local_sim")
    frame = Validators.validate_state_message(msg)
    assert frame.spatial_grid.shape == (14, 16, 12)
    assert frame.spatial_grid.dtype == np.float32
    assert frame.global_vector.shape == (20,)
    assert frame.global_vector.dtype == np.float32
    assert frame.legal_card_mask.shape == (5,)
    assert frame.legal_card_mask.dtype == np.uint8
    assert frame.legal_tile_mask.shape == (8, 12)
    assert frame.legal_tile_mask.dtype == np.uint8


def _force_card_in_slot0(env: ClashRoyaleEnv, side: int, card_name: str, elixir: float = 10.0) -> int:
    cid = CARD_ID_BY_NAME[card_name]
    player = env._players[side]
    all_cards = [cid] + [c for c in range(len(CARD_SPECS)) if c != cid]
    player.hand[:] = all_cards[:4]
    player.queue.clear()
    player.queue.extend(all_cards[4:])
    player.elixir = elixir
    return cid


def test_observation_space_and_schema_validation_every_step() -> None:
    env = ClashRoyaleEnv(opponent=BridgeSpamBot(), seed=7)
    policy = RandomBot(seed=13)
    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    _validate_obs(obs, info["timestamp_ms"])

    steps = 0
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = policy.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        _validate_obs(obs, info["timestamp_ms"])
        assert info["win"] in (0.0, 0.5, 1.0)
        assert 0 <= info["ally_crowns"] <= 3
        assert 0 <= info["enemy_crowns"] <= 3
        assert 0.0 <= info["enemy_elixir"] <= 10.0 + 1e-6
        steps += 1
        assert steps <= MAX_TICKS

    assert terminated
    assert steps > 0


@pytest.mark.parametrize(
    "opponent_factory",
    [
        lambda: PassiveBot(),
        lambda: BridgeSpamBot(),
        lambda: HeavyBeatdownBot(),
        lambda: RandomBot(seed=42),
        lambda: (lambda obs: BridgeSpamBot().act(obs)),
    ],
    ids=["PassiveBot", "BridgeSpamBot", "HeavyBeatdownBot", "RandomBot", "CallableSelfPlay"],
)
def test_full_episodes_against_all_opponents(opponent_factory) -> None:
    env = ClashRoyaleEnv(opponent=opponent_factory(), seed=101)
    ally_bot = BridgeSpamBot()
    obs, info = env.reset(seed=101)
    _validate_obs(obs, info["timestamp_ms"])

    done = False
    ticks = 0
    while not done:
        action = ally_bot.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        assert np.isfinite(reward)
        if ticks % 15 == 0 or terminated:
            _validate_obs(obs, info["timestamp_ms"])
        done = terminated or truncated
        ticks += 1
        assert ticks <= MAX_TICKS

    assert terminated
    assert info["win"] in (0.0, 0.5, 1.0)
    assert 0.0 <= info["enemy_elixir"] <= 10.0 + 1e-6


def test_domain_randomization_wrapper_compatibility() -> None:
    base = ClashRoyaleEnv(opponent=HeavyBeatdownBot(), seed=21)
    wrapped = DomainRandomizationWrapper(base, seed=21)
    policy = BridgeSpamBot()

    obs, info = wrapped.reset(seed=21)
    assert obs["spatial_grid"].shape == (14, 16, 12)
    assert obs["global_vector"].shape == (20,)
    assert obs["legal_card_mask"].shape == (5,)
    assert obs["legal_tile_mask"].shape == (8, 12)

    terminated = False
    steps = 0
    while not terminated and steps < 120:
        action = policy.act(obs)
        obs, reward, terminated, truncated, info = wrapped.step(action)
        assert np.all(np.isfinite(obs["spatial_grid"]))
        assert np.all(np.isfinite(obs["global_vector"]))
        assert np.isfinite(reward)
        assert not truncated
        steps += 1
    assert steps > 0


def test_elixir_regen_clock_overtime_and_hand_cycle() -> None:
    env = ClashRoyaleEnv(opponent=_noop_opponent, seed=3)
    obs, info = env.reset(seed=3)
    assert pytest.approx(info["ally_elixir"], abs=1e-6) == 5.0
    assert obs["global_vector"][2] == 0.0
    assert obs["global_vector"][3] == 0.0

    # Verify 1x elixir regeneration.
    obs, _, _, _, info = env.step(Action.wait())
    assert pytest.approx(info["ally_elixir"], abs=1e-6) == 5.0 + ELIXIR_REGEN_1X

    # Verify 4-card hand + FIFO queue cycle on play.
    initial_hand = [int(v) for v in obs["global_vector"][4:8]]
    initial_next = int(obs["global_vector"][12])
    assert len(set(initial_hand)) == 4
    assert initial_next not in initial_hand

    _force_card_in_slot0(env, 0, "knight", elixir=6.0)
    before_hand = list(env._players[0].hand)
    before_next = env._players[0].queue[0]
    obs, _, _, _, info = env.step(Action.play(1, (5, 2)))
    after_hand = [int(v) for v in obs["global_vector"][4:8]]
    assert after_hand[0] == before_next
    assert after_hand[1:] == before_hand[1:]
    assert env._players[0].queue[-1] == before_hand[0]
    assert pytest.approx(info["ally_elixir"], abs=1e-5) == 6.0 - 3.0 + ELIXIR_REGEN_1X

    # Fast-forward to double elixir transition at tick 240.
    env.reset(seed=5)
    env._players[0].elixir = 2.0
    env.tick = DOUBLE_ELIXIR_TICK - 1
    obs, _, _, _, info = env.step(Action.wait())
    assert env.tick == DOUBLE_ELIXIR_TICK
    assert obs["global_vector"][2] == 1.0
    assert pytest.approx(info["ally_elixir"], abs=1e-6) == 2.0 + ELIXIR_REGEN_2X

    # Fast-forward tied game into overtime (tick 360) and full draw (tick 480).
    env.reset(seed=6)
    env.tick = REGULATION_TICKS - 1
    obs, _, terminated, _, info = env.step(Action.wait())
    assert not terminated
    assert obs["global_vector"][3] == 1.0
    assert info["overtime"] is True

    # Sudden death: destroying an enemy tower during overtime ends the match immediately.
    env._players[1].towers[0].hp = 50.0
    _force_card_in_slot0(env, 0, "arrows", elixir=5.0)
    obs, _, terminated, _, info = env.step(Action.play(1, (1, 2)))
    assert terminated
    assert info["ally_crowns"] == 1
    assert info["win"] == 1.0

    # Tied game reaching tick 480 ends in a draw (win == 0.5).
    env.reset(seed=8)
    env.tick = MAX_TICKS - 1
    obs, _, terminated, _, info = env.step(Action.wait())
    assert terminated
    assert info["win"] == 0.5


def test_tower_destruction_unlocks_pocket_and_activates_king() -> None:
    env = ClashRoyaleEnv(opponent=_noop_opponent, seed=11)
    obs, info = env.reset(seed=11)

    # Initially, enemy pocket (tactical rows 2..3, spatial rows 4..7) is illegal.
    assert obs["spatial_grid"][13, 4:8, :].sum() == 0.0
    assert obs["legal_tile_mask"][2:4, :].sum() == 0
    assert info["enemy_king_active"] is False

    # Destroy enemy left Princess Tower with Arrows.
    env._players[1].towers[0].hp = 80.0
    _force_card_in_slot0(env, 0, "arrows", elixir=5.0)
    obs, _, terminated, _, info = env.step(Action.play(1, (1, 2)))
    assert not terminated
    assert info["ally_crowns"] == 1
    assert info["enemy_king_active"] is True

    # Left pocket (spatial rows 4..7, cols 0..5 -> tactical rows 2..3, cols 0..5) is now legal.
    assert np.all(obs["spatial_grid"][13, 4:8, 0:6] == 1.0)
    assert np.all(obs["spatial_grid"][13, 4:8, 6:12] == 0.0)
    assert np.all(obs["legal_tile_mask"][2:4, 0:6] == 1)
    assert np.all(obs["legal_tile_mask"][2:4, 6:12] == 0)
    _validate_obs(obs, info["timestamp_ms"])

    # Ally can now legally deploy a Knight directly in the enemy left pocket!
    _force_card_in_slot0(env, 0, "knight", elixir=5.0)
    obs, _, _, _, info = env.step(Action.play(1, (2, 2)))
    assert not info["illegal_action"]
    assert any(u.side == 0 and u.spec.name == "knight" and u.y < RIVER_Y for u in env._units)

    # Direct spell hit on enemy King Tower also activates it even if Princess Towers are alive.
    env.reset(seed=12)
    assert env._players[1].towers[2].active is False
    _force_card_in_slot0(env, 0, "fireball", elixir=6.0)
    # Cast Fireball directly on enemy King Tower (tactical tile (0, 5)).
    obs, _, _, _, info = env.step(Action.play(1, (0, 5)))
    assert not info["illegal_action"]
    # Fireball travel is up to 2 ticks; step once more to ensure impact.
    obs, _, _, _, info = env.step(Action.wait())
    assert info["enemy_king_active"] is True
    assert info["enemy_tower_hp"][2] < env._players[1].towers[2].max_hp


def test_air_vs_ground_combat_valkyrie_splash_and_giant_targeting() -> None:
    # 1. Minions (flying) are immune to ground-only Knight & Valkyrie, while dealing damage back.
    # Place units at mid-arena (y=8.0, x=6.0) outside all Princess/King tower ranges.
    env = ClashRoyaleEnv(opponent=_noop_opponent, seed=15)
    env.reset(seed=15)
    knight = _Unit(1, 0, CARD_SPECS[CARD_ID_BY_NAME["knight"]], y=8.2, x=5.8)
    knight.deploy_ticks = 0
    valk = _Unit(2, 0, CARD_SPECS[CARD_ID_BY_NAME["valkyrie"]], y=8.2, x=6.2)
    valk.deploy_ticks = 0
    minion = _Unit(3, 1, CARD_SPECS[CARD_ID_BY_NAME["minions"]], y=8.2, x=6.0)
    minion.deploy_ticks = 0
    env._units = [knight, valk, minion]

    for _ in range(4):
        env.step(Action.wait())
    assert minion.hp == minion.max_hp  # ground-only Knight/Valkyrie never damage flying Minion
    assert knight.hp < knight.max_hp or valk.hp < valk.max_hp  # Minion damages ground troop

    # 2. Musketeer (ranged anti-air) kills flying Minion.
    env.reset(seed=16)
    musk = _Unit(1, 0, CARD_SPECS[CARD_ID_BY_NAME["musketeer"]], y=10.5, x=2.5)
    musk.deploy_ticks = 0
    minion = _Unit(2, 1, CARD_SPECS[CARD_ID_BY_NAME["minions"]], y=8.5, x=2.5)
    minion.deploy_ticks = 0
    env._units = [musk, minion]

    for _ in range(6):
        env.step(Action.wait())
    assert not any(u.side == 1 for u in env._units)

    # 3. Valkyrie AoE splash hits multiple enemy Archers on a single swing.
    env.reset(seed=17)
    valk = _Unit(1, 0, CARD_SPECS[CARD_ID_BY_NAME["valkyrie"]], y=9.0, x=5.0)
    valk.deploy_ticks = 0
    a1 = _Unit(2, 1, CARD_SPECS[CARD_ID_BY_NAME["archers"]], y=9.0, x=5.5)
    a2 = _Unit(3, 1, CARD_SPECS[CARD_ID_BY_NAME["archers"]], y=9.0, x=4.5)
    a1.deploy_ticks = 0
    a2.deploy_ticks = 0
    env._units = [valk, a1, a2]
    env.step(Action.wait())
    assert a1.hp < a1.max_hp and a2.hp < a2.max_hp

    # 4. Giant ignores enemy Knight and moves straight toward enemy tower.
    env.reset(seed=18)
    giant = _Unit(1, 0, CARD_SPECS[CARD_ID_BY_NAME["giant"]], y=7.0, x=2.5)
    giant.deploy_ticks = 0
    enemy_knight = _Unit(2, 1, CARD_SPECS[CARD_ID_BY_NAME["knight"]], y=7.0, x=3.2)
    enemy_knight.deploy_ticks = 0
    env._units = [giant, enemy_knight]
    start_y = giant.y
    env.step(Action.wait())
    assert enemy_knight.hp == enemy_knight.max_hp  # Giant never hits troops
    assert giant.y < start_y  # Giant keeps marching north toward enemy Princess Tower


def test_bridge_lane_routing_across_river() -> None:
    env = ClashRoyaleEnv(opponent=_noop_opponent, seed=19)
    env.reset(seed=19)
    # Place ground Knight near center bank (col 5, away from bridges at cols 2 and 9).
    knight = _Unit(1, 0, CARD_SPECS[CARD_ID_BY_NAME["knight"]], y=9.5, x=5.2)
    knight.deploy_ticks = 0
    env._units = [knight]

    crossed = False
    for _ in range(30):
        prev_y = knight.y
        env.step(Action.wait())
        if prev_y >= RIVER_Y and knight.y < RIVER_Y:
            crossed = True
            # Must cross at left bridge (x ~ 2.5) or right bridge (x ~ 9.5).
            assert min(abs(knight.x - 2.5), abs(knight.x - 9.5)) <= 1.05
            break
    assert crossed


def test_spell_damage_and_radius() -> None:
    env = ClashRoyaleEnv(opponent=_noop_opponent, seed=22)
    env.reset(seed=22)
    # Spawn enemy Minions near enemy left tower (y=3.0, x=2.5).
    for i, dy in enumerate((-0.2, 0.0, 0.2)):
        m = _Unit(10 + i, 1, CARD_SPECS[CARD_ID_BY_NAME["minions"]], y=3.0 + dy, x=2.5)
        m.deploy_ticks = 0
        env._units.append(m)

    # Arrows (366 dmg) on enemy tile (1, 2) -> world (3.0, 2.5) wipes all 3 Minions and damages tower.
    _force_card_in_slot0(env, 0, "arrows", elixir=6.0)
    tower_before = env._players[1].towers[0].hp
    obs, reward, _, _, info = env.step(Action.play(1, (1, 2)))
    assert not info["illegal_action"]
    assert not any(u.side == 1 for u in env._units)
    assert info["enemy_tower_hp"][0] == pytest.approx(tower_before - 110.0, abs=1e-3)
    assert reward > 0.0


def test_reward_shaping_config_and_leak_penalty() -> None:
    # Higher defense_weight increases penalty when ally tower takes damage.
    env_low = ClashRoyaleEnv(opponent=_noop_opponent, reward_config={"defense_weight": 0.5}, seed=30)
    env_high = ClashRoyaleEnv(opponent=_noop_opponent, reward_config={"defense_weight": 3.0}, seed=30)
    env_low.reset(seed=30)
    env_high.reset(seed=30)

    for e in (env_low, env_high):
        g = _Unit(1, 1, CARD_SPECS[CARD_ID_BY_NAME["giant"]], y=11.5, x=2.0)
        g.deploy_ticks = 0
        e._units = [g]

    _, r_low, _, _, _ = env_low.step(Action.wait())
    _, r_high, _, _, _ = env_high.step(Action.wait())
    assert r_high < r_low < 0.0

    # Leaking at 10.0 elixir incurs negative penalty.
    env_leak = ClashRoyaleEnv(
        opponent=_noop_opponent,
        reward_config={"elixir_leak_penalty": 0.05},
        seed=31,
    )
    env_leak.reset(seed=31)
    env_leak._players[0].elixir = 10.0
    _, r_leak, _, _, _ = env_leak.step(Action.wait())
    assert r_leak < 0.0


def test_vectorized_clash_env() -> None:
    vec = VectorizedClashEnv(
        num_envs=4,
        opponent_factory=lambda i: RandomBot(seed=100 + i),
        domain_rand=True,
        seed=50,
    )
    obs, infos = vec.reset(seed=50)
    assert obs["spatial_grid"].shape == (4, 14, 16, 12)
    assert obs["global_vector"].shape == (4, 20)
    assert obs["legal_card_mask"].shape == (4, 5)
    assert obs["legal_tile_mask"].shape == (4, 8, 12)
    assert len(infos) == 4

    # Test dict-of-arrays batched action interface.
    batched_actions = {
        "action_card_slot": np.array([0, 0, 0, 0], dtype=np.int64),
        "action_zone_xy": np.zeros((4, 2), dtype=np.int64),
    }
    obs, rewards, terminateds, truncateds, infos = vec.step(batched_actions)
    assert rewards.shape == (4,)
    assert terminateds.shape == (4,)
    assert truncateds.shape == (4,)

    # Test dynamic opponent swap and list-of-dicts actions.
    vec.set_opponent(BridgeSpamBot())
    for _ in range(10):
        obs, rewards, terminateds, truncateds, infos = vec.step([Action.wait() for _ in range(4)])
        assert obs["spatial_grid"].shape == (4, 14, 16, 12)
    vec.close()


def test_gymnasium_check_env() -> None:
    from gymnasium.utils.env_checker import check_env

    env = ClashRoyaleEnv(opponent=PassiveBot(), seed=0)
    check_env(env, skip_render_check=True)


def test_throughput_benchmark() -> None:
    env = ClashRoyaleEnv(opponent=BridgeSpamBot(), seed=99)
    ally = RandomBot(seed=77)
    obs, _ = env.reset(seed=99)

    n_steps = 2000
    t0 = time.perf_counter()
    for _ in range(n_steps):
        action = ally.act(obs)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
    elapsed = time.perf_counter() - t0
    steps_per_sec = n_steps / elapsed
    print(f"\n[benchmark] ClashRoyaleEnv throughput: {steps_per_sec:.1f} steps/sec ({n_steps} steps in {elapsed:.3f}s)")
    assert steps_per_sec >= 500.0
