"""Tests for the 2024-2026 frontier RL training upgrades.

Covers: BC episode-level split, SPO / dual-clip surrogate math, RAD horizontal mirroring,
forced-wait masking, live PFSP EMA + episode-boundary opponent swaps, NashPG moving-magnet KL,
L2-Init, critic warmup, kickstarting schedule, dual-gamma GAE, finetune_live 2x mirrored batches
and a fast end-to-end 2-update PPO smoke run.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.league_model import NUM_ZONES, TACTICAL_COLS, build_model, is_card_spell
from ml.train_bc import TrajectoryBCDataset, split_train_val_indices
from ml.train_ppo_league import (
    FrameStackManager,
    LeagueManager,
    RunningRewardScaler,
    _collect_rollout,
    _policy_kl_terms,
    _ppo_update,
    _spell_mask_for_slots,
    compute_gae,
    ema_update_,
    kickstart_coef_at,
    kl_from_logits,
    l2_init_penalty,
    make_frozen_copy,
    mirror_batch,
    mirror_zone_index,
    mirror_zone_logits,
    policy_loss_per_sample,
    repo_adjust_advantages,
    resolve_critic_warmup_updates,
    snapshot_params,
    train_ppo_league,
    value_loss,
)


# ---------------------------------------------------------------------------
# Synthetic helpers
# ---------------------------------------------------------------------------


def _global_vec(n: int, rng: np.random.Generator) -> np.ndarray:
    gv = np.zeros((n, 20), dtype=np.float32)
    gv[:, 0] = 1.0  # full elixir
    gv[:, 1] = np.linspace(0.0, 0.9, n, dtype=np.float32)
    gv[:, 4:8] = np.array([0, 1, 6, 7], dtype=np.float32)  # 6, 7 are spells
    gv[:, 8:12] = 0.2
    gv[:, 12] = 2.0
    gv[:, 13:19] = rng.uniform(0.2, 1.0, size=(n, 6)).astype(np.float32)
    return gv


def _synthetic_rollout(n: int, seed: int = 0, forced_wait: bool = False) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    spatial = torch.rand((n, 14, 16, 12), generator=g)
    spatial[:, 13] = 1.0  # every tile is a legal troop placement
    card_mask = torch.ones((n, 5), dtype=torch.bool)
    if forced_wait:
        card_mask[:, 1:] = False
    card_action = torch.zeros(n, dtype=torch.long) if forced_wait else torch.randint(0, 5, (n,), generator=g)
    return {
        "spatial": spatial,
        "global_vec": torch.from_numpy(_global_vec(n, rng)),
        "card_mask": card_mask,
        "tile_mask": torch.ones((n, 8, 12), dtype=torch.bool),
        "card_action": card_action,
        "zone_action": torch.randint(0, NUM_ZONES, (n,), generator=g),
        "old_logp": -torch.rand(n, generator=g) * 3.0,
        "advantages": torch.randn(n, generator=g),
        "returns": torch.randn(n, generator=g),
        "returns_short": torch.randn(n, generator=g),
        "returns_long": torch.randn(n, generator=g),
        "has_choice": card_mask[:, 1:].any(dim=-1),
        "win_target": torch.ones(n),
        "win_valid": torch.zeros(n),
        "elixir_target": torch.zeros(n),
        "elixir_valid": torch.zeros(n),
    }


_UPDATE_KW = dict(
    ppo_epochs=1,
    minibatch_size=16,
    clip_eps=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    aux_win_coef=0.0,
    aux_elixir_coef=0.0,
    max_grad_norm=0.5,
    use_legal_masks=True,
    use_aux_heads=False,
)


def _adamw(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.99), eps=1e-5, weight_decay=0.0)


# ---------------------------------------------------------------------------
# 1. BC train/val leak fix
# ---------------------------------------------------------------------------


def _write_bc_npz(path: Path, n: int, episode_id: np.ndarray | None, seed: int) -> None:
    rng = np.random.default_rng(seed)
    sp = rng.random((n, 14, 16, 12), dtype=np.float32)
    sp[:, 13] = 1.0
    payload = {
        "spatial_grid": sp,
        "global_vector": _global_vec(n, rng),
        "action_card_slot": rng.integers(0, 5, size=n).astype(np.int64),
        "action_zone_idx": rng.integers(0, NUM_ZONES, size=n).astype(np.int64),
    }
    if episode_id is not None:
        payload["episode_id"] = episode_id
    np.savez_compressed(path, **payload)


def test_bc_episode_level_split_has_zero_episode_overlap(tmp_path: Path) -> None:
    ep = np.repeat(np.arange(6), 10).astype(np.int64)  # 6 episodes x 10 steps
    _write_bc_npz(tmp_path / "a.npz", 60, ep, seed=1)
    _write_bc_npz(tmp_path / "b.npz", 30, np.repeat(np.arange(3), 10).astype(np.int64), seed=2)

    ds = TrajectoryBCDataset(tmp_path, frame_stack=4)
    assert hasattr(ds, "episode_id") and ds.episode_id.shape[0] == len(ds) == 90
    assert len(np.unique(ds.episode_id)) == 9  # episode ids are globally unique across files

    for seed in range(5):
        train_idx, val_idx = split_train_val_indices(ds.episode_id, val_split=0.25, seed=seed)
        assert train_idx and val_idx
        assert sorted(train_idx + val_idx) == list(range(len(ds)))
        train_eps = set(ds.episode_id[train_idx].tolist())
        val_eps = set(ds.episode_id[val_idx].tolist())
        assert train_eps.isdisjoint(val_eps), "an episode leaked across train/val"


def test_bc_single_episode_falls_back_to_contiguous_temporal_blocks(tmp_path: Path) -> None:
    _write_bc_npz(tmp_path / "solo.npz", 40, None, seed=3)  # no episode ids -> one episode
    ds = TrajectoryBCDataset(tmp_path, frame_stack=4)
    assert len(np.unique(ds.episode_id)) == 1

    train_idx, val_idx = split_train_val_indices(ds.episode_id, val_split=0.25, seed=0)
    assert train_idx and val_idx
    # Contiguous blocks: [0..n_train) for train, a later block for val (no interleaving).
    assert max(train_idx) < min(val_idx)
    assert train_idx == list(range(len(train_idx)))


def test_bc_mirror_twins_never_straddle_split() -> None:
    # Mirror twins share their original's episode id, so grouping by episode keeps them together.
    ep = np.concatenate([np.repeat(np.arange(4), 5)] * 2).astype(np.int64)
    train_idx, val_idx = split_train_val_indices(ep, val_split=0.3, seed=7)
    assert set(ep[train_idx].tolist()).isdisjoint(set(ep[val_idx].tolist()))


# ---------------------------------------------------------------------------
# 3. SPO / dual-clip / masking
# ---------------------------------------------------------------------------


def test_spo_loss_matches_closed_form() -> None:
    ratio = torch.tensor([1.1, 0.7, 1.0])
    adv = torch.tensor([2.0, -1.5, 0.3])
    eps = 0.2
    got = policy_loss_per_sample(ratio, adv, eps, "spo")
    expected = -(ratio * adv - (adv.abs() / (2 * eps)) * (ratio - 1.0) ** 2)
    assert torch.allclose(got, expected)
    assert math.isclose(float(got[0]), -(2.2 - 2.0 / 0.4 * 0.01), rel_tol=1e-6)


@pytest.mark.parametrize("adv_sign", [1.0, -1.0])
def test_spo_objective_peaks_at_trust_region_boundary(adv_sign: float) -> None:
    # d/dr [r*A - |A|/(2 eps) (r-1)^2] = 0  =>  r* = 1 + sign(A) * eps
    eps = 0.2
    r = torch.tensor([1.0 + adv_sign * eps], requires_grad=True)
    loss = policy_loss_per_sample(r, torch.tensor([adv_sign * 3.0]), eps, "spo").sum()
    loss.backward()
    assert r.grad is not None and abs(float(r.grad)) < 1e-5


def test_dual_clip_clip_higher_and_negative_floor() -> None:
    eps = 0.2
    ratio = torch.tensor([2.0, 0.5, 5.0, 1.1])
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    got = policy_loss_per_sample(ratio, adv, eps, "dual_clip", clip_eps_high=0.28, dual_clip_c=3.0)
    # A>0, r=2   -> min(2, 1.28) = 1.28 (clip-higher upper bound 1 + 0.28)
    # A>0, r=0.5 -> min(0.5, 0.8) = 0.5
    # A<0, r=5   -> min(-5, -1.28) = -5 floored at 3*A = -3
    # A<0, r=1.1 -> min(-1.1, -1.1) = -1.1 (above the floor)
    expected = -torch.tensor([1.28, 0.5, -3.0, -1.1])
    assert torch.allclose(got, expected, atol=1e-6)
    # Vanilla PPO clip at r=2, A>0 would cap at 1.2.
    assert math.isclose(float(policy_loss_per_sample(ratio[:1], adv[:1], eps, "clip")), -1.2, rel_tol=1e-6)


def test_unknown_policy_loss_type_raises() -> None:
    with pytest.raises(ValueError):
        policy_loss_per_sample(torch.ones(1), torch.ones(1), 0.2, "bogus")


def test_forced_wait_frames_do_not_contribute_policy_gradient() -> None:
    torch.manual_seed(0)
    model = build_model("sparse_mlp")
    rollout = _synthetic_rollout(16, seed=1, forced_wait=True)
    stats = _ppo_update(model, _adamw(model), rollout, **_UPDATE_KW, target_kl=None)
    assert stats["pg_loss"] == 0.0
    assert stats["entropy"] == 0.0  # card entropy masked; no plays -> no zone entropy
    assert math.isfinite(stats["vf_loss"]) and stats["vf_loss"] > 0.0


def test_spell_lookup_matches_python_reference() -> None:
    gv = torch.from_numpy(_global_vec(6, np.random.default_rng(0)))
    gv[5, 4:8] = -1.0  # empty hand
    slots = torch.tensor([0, 1, 2, 3, 4, 3])
    got = _spell_mask_for_slots(gv, slots).tolist()
    hand = [0, 1, 6, 7]
    ref = [False] + [is_card_spell(hand[s - 1]) for s in (1, 2, 3, 4)] + [False]
    assert got == ref
    assert got[3] and got[4] and not got[1]


# ---------------------------------------------------------------------------
# 4. RAD left-right mirroring
# ---------------------------------------------------------------------------


def test_mirror_batch_horizontal_symmetry() -> None:
    g = torch.Generator().manual_seed(3)
    sp = torch.rand((4, 56, 16, 12), generator=g)
    gv = torch.from_numpy(_global_vec(4, np.random.default_rng(1)))
    cm = torch.rand((4, 5), generator=g) > 0.5
    tm = torch.rand((4, 8, 12), generator=g) > 0.5
    z = torch.tensor([0, 11, 12 * 3 + 2, 95])

    sp_m, gv_m, cm_m, tm_m, z_m = mirror_batch(sp, gv, cm, tm, z)
    assert torch.equal(sp_m, sp.flip(-1))
    assert torch.equal(sp_m[..., 0], sp[..., 11])
    assert torch.equal(tm_m, tm.flip(-1))
    assert torch.equal(cm_m, cm)
    assert z_m.tolist() == [11, 0, 12 * 3 + 9, 84]
    # Princess towers swap (13 <-> 14 ally, 16 <-> 17 enemy); kings and everything else unchanged.
    assert torch.equal(gv_m[:, 13], gv[:, 14]) and torch.equal(gv_m[:, 14], gv[:, 13])
    assert torch.equal(gv_m[:, 16], gv[:, 17]) and torch.equal(gv_m[:, 17], gv[:, 16])
    keep = [i for i in range(20) if i not in (13, 14, 16, 17)]
    assert torch.equal(gv_m[:, keep], gv[:, keep])

    # Involution: mirroring twice is the identity.
    sp2, gv2, _, tm2, z2 = mirror_batch(sp_m, gv_m, cm_m, tm_m, z_m)
    assert torch.equal(sp2, sp) and torch.equal(gv2, gv) and torch.equal(tm2, tm) and torch.equal(z2, z)


def test_mirror_zone_index_and_logits_agree() -> None:
    z = torch.arange(NUM_ZONES)
    zm = mirror_zone_index(z)
    assert torch.equal(zm // TACTICAL_COLS, z // TACTICAL_COLS)
    assert torch.equal(zm % TACTICAL_COLS, TACTICAL_COLS - 1 - z % TACTICAL_COLS)
    logits = torch.randn(3, NUM_ZONES)
    ml = mirror_zone_logits(logits)
    assert torch.equal(ml[:, zm], logits)  # probability at z moves to mirror(z)
    flat_mask = torch.rand(2, NUM_ZONES) > 0.5
    _, _, _, flat_m, _ = mirror_batch(torch.zeros(2, 14, 16, 12), torch.zeros(2, 20), None, flat_mask, None)
    assert torch.equal(flat_m, flat_mask.reshape(2, 8, 12).flip(-1).reshape(2, NUM_ZONES))


def test_ppo_mirror_regulariser_is_active_and_finite() -> None:
    torch.manual_seed(1)
    model = build_model("sparse_mlp")
    stats = _ppo_update(model, _adamw(model), _synthetic_rollout(16, seed=2), **_UPDATE_KW, mirror_coef=0.1)
    assert stats["mirror_loss"] > 0.0 and math.isfinite(stats["mirror_loss"])
    assert math.isfinite(stats["loss"])


def test_finetune_live_exact_2x_mirrored_batches(tmp_path: Path) -> None:
    import ml.finetune_live as fl

    model = build_model("sparse_mlp")
    ckpt = tmp_path / "init.pt"
    torch.save(model.state_dict(), ckpt)
    n = 12
    rng = np.random.default_rng(5)
    sp = rng.random((n, 14, 16, 12), dtype=np.float32)
    sp[:, 13] = 1.0
    gv = _global_vec(n, rng)
    np.savez_compressed(
        tmp_path / "states.npz",
        spatial_grid=sp,
        global_vector=gv,
        legal_card_mask=np.ones((n, 5), dtype=np.uint8),
        legal_tile_mask=np.ones((n, 8, 12), dtype=np.uint8),
        timestamps=np.arange(n, dtype=np.int64) * 500,
        action_card_slot=rng.integers(0, 5, size=n).astype(np.int64),
        action_zone_idx=rng.integers(0, NUM_ZONES, size=n).astype(np.int64),
    )

    seen_batch_sizes: list[int] = []
    real_mirror = fl.mirror_batch

    def _spy(sp_b, gv_b, cm_b, tm_b, z_b):  # type: ignore[no-untyped-def]
        seen_batch_sizes.append(int(sp_b.shape[0]))
        out = real_mirror(sp_b, gv_b, cm_b, tm_b, z_b)
        assert out[4] is not None and torch.equal(out[4], mirror_zone_index(z_b))
        return out

    fl.mirror_batch = _spy  # type: ignore[assignment]
    try:
        summary = fl.finetune_live(
            checkpoint_path=ckpt,
            data_path=tmp_path / "states.npz",
            out_path=tmp_path / "cal.pt",
            variant="sparse_mlp",
            frame_stack=1,
            epochs=1,
            batch_size=6,
            device_name="cpu",
        )
    finally:
        fl.mirror_batch = real_mirror  # type: ignore[assignment]
    assert summary["mode"] == "supervised_bc_plus_kl"
    assert summary["mirror_aug"] is True
    assert summary["samples"] == n
    assert seen_batch_sizes == [6, 6]
    assert math.isfinite(summary["end_loss"])


# ---------------------------------------------------------------------------
# 5. League: live PFSP EMA + episode-boundary swaps, NashPG magnet, L2-Init
# ---------------------------------------------------------------------------


def _league(num_envs: int = 2, seed: int = 0) -> tuple[LeagueManager, torch.nn.Module]:
    model = build_model("sparse_mlp")
    league = LeagueManager("sparse_mlp", frame_stack=1, lr=3e-4, device=torch.device("cpu"), seed=seed, num_envs=num_envs)
    league.add_snapshot(model)
    league.add_snapshot(model)
    return league, model


def test_pfsp_ema_updates_and_hard_weighting() -> None:
    league, _ = _league()
    assert league.snapshot_losses == [0.5, 0.5]
    league.record_result("snap:0", main_win=0.0)  # main lost -> snapshot 0 is harder
    league.record_result("snap:1", main_win=1.0)  # main won  -> snapshot 1 is easier
    assert math.isclose(league.snapshot_losses[0], 0.9 * 0.5 + 0.1 * 1.0)
    assert math.isclose(league.snapshot_losses[1], 0.9 * 0.5 + 0.1 * 0.0)
    ids, probs = league.pfsp_probs()
    p = dict(zip(ids, probs))
    assert p["snap:0"] > p["snap:1"]
    assert math.isclose(LeagueManager.pfsp_weight(0.25), 0.75**2 + 1e-3)
    league.record_result("snap:999", 1.0)  # evicted / unknown ids are ignored safely
    league.record_result("exploiter:1", 0.0)
    assert league.exploiter_losses[1] > 0.5


def test_league_sampling_mix_55_30_15() -> None:
    league, model = _league(seed=123)
    league.refresh_latest(model)
    counts = {"latest": 0, "pfsp": 0, "scripted": 0}
    n = 4000
    for _ in range(n):
        oid = league.sample_opponent_id()
        if oid == "latest":
            counts["latest"] += 1
        elif oid.startswith(("snap:", "exploiter:")):
            counts["pfsp"] += 1
        else:
            assert oid.startswith("scripted:")
            counts["scripted"] += 1
    assert abs(counts["latest"] / n - 0.55) < 0.03
    assert abs(counts["pfsp"] / n - 0.30) < 0.03
    assert abs(counts["scripted"] / n - 0.15) < 0.03


class _FakeVecEnv:
    """Minimal vector env: episodes end on a fixed schedule; records every opponent swap."""

    def __init__(self, num_envs: int, done_schedule: dict[int, set[int]]) -> None:
        self.num_envs = num_envs
        self.done_schedule = done_schedule
        self.t = 0
        self.swaps: list[tuple[int, int | None]] = []
        self._rng = np.random.default_rng(0)

    def obs(self) -> dict[str, np.ndarray]:
        sp = np.zeros((self.num_envs, 14, 16, 12), dtype=np.float32)
        sp[:, 13] = 1.0
        return {
            "spatial_grid": sp,
            "global_vector": _global_vec(self.num_envs, self._rng),
            "legal_card_mask": np.ones((self.num_envs, 5), dtype=np.uint8),
            "legal_tile_mask": np.ones((self.num_envs, 8, 12), dtype=np.uint8),
        }

    def step(self, actions):  # type: ignore[no-untyped-def]
        done_now = self.done_schedule.get(self.t, set())
        self.t += 1
        dones = np.array([i in done_now for i in range(self.num_envs)])
        infos = [{"final_info": {"win": 0.0}} if dones[i] else {} for i in range(self.num_envs)]
        return self.obs(), np.zeros(self.num_envs, dtype=np.float32), dones, np.zeros_like(dones), infos

    def set_opponent(self, opponent, env_idx=None):  # type: ignore[no-untyped-def]
        assert env_idx is not None, "league must never swap every env at once mid-rollout"
        self.swaps.append((self.t, env_idx))


def test_opponents_swap_only_at_episode_boundaries_and_ema_updates_live() -> None:
    league, model = _league(num_envs=2)
    league.refresh_latest(model)
    league.env_opp_id = ["snap:0", "snap:1"]
    schedule = {2: {0}, 5: {1}, 6: {0, 1}}
    env = _FakeVecEnv(2, schedule)
    stack = FrameStackManager(2, frame_stack=1)
    obs = env.obs()
    stack.reset_all(obs["spatial_grid"])

    def on_end(i: int, win: float) -> None:
        league.on_episode_end(i, win, env, seed=i)

    _collect_rollout(
        env, model, stack, obs, rollout_steps=8, gamma=0.99, gae_lambda=0.95, use_legal_masks=True,
        device=torch.device("cpu"), ep_returns_running=np.zeros(2, dtype=np.float32),
        completed_returns=[], completed_wins=[], gamma_short=0.95, gamma_long=0.995, episode_end_fn=on_end,
    )
    # Every swap happened for exactly the env whose episode just ended, at that step.
    expected = sorted((t + 1, i) for t, envs in schedule.items() for i in envs)
    assert sorted(env.swaps) == expected
    assert league.episodes_recorded == 4
    # The first two results were losses vs snap:0 / snap:1, so both EMA loss rates rose above 0.5.
    assert league.snapshot_losses[0] > 0.5 and league.snapshot_losses[1] > 0.5
    assert len(league.env_opp_id) == 2 and all(isinstance(x, str) for x in league.env_opp_id)


def test_nashpg_magnet_kl_and_ema() -> None:
    torch.manual_seed(2)
    model = build_model("sparse_mlp")
    magnet = make_frozen_copy(model)
    rollout = _synthetic_rollout(16, seed=4)

    # Identical policies -> zero KL.
    logits = torch.randn(4, 5)
    zl = torch.randn(4, NUM_ZONES)
    play = torch.ones(4)
    assert float(_policy_kl_terms(logits, zl, logits, zl, play)) == pytest.approx(0.0, abs=1e-6)
    assert float(kl_from_logits(logits, logits + torch.randn(4, 5)).min()) >= 0.0

    stats = _ppo_update(model, _adamw(model), rollout, **_UPDATE_KW, magnet=magnet, magnet_kl_coef=0.5)
    assert "magnet_kl" in stats and math.isfinite(stats["magnet_kl"]) and stats["magnet_kl"] >= 0.0
    assert all(not p.requires_grad for p in magnet.parameters())

    # EMA moves the magnet a fraction tau toward the online policy.
    before = [p.detach().clone() for p in magnet.parameters()]
    ema_update_(magnet, model, tau=0.005)
    for b, m, s in zip(before, magnet.parameters(), model.parameters()):
        assert torch.allclose(m, 0.995 * b + 0.005 * s, atol=1e-6)


def test_l2_init_penalty_and_gradient() -> None:
    model = build_model("sparse_mlp")
    theta0 = snapshot_params(model)
    assert float(l2_init_penalty(model, theta0).detach()) == 0.0
    first = next(model.parameters())
    with torch.no_grad():
        first.add_(0.1)
    pen = l2_init_penalty(model, theta0)
    assert float(pen.detach()) == pytest.approx(0.01 * first.numel(), rel=1e-4)
    model.zero_grad()
    pen.backward()
    assert first.grad is not None
    assert torch.allclose(first.grad, 2.0 * (first.detach() - theta0[0]), atol=1e-6)


# ---------------------------------------------------------------------------
# 2 / 5. Critic warmup, kickstarting schedule, dual-gamma critics
# ---------------------------------------------------------------------------


def test_critic_warmup_updates_only_value_heads() -> None:
    torch.manual_seed(3)
    model = build_model("final")
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    _ppo_update(model, _adamw(model), _synthetic_rollout(16, seed=5), **_UPDATE_KW, critic_only=True)
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed, "critic warmup did not update anything"
    assert all(n.startswith("value_head.") for n in changed), sorted(changed)


def test_warmup_and_kickstart_schedules() -> None:
    assert resolve_critic_warmup_updates(10, 200) == 10
    assert resolve_critic_warmup_updates(10, 30) == 3
    assert resolve_critic_warmup_updates(10, 2) == 1
    assert resolve_critic_warmup_updates(10, 1) == 0
    assert kickstart_coef_at(1, 100) == pytest.approx(0.25)
    assert kickstart_coef_at(21, 100) == pytest.approx(0.125)
    assert kickstart_coef_at(41, 100) == 0.0
    assert kickstart_coef_at(90, 100) == 0.0


def test_kickstart_kl_to_bc_anchor_is_applied() -> None:
    torch.manual_seed(4)
    model = build_model("sparse_mlp")
    anchor = make_frozen_copy(build_model("sparse_mlp"))  # different weights -> positive KL
    stats = _ppo_update(model, _adamw(model), _synthetic_rollout(16, seed=6), **_UPDATE_KW, bc_anchor=anchor, kickstart_coef=0.25)
    assert stats["kickstart_kl"] > 0.0 and math.isfinite(stats["kickstart_kl"])


def test_dual_gamma_gae_and_value_loss_fallback() -> None:
    rew = np.array([[0.0], [0.0], [1.0]], dtype=np.float32)
    val = np.zeros_like(rew)
    done = np.array([[0.0], [0.0], [1.0]], dtype=np.float32)
    adv_s, ret_s = compute_gae(rew, val, done, np.zeros(1, np.float32), gamma=0.95, gae_lambda=1.0)
    adv_l, ret_l = compute_gae(rew, val, done, np.zeros(1, np.float32), gamma=0.995, gae_lambda=1.0)
    assert ret_s[0, 0] == pytest.approx(0.95**2)
    assert ret_l[0, 0] == pytest.approx(0.995**2)
    assert ret_l[0, 0] > ret_s[0, 0]

    returns = torch.tensor([0.5, -1.0])
    scalar_model = build_model("sparse_mlp")
    huber = value_loss(scalar_model, {"value": torch.zeros(2, 1)}, returns, returns, returns)
    assert float(huber) == pytest.approx(float(torch.nn.functional.smooth_l1_loss(torch.zeros(2), returns)))

    frontier = build_model("final")
    out = frontier(torch.zeros(2, 56, 16, 12), torch.from_numpy(_global_vec(2, np.random.default_rng(0))))
    if "value_short_logits" in out:
        ce = value_loss(frontier, out, returns, returns, returns)
        assert math.isfinite(float(ce.detach())) and float(ce.detach()) > 0.0


# ---------------------------------------------------------------------------
# End-to-end smoke run (2 PPO updates, BC warm start -> warmup + kickstart + mirror + SPO)
# ---------------------------------------------------------------------------


def test_fast_end_to_end_two_update_ppo_smoke(tmp_path: Path) -> None:
    init = build_model("final")
    init_ckpt = tmp_path / "bc.pt"
    torch.save(init.state_dict(), init_ckpt)
    cfg = {
        "run_name": "Frontier Smoke",
        "variant": "final",
        "frame_stack": 4,
        "seed": 7,
        "num_envs": 2,
        "rollout_steps": 8,
        "total_steps": 32,
        "ppo_epochs": 2,
        "minibatch_size": 8,
        "policy_loss_type": "spo",
        "kickstart_anneal_frac": 1.0,
        "eval_every_updates": 100,
        "use_league": False,
    }
    summary = train_ppo_league(
        config=cfg,
        out_dir=tmp_path / "out",
        init_ckpt=init_ckpt,
        eval_episodes_override=1,
        device_name="cpu",
        use_wandb=False,
    )
    assert summary["total_updates"] == 2
    assert summary["critic_warmup_updates"] == 1  # auto-scaled down for the tiny budget
    assert summary["policy_loss_type"] == "spo"
    assert Path(summary["final_ckpt"]).is_file()
    assert Path(summary["metrics_csv"]).is_file()
    stats = summary["last_update_stats"]
    assert stats["critic_only"] == 0.0
    for key in ("loss", "pg_loss", "vf_loss", "approx_kl", "mirror_loss", "kickstart_kl", "l2_init"):
        assert math.isfinite(stats[key]), key
    assert stats["mirror_loss"] > 0.0
    reloaded = build_model("final")
    reloaded.load_state_dict(torch.load(summary["final_ckpt"], map_location="cpu", weights_only=True), strict=True)


# ---------------------------------------------------------------------------
# 6. 2025-2026 RL upgrades: SimBaV2 scaler, REPO, Ataraxos belief, SEC, ResFiT
# ---------------------------------------------------------------------------


def test_running_reward_scaler_welford_and_clipping() -> None:
    scaler = RunningRewardScaler(clip=10.0, min_std=1e-3)
    assert scaler.std == 1.0

    # Constant zero batch uses min_std floor safely without NaN.
    z = np.zeros((4, 2), dtype=np.float32)
    out_z = scaler(z)
    assert np.all(out_z == 0.0) and np.all(np.isfinite(out_z))

    # Multi-batch Welford variance matches exact population std.
    scaler2 = RunningRewardScaler(clip=10.0, min_std=1e-3)
    b1 = np.array([-2.0, 0.0, 2.0, 4.0], dtype=np.float32)
    b2 = np.array([-4.0, 1.0, 3.0, 6.0], dtype=np.float32)
    scaler2.update(b1)
    scaler2.update(b2)
    all_r = np.concatenate([b1, b2])
    expected_std = float(np.std(all_r, ddof=0))
    assert scaler2.std == pytest.approx(expected_std, rel=1e-5)

    # Sign is preserved (no mean shift) and extreme values clip to [-10, 10].
    scaled = scaler2.scale(np.array([-1e4, -expected_std, 0.0, expected_std, 1e4], dtype=np.float32))
    assert scaled.dtype == np.float32
    assert scaled[0] == pytest.approx(-10.0)
    assert scaled[1] == pytest.approx(-1.0, rel=1e-5)
    assert scaled[2] == pytest.approx(0.0)
    assert scaled[3] == pytest.approx(1.0, rel=1e-5)
    assert scaled[4] == pytest.approx(10.0)


def test_repo_adjust_advantages_formula_and_ppo_integration() -> None:
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    old_logp = torch.tensor([-0.1, -8.0, -0.1, -20.0])  # -20 clamps to -10
    assert torch.equal(repo_adjust_advantages(adv, old_logp, repo_coef=0.0), adv)

    coef = 0.02
    got = repo_adjust_advantages(adv, old_logp, repo_coef=coef)
    raw = adv - coef * adv.abs() * old_logp.clamp(-10.0, 0.0) / 10.0
    expected = (raw - raw.mean()) / (raw.std(unbiased=False) + 1e-8)
    assert torch.allclose(got, expected, atol=1e-6)
    # Lower-probability action (logp=-8) gets a larger advantage than high-prob action (logp=-0.1).
    assert float(got[1]) > float(got[0])
    assert float(got[3]) > float(got[2])

    torch.manual_seed(11)
    model = build_model("sparse_mlp")
    stats = _ppo_update(model, _adamw(model), _synthetic_rollout(16, seed=11), **_UPDATE_KW, repo_coef=0.02)
    assert math.isfinite(stats["loss"]) and math.isfinite(stats["pg_loss"])


def test_ataraxos_opp_hand_multihot_env_and_belief_loss() -> None:
    from sim.league_env import ClashRoyaleEnv, VectorizedClashEnv

    env = ClashRoyaleEnv(seed=13)
    _, info0 = env.reset(seed=13)
    assert "opp_hand_multihot" in info0
    mh0 = info0["opp_hand_multihot"]
    assert len(mh0) == 8
    assert sum(mh0) == pytest.approx(4.0)
    assert set(mh0).issubset({0.0, 1.0})
    assert env._players is not None
    expected0 = [1.0 if i in env._players[1].hand else 0.0 for i in range(8)]
    assert mh0 == expected0

    _, _, _, _, info1 = env.step({"action_card_slot": 0, "action_zone_xy": [0, 0]})
    assert len(info1["opp_hand_multihot"]) == 8
    assert sum(info1["opp_hand_multihot"]) == pytest.approx(4.0)

    vec = VectorizedClashEnv(num_envs=2, seed=13)
    vec.reset(seed=13)
    cur = vec.current_opp_hand_multihot()
    assert cur.shape == (2, 8) and cur.dtype == np.float32
    assert np.allclose(cur.sum(axis=1), 4.0)
    vec.close()

    # Belief BCE loss runs and updates opp_hand_belief_head on 'final' model.
    torch.manual_seed(14)
    frontier = build_model("final")
    rollout = _synthetic_rollout(16, seed=14)
    opp_hand = torch.zeros((16, 8), dtype=torch.float32)
    opp_hand[:, :4] = 1.0
    rollout["opp_hand"] = opp_hand
    rollout["opp_hand_valid"] = torch.ones(16, dtype=torch.float32)
    before_head = [p.detach().clone() for p in frontier.opp_hand_belief_head.parameters()]  # type: ignore[union-attr]
    kw = dict(_UPDATE_KW, use_aux_heads=True)
    stats = _ppo_update(frontier, _adamw(frontier), rollout, **kw, aux_belief_coef=0.15)
    assert math.isfinite(stats["belief_loss"]) and stats["belief_loss"] > 0.0
    after_head = list(frontier.opp_hand_belief_head.parameters())  # type: ignore[union-attr]
    assert any(not torch.equal(b, a) for b, a in zip(before_head, after_head))

    # Defensively skipped on models without opp_hand_logits (e.g. sparse_mlp).
    mlp = build_model("sparse_mlp")
    stats_mlp = _ppo_update(mlp, _adamw(mlp), rollout, **kw, aux_belief_coef=0.15)
    assert stats_mlp["belief_loss"] == 0.0


def test_sec_td0_bandit_priority_update_and_rollout_hook() -> None:
    league, model = _league(num_envs=2, seed=21)
    assert league.snapshot_adv_ema == [1.0, 1.0]
    assert league.exploiter_adv_ema == [1.0, 1.0]

    # Exact TD(0) update: 0.85 * ema + 0.15 * mean_abs_adv.
    league.update_adv_ema({"snap:0": 3.0, "snap:1": 0.2, "exploiter:0": 2.0, "snap:999": 5.0})
    assert league.snapshot_adv_ema[0] == pytest.approx(0.85 * 1.0 + 0.15 * 3.0)
    assert league.snapshot_adv_ema[1] == pytest.approx(0.85 * 1.0 + 0.15 * 0.2)
    assert league.exploiter_adv_ema[0] == pytest.approx(0.85 * 1.0 + 0.15 * 2.0)

    # Exact SEC priority formula: 0.7 * max(0.05, 1 - wr)^2 + 0.3 * (adv_ema / max_adv_ema).
    assert LeagueManager.sec_priority(0.5, 1.3, 2.0) == pytest.approx(0.7 * 0.25 + 0.3 * (1.3 / 2.0))
    assert LeagueManager.sec_priority(1.0, 1.0, 1.0) == pytest.approx(0.7 * 0.05**2 + 0.3 * 1.0)

    # With equal win rates, higher adv_ema gets strictly higher PFSP probability.
    ids, probs = league.pfsp_probs()
    p = dict(zip(ids, probs))
    assert p["snap:0"] > p["snap:1"]

    # Rollout hook feeds mean |adv| per env_opp_id back into LeagueManager.
    league.env_opp_id = ["snap:0", "snap:1"]
    env = _FakeVecEnv(2, {})
    stack = FrameStackManager(2, frame_stack=1)
    obs = env.obs()
    stack.reset_all(obs["spatial_grid"])
    before_ema = list(league.snapshot_adv_ema)
    _collect_rollout(
        env,
        model,
        stack,
        obs,
        rollout_steps=4,
        gamma=0.99,
        gae_lambda=0.95,
        use_legal_masks=True,
        device=torch.device("cpu"),
        ep_returns_running=np.zeros(2, dtype=np.float32),
        completed_returns=[],
        completed_wins=[],
        reward_scaler=RunningRewardScaler(),
        opp_id_fn=lambda i: league.env_opp_id[i],
        adv_stats_fn=league.update_adv_ema,
    )
    assert league.snapshot_adv_ema != before_ema


@pytest.mark.parametrize("variant", ["final", "sparse_mlp"])
def test_finetune_live_residual_adapter_mode_and_folding(tmp_path: Path, variant: str) -> None:
    import ml.finetune_live as fl

    # CLI flag defaults False for backward compatibility and enables with --residual-adapter.
    args_default = fl.parse_args(["--checkpoint", "a.pt", "--data", "d.npz", "--out", "o.pt"])
    assert args_default.residual_adapter is False
    args_res = fl.parse_args(["--checkpoint", "a.pt", "--data", "d.npz", "--out", "o.pt", "--residual-adapter"])
    assert args_res.residual_adapter is True

    torch.manual_seed(31)
    base_model = build_model(variant).eval()
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    ckpt = tmp_path / f"init_{variant}.pt"
    torch.save(base_state, ckpt)

    # Zero-initialized adapter produces bit-for-bit identical logits before training.
    sp_t = torch.rand((2, 14, 16, 12))
    gv_t = torch.from_numpy(_global_vec(2, np.random.default_rng(31)))
    with torch.no_grad():
        ref_out = base_model(sp_t, gv_t)
    adapted = build_model(variant).eval()
    adapted.load_state_dict(base_state, strict=True)
    adapters = fl.attach_residual_adapters(adapted)
    assert len(adapters) == 2
    trainable_names = [n for n, p in adapted.named_parameters() if p.requires_grad]
    assert trainable_names and all("delta_" in n for n in trainable_names)
    with torch.no_grad():
        ad_out = adapted(sp_t, gv_t)
    assert torch.equal(ad_out["card_logits"], ref_out["card_logits"])
    assert torch.equal(ad_out["zone_logits"], ref_out["zone_logits"])

    # Full finetune_live run with residual_adapter=True folds into a standard checkpoint.
    n = 8
    rng = np.random.default_rng(32)
    sp = rng.random((n, 14, 16, 12), dtype=np.float32)
    sp[:, 13] = 1.0
    gv = _global_vec(n, rng)
    npz_path = tmp_path / f"states_{variant}.npz"
    np.savez_compressed(
        npz_path,
        spatial_grid=sp,
        global_vector=gv,
        legal_card_mask=np.ones((n, 5), dtype=np.uint8),
        legal_tile_mask=np.ones((n, 8, 12), dtype=np.uint8),
        timestamps=np.arange(n, dtype=np.int64) * 500,
        action_card_slot=rng.integers(1, 5, size=n).astype(np.int64),
        action_zone_idx=rng.integers(0, NUM_ZONES, size=n).astype(np.int64),
    )

    out_ckpt = tmp_path / f"cal_{variant}.pt"
    summary = fl.finetune_live(
        checkpoint_path=ckpt,
        data_path=npz_path,
        out_path=out_ckpt,
        variant=variant,
        frame_stack=1,
        epochs=2,
        batch_size=4,
        lr=1e-2,
        device_name="cpu",
        residual_adapter=True,
    )
    assert summary["residual_adapter"] is True
    assert math.isfinite(summary["end_loss"])

    saved_state = torch.load(out_ckpt, map_location="cpu", weights_only=True)
    reloaded = build_model(variant)
    reloaded.load_state_dict(saved_state, strict=True)

    changed = {k for k in base_state if not torch.equal(saved_state[k], base_state[k])}
    assert changed, "residual adapter did not update action head weights"
    allowed_prefixes = ("card_head.2.", "zone_decoder.3.", "zone_head.2.")
    assert all(k.startswith(allowed_prefixes) for k in changed), sorted(changed)


def test_vectorized_env_set_progress_reaches_every_domain_rand_wrapper() -> None:
    from sim.league_domain_rand import DomainRandomizationWrapper
    from sim.league_env import VectorizedClashEnv

    vec = VectorizedClashEnv(num_envs=3, domain_rand=True, seed=0)
    assert all(isinstance(e, DomainRandomizationWrapper) for e in vec.envs)
    for p in (0.2, 0.8):
        vec.set_progress(p)
        assert [e.progress for e in vec.envs] == pytest.approx([p] * 3)
    # Plain envs have no curriculum: forwarding is a no-op, not an error.
    VectorizedClashEnv(num_envs=2, domain_rand=False, seed=0).set_progress(0.5)


def test_load_live_states_honours_explicit_episode_id(tmp_path: Path) -> None:
    from ml.finetune_live import load_live_states

    rng = np.random.default_rng(3)
    for k, (n, eps) in enumerate([(6, [7, 7, 7, 9, 9, 9]), (4, [7, 7, 7, 7])]):
        gv = _global_vec(n, rng)
        gv[:, 1] = np.linspace(0.9, 0.1, n)  # clock only decreases: the heuristic sees no reset
        np.savez_compressed(
            tmp_path / f"part{k}.npz",
            spatial_grid=rng.random((n, 14, 16, 12), dtype=np.float32),
            global_vector=gv,
            timestamps=np.arange(n, dtype=np.int64) * 500,
            episode_id=np.asarray(eps, dtype=np.int64),
        )
    data = load_live_states(tmp_path, frame_stack=1)
    # file 0 -> two matches (0, 1); file 1 reuses raw id 7 but must not merge with file 0's match.
    assert data["episode_id"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
