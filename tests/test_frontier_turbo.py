"""Unit tests for the Frontier Turbo math upgrades (CISPO, IMMD, OOMD, PACT) and multi-worker sim."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from audit.verify_submission import SubmissionVerifier
from ml.league_model import build_model
from ml.train_ppo_league import (
    apply_oomd_,
    policy_loss_per_sample,
    train_ppo_league,
)


def test_cispo_preserves_advantage_sign_above_clip_bound() -> None:
    """CISPO gradient w.r.t. ratio stays negative (increasing prob) for A > 0 even when r > 1 + eps_high."""
    ratio = torch.tensor([1.5], requires_grad=True)
    adv = torch.tensor([2.0])
    loss = policy_loss_per_sample(ratio, adv, clip_eps=0.2, loss_type="cispo", clip_eps_high=0.28)
    loss.backward()
    assert ratio.grad is not None
    assert float(ratio.grad.item()) < 0.0  # gradient descent increases ratio for positive advantage


def test_oomd_computes_optimistic_gradient() -> None:
    """apply_oomd_ updates grad to g_t + c * (g_t - g_{t-1}) and stores g_t."""
    lin = torch.nn.Linear(2, 1, bias=False)
    state: list[torch.Tensor | None] = []

    lin.weight.grad = torch.tensor([[1.0, 2.0]])
    apply_oomd_(lin, state, oomd_coef=1.0)
    assert torch.allclose(lin.weight.grad, torch.tensor([[1.0, 2.0]]))

    lin.weight.grad = torch.tensor([[3.0, 1.0]])
    apply_oomd_(lin, state, oomd_coef=1.0)
    # 2 * g_t - g_{t-1} = [2*3 - 1, 2*1 - 2] = [5.0, 0.0]
    assert torch.allclose(lin.weight.grad, torch.tensor([[5.0, 0.0]]))


def test_turbo_mini_training_and_strict_checkpoint_reload(tmp_path: Path) -> None:
    """End-to-end mini PPO run with CISPO + IMMD + OOMD + PACT + 2 workers saves a strict ClashRoyaleNet."""
    cfg = {
        "run_name": "turbo_smoke",
        "variant": "final",
        "num_envs": 2,
        "num_workers": 2,
        "rollout_steps": 16,
        "total_steps": 64,
        "ppo_epochs": 2,
        "minibatch_size": 16,
        "eval_episodes": 1,
        "eval_every_updates": 1,
        "stage1_steps": 16,
        "stage2_steps": 32,
        "use_league": True,
        "use_domain_rand": True,
        "policy_loss_type": "cispo",
        "clip_eps_high": 0.28,
        "magnet_mode": "immd",
        "magnet_reset_interval": 1,
        "oomd_coef": 0.5,
        "use_prefix_adv": True,
        "use_compile": False,
        "seed": 7,
    }
    summary = train_ppo_league(cfg, out_dir=tmp_path / "run", device_name="cpu", use_wandb=False)
    best_pt = Path(summary["best_ckpt"])
    assert best_pt.is_file()
    net = build_model("final")
    net.load_state_dict(torch.load(best_pt, map_location="cpu", weights_only=True), strict=True)


def test_submission_ast_scan_zero_hits() -> None:
    """New math upgrades in ml/ must pass audit/verify_submission.py AST scan cleanly."""
    repo = Path(__file__).resolve().parents[1]
    assert SubmissionVerifier.scan(repo) == []


def test_fast_c_sim_matches_python_deployed_unit_targeting(monkeypatch, tmp_path):
    """Regression: C/native sub-stepper must target deployed units (deploy_ticks == 0), matching Python."""
    import shutil
    import subprocess

    import sim.fast_sim as fast_sim_mod
    import sim.league_env as league_env_mod
    from sim.league_env import CARD_SPECS, ClashRoyaleEnv, _Unit

    # Prefer compiling sim/fast_c_sim.c directly when a C compiler is available (e.g. Ubuntu CI)
    # so the C deploy_ticks check itself is exercised; otherwise use the pre-built native library.
    c_src = Path(__file__).resolve().parents[1] / "sim" / "fast_c_sim.c"
    cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    native_lib = None
    if cc and c_src.is_file():
        out_lib = tmp_path / f"_test_fast_c_sim{fast_sim_mod._LIB_EXT}"
        res = subprocess.run(
            [cc, "-O2", "-shared", "-fPIC", str(c_src), "-lm", "-o", str(out_lib)],
            capture_output=True,
            check=False,
        )
        if res.returncode == 0 and out_lib.is_file():
            monkeypatch.setattr(fast_sim_mod, "LIB_PATH", out_lib)
            monkeypatch.setattr(fast_sim_mod, "_LIB", None)
            monkeypatch.setattr(fast_sim_mod, "_LOADED", False)
            native_lib = fast_sim_mod.load_fast_sim()

    if native_lib is None:
        native_lib = fast_sim_mod.load_fast_sim()
    if native_lib is None:
        pytest.skip("no C compiler or pre-built native sim library available")

    def _run_pair(use_native: bool) -> tuple[float, float, int, bool]:
        env = ClashRoyaleEnv(seed=7)
        env.reset(seed=7)
        u1 = _Unit(uid=1, side=0, spec=CARD_SPECS[0], y=9.0, x=2.5)
        u2 = _Unit(uid=2, side=1, spec=CARD_SPECS[0], y=8.5, x=2.5)
        u1.deploy_ticks = 0
        u2.deploy_ticks = 0
        env._units = [u1, u2]
        used_native = [False]
        if not use_native:
            monkeypatch.setattr(league_env_mod, "run_substeps_fast", lambda *a, **k: False)
        else:
            monkeypatch.setattr(fast_sim_mod, "_LIB", native_lib)
            monkeypatch.setattr(fast_sim_mod, "_LOADED", True)
            real_fn = fast_sim_mod.run_substeps_fast

            def _tracked(*a, **k):
                ok = real_fn(*a, **k)
                used_native[0] = bool(ok)
                return ok

            monkeypatch.setattr(league_env_mod, "run_substeps_fast", _tracked)
        env.step({"action_card_slot": 0, "action_zone_xy": [5, 5]})
        by_uid = {u.uid: u for u in env._units}
        return by_uid[1].hp, by_uid[2].hp, by_uid[1].target_uid, used_native[0]

    py_hp1, py_hp2, py_tgt, py_native = _run_pair(use_native=False)
    c_hp1, c_hp2, c_tgt, c_native = _run_pair(use_native=True)
    assert py_native is False
    assert c_native is True
    assert py_tgt == 2 and c_tgt == 2
    assert py_hp1 == pytest.approx(c_hp1, abs=1e-3)
    assert py_hp2 == pytest.approx(c_hp2, abs=1e-3)
    assert py_hp2 < CARD_SPECS[0].hp


def test_rust_vec_env_rejects_league_config(tmp_path):
    """Config guard: use_rust_vec_env=True cannot be combined with use_league=True."""
    from ml.train_ppo_league import train_ppo_league

    cfg = {
        "run_name": "invalid_rust_league",
        "use_rust_vec_env": True,
        "use_league": True,
        "num_envs": 2,
        "rollout_steps": 4,
        "total_steps": 8,
    }
    with pytest.raises(ValueError, match="use_rust_vec_env"):
        train_ppo_league(cfg, out_dir=tmp_path, device_name="cpu", use_wandb=False)
