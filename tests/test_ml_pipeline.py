"""Unit and integration tests for the PS-AI-02 ML & RL pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
LEAGUE_MODEL = REPO / "ml" / "league_model.py"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from audit.verify_submission import SubmissionVerifier
from contracts.frame_validators import Validators
from ml.finetune_live import finetune_live
from ml.league_model import (
    NEG_INF_MASK,
    apply_legal_masks,
    build_model,
    select_action,
)
from ml.train_bc import train_bc
from ml.train_ppo_league import train_ppo_league

SCHEMA_PATH = REPO / "contracts" / "state_schema.json"


def _make_valid_obs(elixir_norm: float = 0.7, hand_ids=(0, 1, 2, 6)) -> dict[str, np.ndarray]:
    spatial = np.zeros((14, 16, 12), dtype=np.float32)
    spatial[0, 10, 4] = 0.8
    spatial[6, 5, 2] = 0.9
    spatial[12, 12:14, 1:3] = 1.0
    spatial[12, 2:4, 1:3] = 1.0
    spatial[13, 8:16, :] = 1.0
    spatial[13, 12:14, 1:3] = 0.0

    gvec = np.zeros(20, dtype=np.float32)
    gvec[0] = elixir_norm
    gvec[1] = 0.25
    gvec[4:8] = list(hand_ids)
    gvec[8:12] = [Validators.CARD_COSTS[int(c)] / 10.0 for c in hand_ids]
    gvec[12] = 4.0
    gvec[13:19] = 1.0
    gvec[19] = 0.2

    card_mask = Validators.expected_card_mask(gvec)
    tile_mask = spatial[13].reshape(8, 2, 12).min(axis=1).astype(np.uint8)
    return {
        "spatial_grid": spatial,
        "global_vector": gvec,
        "legal_card_mask": card_mask,
        "legal_tile_mask": tile_mask,
    }


@pytest.mark.parametrize("variant", ["final", "spatial_cnn", "sparse_mlp"])
def test_build_model_shapes_params_and_frame_adapters(variant: str) -> None:
    model = build_model(variant)
    assert isinstance(model, torch.nn.Module)
    params = SubmissionVerifier.parameter_count(model)
    assert 0 < params < 10_000_000
    assert params < 3_000_000, f"{variant} exceeded compact budget: {params}"

    gvec = torch.zeros((2, 20), dtype=torch.float32)
    gvec[:, 4:8] = torch.tensor([0.0, 1.0, 2.0, 6.0])
    gvec[:, 12] = 3.0

    for channels in (14, 56):
        spatial = torch.zeros((2, channels, 16, 12), dtype=torch.float32)
        out = model(spatial, gvec)
        assert isinstance(out, dict)
        for key in ("card_logits", "zone_logits", "win_logit", "enemy_elixir"):
            assert key in out
        assert out["card_logits"].shape == (2, 5)
        assert out["zone_logits"].shape == (2, 96)
        assert out["win_logit"].shape == (2, 1)
        assert out["enemy_elixir"].shape == (2, 1)
        assert float(out["enemy_elixir"].detach().min()) >= 0.0
        assert float(out["enemy_elixir"].detach().max()) <= 10.0


def test_cpu_p95_latency_under_15ms() -> None:
    contract = SubmissionVerifier.load_contract(SCHEMA_PATH)
    model = build_model("final")
    p95_ms = SubmissionVerifier.benchmark_latency(model, torch, contract)
    assert p95_ms < 15.0, f"CPU p95 latency {p95_ms:.3f} ms exceeded 15 ms budget"


def test_apply_legal_masks_enforces_card_and_spell_rules() -> None:
    card_logits = torch.tensor([[0.0, 10.0, 20.0, 30.0, 40.0]], dtype=torch.float32)
    zone_logits = torch.arange(96, dtype=torch.float32).unsqueeze(0)
    # Give enemy-side tile 0 the highest logit so masking is decisively tested.
    zone_logits[0, 0] = 500.0

    legal_card_mask = torch.tensor([[1, 1, 0, 0, 1]], dtype=torch.uint8)
    legal_tile_mask = torch.zeros((1, 8, 12), dtype=torch.uint8)
    legal_tile_mask[:, 4:, :] = 1  # only ally half (indices 48..95) legal for troops

    # Troop (is_spell=False): illegal cards and enemy tiles must be -1e9.
    mc, mz_troop = apply_legal_masks(
        card_logits,
        zone_logits,
        legal_card_mask=legal_card_mask,
        legal_tile_mask=legal_tile_mask,
        is_spell_mask=torch.tensor([False]),
    )
    assert mc[0, 2].item() <= NEG_INF_MASK * 0.5
    assert mc[0, 3].item() <= NEG_INF_MASK * 0.5
    assert int(torch.argmax(mc, dim=-1).item()) == 4
    assert mz_troop[0, 0].item() <= NEG_INF_MASK * 0.5
    chosen_troop_zone = int(torch.argmax(mz_troop, dim=-1).item())
    assert chosen_troop_zone >= 48

    # Spell (is_spell=True): all 96 tiles remain unmasked, so tile 0 wins.
    _, mz_spell = apply_legal_masks(
        card_logits,
        zone_logits,
        legal_card_mask=legal_card_mask,
        legal_tile_mask=legal_tile_mask,
        is_spell_mask=torch.tensor([True]),
    )
    assert int(torch.argmax(mz_spell, dim=-1).item()) == 0


def test_select_action_matches_state_schema_contract() -> None:
    model = build_model("final").eval()
    obs = _make_valid_obs(elixir_norm=0.5, hand_ids=(0, 1, 2, 6))
    # Giant (slot 3, cost 5) is legal at 5 elixir; test at 3.0 elixir where slot 3 & 4 (cost 5, 4) are illegal.
    obs_low = _make_valid_obs(elixir_norm=0.3, hand_ids=(0, 1, 2, 6))
    for _ in range(15):
        out = select_action(model, obs_low, deterministic=False)
        assert out["action_card_slot"] in (0, 1, 2)
        msg = {
            "schema_version": Validators.SCHEMA_VERSION,
            "timestamp_ms": 1500,
            **out,
        }
        validated = Validators.validate_action_message(msg)
        r, c = validated["action_zone_xy"]
        if validated["action_card_slot"] > 0:
            # Slots 1 and 2 are troops (knight, archers), so tile must be legal.
            assert obs_low["legal_tile_mask"][r, c] == 1

    out_det = model.select_action(obs, deterministic=True)
    msg_det = {"schema_version": Validators.SCHEMA_VERSION, "timestamp_ms": 2000, **out_det}
    Validators.validate_action_message(msg_det)


def test_bc_training_lowers_loss_and_saves_audit_valid_checkpoint(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 32
    base_obs = _make_valid_obs(elixir_norm=0.8, hand_ids=(0, 1, 4, 6))
    spatial = np.repeat(base_obs["spatial_grid"][None], n, axis=0)
    spatial[:, :6] = rng.uniform(0.0, 0.5, size=(n, 6, 16, 12)).astype(np.float32)
    global_vec = np.repeat(base_obs["global_vector"][None], n, axis=0)
    card_mask = np.repeat(base_obs["legal_card_mask"][None], n, axis=0)
    tile_mask = np.repeat(base_obs["legal_tile_mask"][None], n, axis=0)
    card_slot = np.array([1 if i % 2 == 0 else 4 for i in range(n)], dtype=np.int64)
    zone_xy = np.array([[5, 4] if s == 1 else [2, 2] for s in card_slot], dtype=np.int64)
    win_target = np.ones((n,), dtype=np.float32)
    enemy_elixir = np.full((n,), 6.0, dtype=np.float32)

    data_dir = tmp_path / "bc_data"
    data_dir.mkdir()
    np.savez_compressed(
        data_dir / "traj_001.npz",
        spatial_grid=spatial,
        global_vector=global_vec,
        legal_card_mask=card_mask,
        legal_tile_mask=tile_mask,
        action_card_slot=card_slot,
        action_zone_xy=zone_xy,
        win_target=win_target,
        enemy_elixir_target=enemy_elixir,
    )
    (data_dir / "class_weights.json").write_text(
        json.dumps({"card_class_weights": [0.5, 1.2, 1.2, 1.2, 1.2]}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "bc_out"
    cfg = {
        "variant": "final",
        "frame_stack": 4,
        "epochs": 6,
        "batch_size": 16,
        "lr": 3e-3,
        "val_split": 0.0,
        "seed": 11,
    }
    summary = train_bc(cfg, data_path=data_dir, out_dir=out_dir, device_name="cpu", use_wandb=False)
    assert summary["end_loss"] < summary["start_loss"]
    best_ckpt = Path(summary["best_ckpt"])
    assert best_ckpt.is_file()
    assert Path(summary["metrics_csv"]).is_file()

    # Verify audit loader loads the saved checkpoint strictly.
    loaded, _ = SubmissionVerifier.load_model(REPO, best_ckpt, torch, torch.nn, LEAGUE_MODEL)
    assert SubmissionVerifier.parameter_count(loaded) < 10_000_000


def test_ppo_league_smoke_and_audit_csv(tmp_path: Path) -> None:
    out_dir = tmp_path / "ppo_out"
    audit_logs = tmp_path / "audit_logs"
    cfg = {
        "run_name": "Ablation 4",
        "variant": "final",
        "frame_stack": 4,
        "seed": 19,
        "num_envs": 2,
        "rollout_steps": 16,
        "total_steps": 96,
        "ppo_epochs": 2,
        "minibatch_size": 16,
        "lr": 3e-4,
        "use_legal_masks": True,
        "use_domain_rand": True,
        "use_aux_heads": True,
        "use_league": True,
        "stage1_steps": 32,
        "stage2_steps": 64,
        "league_snapshot_interval": 1,
        "league_exploiter_interval": 1,
        "eval_every_updates": 2,
        "eval_episodes": 2,
    }
    summary = train_ppo_league(
        config=cfg,
        out_dir=out_dir,
        audit_logs_dir=audit_logs,
        device_name="cpu",
        use_wandb=False,
    )
    assert Path(summary["final_ckpt"]).is_file()
    assert Path(summary["metrics_csv"]).is_file()
    assert summary["final_stage"] == 3
    assert summary["audit_csv"] is not None
    assert Path(summary["audit_csv"]).is_file()

    table, _source, _failures = SubmissionVerifier.load_wandb(audit_logs)
    assert "Ablation 4" in table
    assert "win_rate" in table["Ablation 4"]
    assert "mean_return" in table["Ablation 4"]
    assert table["Ablation 4"]["episodes"] == "2"

    loaded, _ = SubmissionVerifier.load_model(REPO, Path(summary["final_ckpt"]), torch, torch.nn, LEAGUE_MODEL)
    assert SubmissionVerifier.parameter_count(loaded) < 10_000_000


def test_finetune_live_on_state_extractor_npz(tmp_path: Path) -> None:
    model = build_model("final")
    init_ckpt = tmp_path / "init.pt"
    torch.save(model.state_dict(), init_ckpt)

    # Exact format emitted by vision/state_extractor.py save().
    n = 20
    base_obs = _make_valid_obs(elixir_norm=0.6, hand_ids=(0, 1, 4, 6))
    sp = np.repeat(base_obs["spatial_grid"][None], n, axis=0)
    gv = np.repeat(base_obs["global_vector"][None], n, axis=0)
    gv[:, 1] = np.linspace(0.05, 0.35, n, dtype=np.float32)
    cm = np.repeat(base_obs["legal_card_mask"][None], n, axis=0)
    tm = np.repeat(base_obs["legal_tile_mask"][None], n, axis=0)
    ts = np.arange(n, dtype=np.int64) * 500

    live_npz = tmp_path / "states.npz"
    np.savez_compressed(
        live_npz,
        spatial_grid=sp,
        global_vector=gv,
        legal_card_mask=cm,
        legal_tile_mask=tm,
        timestamps=ts,
    )

    out_ckpt = tmp_path / "calibrated.pt"
    summary = finetune_live(
        checkpoint_path=init_ckpt,
        data_path=live_npz,
        out_path=out_ckpt,
        epochs=3,
        batch_size=10,
        lr=1e-4,
        device_name="cpu",
    )
    assert out_ckpt.is_file()
    assert summary["mode"] == "self_distillation_calibration"
    assert summary["samples"] == n
    loaded, _ = SubmissionVerifier.load_model(REPO, out_ckpt, torch, torch.nn, LEAGUE_MODEL)
    assert SubmissionVerifier.parameter_count(loaded) < 10_000_000


def test_audit_scan_clean_and_smoke_train_reduces_loss(tmp_path: Path) -> None:
    hits = SubmissionVerifier.scan(REPO)
    assert hits == [], f"SubmissionVerifier.scan reported violations: {hits}"

    contract = SubmissionVerifier.load_contract(SCHEMA_PATH)
    blank = build_model()
    start, end, steps = SubmissionVerifier.smoke_train(
        blank, torch, torch.nn.functional, contract, seconds=1.0
    )
    assert steps >= 1
    assert end < start, f"smoke_train did not reduce loss: start={start} end={end}"

    expected_configs = (
        "ablation_1_sparse_mlp.yaml",
        "ablation_2_masked_cnn.yaml",
        "ablation_3_domain_rand.yaml",
        "ablation_4_league_final.yaml",
        "ablation_bc_default.yaml",
        "ablation_reward_defense.yaml",
        "ablation_reward_balanced.yaml",
    )
    for cfg_name in expected_configs:
        cfg_path = REPO / "ml" / "configs" / cfg_name
        assert cfg_path.is_file(), f"Missing config {cfg_path}"
        parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and parsed
        assert SubmissionVerifier._scan_config(REPO, cfg_path) == []
