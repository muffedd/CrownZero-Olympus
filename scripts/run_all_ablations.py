"""End-to-end reproducible ablation, training, release freeze, and audit runner.

Pipeline stages:
  1. Evaluate Random and Scripted (BridgeSpamBot / PassiveBot) baselines inside
     sim.league_env.ClashRoyaleEnv and write audit/logs/random.csv and
     audit/logs/scripted.csv.
  2. Roll out synthetic teacher episodes, run data.augment for 2x left-right
     mirroring + class_weights.json, and run ml/train_bc.py warm-start.
  3. Run all 4 ablation configs via ml/train_ppo_league.py (Ablation 1 Sparse MLP,
     Ablation 2 Masked CNN, Ablation 3 Domain Rand, Ablation 4 League Final)
     plus Final Checkpoint evaluation, writing W&B-format CSVs to audit/logs/.
  4. Export real curves to ui/dashboard/public/learning/metrics.json with
     "is_real_run": true.
  5. Call scripts/freeze_release.py to freeze stable_release/v4-frozen/model.pt
     and invoke audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt --model ml/league_model.py --logs audit/logs.

Usage:
    python scripts/run_all_ablations.py --fast --force-freeze
    python scripts/run_all_ablations.py --full --force-freeze
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.frame_validators import Validators  # noqa: E402
from sim.league_domain_rand import DomainRandomizationWrapper  # noqa: E402
from sim.league_env import ClashRoyaleEnv  # noqa: E402
from sim.league_opponents import (  # noqa: E402
    BridgeSpamBot,
    HeavyBeatdownBot,
    PassiveBot,
    RandomBot,
)

FRAME_STACK = int(Validators.SCHEMA.get("frame_stack", 4))
SPELL_BY_CARD_ID = {c["id"]: bool(c["is_spell"]) for c in Validators.DECK}
CSV_HEADER = ["name", "step", "loss", "reward", "win_rate", "mean_return", "episodes"]


@dataclass(frozen=True)
class RunBudget:
    mode: str
    baseline_episodes: int
    teacher_episodes: int
    max_steps_per_ep: int
    bc_epochs: int
    bc_batch_size: int
    ppo_fast_overrides: dict[str, Any] | None
    final_eval_episodes: int


FAST_BUDGET = RunBudget(
    mode="fast",
    baseline_episodes=4,
    teacher_episodes=4,
    max_steps_per_ep=160,
    bc_epochs=4,
    bc_batch_size=32,
    ppo_fast_overrides={
        "num_envs": 2,
        "rollout_steps": 32,
        "total_steps": 256,
        "ppo_epochs": 2,
        "minibatch_size": 32,
        "stage1_steps": 64,
        "stage2_steps": 128,
        "league_snapshot_interval": 2,
        "league_exploiter_interval": 2,
        "eval_every_updates": 2,
        "eval_episodes": 2,
    },
    final_eval_episodes=6,
)

FULL_BUDGET = RunBudget(
    mode="full",
    baseline_episodes=20,
    teacher_episodes=30,
    max_steps_per_ep=480,
    bc_epochs=20,
    bc_batch_size=64,
    ppo_fast_overrides=None,
    final_eval_episodes=24,
)


@dataclass(frozen=True)
class AblationSpec:
    index: int
    run_name: str
    csv_filename: str
    config_filename: str
    slug: str
    label: str
    accepts_bc_init: bool


ABLATIONS: tuple[AblationSpec, ...] = (
    AblationSpec(
        index=1,
        run_name="Ablation 1",
        csv_filename="ablation_1.csv",
        config_filename="ablation_1_sparse_mlp.yaml",
        slug="ablation_1_sparse_mlp",
        label="Ablation 1 (Sparse MLP)",
        accepts_bc_init=False,
    ),
    AblationSpec(
        index=2,
        run_name="Ablation 2",
        csv_filename="ablation_2.csv",
        config_filename="ablation_2_masked_cnn.yaml",
        slug="ablation_2_masked_cnn",
        label="Ablation 2 (Masked CNN)",
        accepts_bc_init=False,
    ),
    AblationSpec(
        index=3,
        run_name="Ablation 3",
        csv_filename="ablation_3.csv",
        config_filename="ablation_3_domain_rand.yaml",
        slug="ablation_3_domain_rand",
        label="Ablation 3 (Domain Rand)",
        accepts_bc_init=True,
    ),
    AblationSpec(
        index=4,
        run_name="Ablation 4",
        csv_filename="ablation_4.csv",
        config_filename="ablation_4_league_final.yaml",
        slug="ablation_4_league_final",
        label="Ablation 4 (League Final)",
        accepts_bc_init=True,
    ),
)


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (torch) is required to run scripts/run_all_ablations.py"
        ) from exc
    return torch


def _make_bot(name: str, seed: int):
    if name == "passive":
        return PassiveBot()
    if name == "bridge_spam":
        return BridgeSpamBot()
    if name == "heavy_beatdown":
        return HeavyBeatdownBot()
    if name == "random":
        return RandomBot(seed=seed)
    raise ValueError(f"unknown bot name: {name}")


def _infer_win(info: dict[str, Any], global_vector: np.ndarray) -> float:
    if "win" in info:
        w = info["win"]
        if isinstance(w, (bool, np.bool_)):
            return 1.0 if bool(w) else 0.0
        if isinstance(w, (int, float, np.number)):
            return float(np.clip(float(w), 0.0, 1.0))

    ally_towers = global_vector[13:16]
    enemy_towers = global_vector[16:19]
    ally_crowns = 3 if enemy_towers[2] <= 1e-4 else int(np.sum(enemy_towers <= 1e-4))
    enemy_crowns = 3 if ally_towers[2] <= 1e-4 else int(np.sum(ally_towers <= 1e-4))
    if ally_crowns > enemy_crowns:
        return 1.0
    if enemy_crowns > ally_crowns:
        return 0.0
    ally_hp = float(np.sum(ally_towers))
    enemy_hp = float(np.sum(enemy_towers))
    if ally_hp > enemy_hp + 1e-4:
        return 1.0
    if enemy_hp > ally_hp + 1e-4:
        return 0.0
    return 0.5


def _write_wandb_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_HEADER)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "name": row["name"],
                    "step": int(row["step"]),
                    "loss": f"{float(row['loss']):.6f}",
                    "reward": f"{float(row['reward']):.6f}",
                    "win_rate": f"{float(row['win_rate']):.4f}",
                    "mean_return": f"{float(row['mean_return']):.4f}",
                    "episodes": int(row["episodes"]),
                }
            )


def _read_ppo_metrics_csv(path: Path, run_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, raw in enumerate(reader, start=1):
            rows.append(
                {
                    "name": run_name,
                    "step": int(float(raw.get("step", idx))),
                    "loss": float(raw.get("loss", 0.0)),
                    "reward": float(raw.get("reward", 0.0)),
                    "win_rate": float(raw.get("win_rate", 0.0)),
                    "mean_return": float(raw.get("mean_return", raw.get("reward", 0.0))),
                    "episodes": int(float(raw.get("episodes", idx))),
                }
            )
    if not rows:
        raise RuntimeError(f"no metric rows found in {path}")
    return rows


def evaluate_scripted_baseline(
    run_name: str,
    agent_kind: str,
    budget: RunBudget,
    seed: int,
) -> list[dict[str, Any]]:
    opponents = ("passive", "bridge_spam", "heavy_beatdown", "random")
    rows: list[dict[str, Any]] = []
    wins: list[float] = []
    returns: list[float] = []
    total_steps = 0

    for ep in range(budget.baseline_episodes):
        ep_seed = seed + ep * 37
        opp = _make_bot(opponents[ep % len(opponents)], ep_seed + 5)
        env = ClashRoyaleEnv(opponent=opp, seed=ep_seed)
        if agent_kind == "random":
            agent = RandomBot(seed=ep_seed + 11)
        else:
            agent = BridgeSpamBot() if ep % 2 == 0 else PassiveBot()

        obs, info = env.reset(seed=ep_seed)
        terminated = False
        truncated = False
        ep_ret = 0.0
        steps = 0
        last_global = np.asarray(obs["global_vector"], dtype=np.float32)

        while not (terminated or truncated) and steps < budget.max_steps_per_ep:
            last_global = np.asarray(obs["global_vector"], dtype=np.float32)
            act = agent.act({"spatial_grid": obs["spatial_grid"], "global_vector": last_global})
            obs, reward, terminated, truncated, info = env.step(act)
            ep_ret += float(reward)
            steps += 1
            total_steps += 1

        env.close()
        win_val = _infer_win(info, last_global)
        wins.append(win_val)
        returns.append(ep_ret)
        rows.append(
            {
                "name": run_name,
                "step": total_steps,
                "loss": 0.0,
                "reward": ep_ret,
                "win_rate": float(np.mean(wins)),
                "mean_return": float(np.mean(returns)),
                "episodes": ep + 1,
            }
        )
    return rows


def generate_teacher_dataset(
    raw_npz: Path,
    budget: RunBudget,
    seed: int,
) -> dict[str, int]:
    """Generate canonical teacher trajectories for BC warm-start."""
    opponents = ("passive", "bridge_spam", "heavy_beatdown", "random")
    teachers = ("bridge_spam", "heavy_beatdown", "passive")

    spatial_list: list[np.ndarray] = []
    global_list: list[np.ndarray] = []
    card_act_list: list[int] = []
    zone_xy_list: list[list[int]] = []
    zone_idx_list: list[int] = []
    card_mask_list: list[np.ndarray] = []
    tile_mask_list: list[np.ndarray] = []
    episode_id_list: list[int] = []
    win_list: list[float] = []
    enemy_elixir_list: list[float] = []

    width = Validators.TILE_MASK_SHAPE[1]

    for ep in range(budget.teacher_episodes):
        ep_seed = seed + 1000 + ep * 53
        teacher = _make_bot(teachers[ep % len(teachers)], ep_seed + 7)
        opp = _make_bot(opponents[ep % len(opponents)], ep_seed + 13)
        env = ClashRoyaleEnv(opponent=opp, seed=ep_seed)

        obs, info = env.reset(seed=ep_seed)
        ep_start = len(card_act_list)
        terminated = False
        truncated = False
        steps = 0
        last_global = np.asarray(obs["global_vector"], dtype=np.float32)

        while not (terminated or truncated) and steps < budget.max_steps_per_ep:
            spatial = np.asarray(obs["spatial_grid"], dtype=np.float32)
            gvec = np.asarray(obs["global_vector"], dtype=np.float32)
            last_global = gvec
            act = teacher.act({"spatial_grid": spatial, "global_vector": gvec})
            slot = int(act["action_card_slot"])
            r, c = int(act["action_zone_xy"][0]), int(act["action_zone_xy"][1])

            spatial_list.append(spatial.copy())
            global_list.append(gvec.copy())
            card_act_list.append(slot)
            zone_xy_list.append([r, c])
            zone_idx_list.append(r * width + c)
            card_mask_list.append(np.asarray(obs["legal_card_mask"], dtype=np.uint8).copy())
            tile_mask_list.append(np.asarray(obs["legal_tile_mask"], dtype=np.uint8).copy())
            episode_id_list.append(ep)
            enemy_elixir_list.append(float(np.clip(info.get("enemy_elixir", gvec[0] * 10.0), 0.0, 10.0)))

            obs, _reward, terminated, truncated, info = env.step(act)
            steps += 1

        env.close()
        ep_win = _infer_win(info, last_global)
        win_list.extend([ep_win] * (len(card_act_list) - ep_start))

    raw_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        raw_npz,
        spatial_grid=np.asarray(spatial_list, dtype=np.float32),
        global_vector=np.asarray(global_list, dtype=np.float32),
        action_card_slot=np.asarray(card_act_list, dtype=np.int64),
        action_zone_xy=np.asarray(zone_xy_list, dtype=np.int64),
        action_zone_idx=np.asarray(zone_idx_list, dtype=np.int64),
        legal_card_mask=np.asarray(card_mask_list, dtype=np.uint8),
        legal_tile_mask=np.asarray(tile_mask_list, dtype=np.uint8),
        episode_id=np.asarray(episode_id_list, dtype=np.int64),
        win_target=np.asarray(win_list, dtype=np.float32),
        enemy_elixir=np.asarray(enemy_elixir_list, dtype=np.float32),
    )
    return {"episodes": budget.teacher_episodes, "samples": len(card_act_list)}


def run_data_augment(
    raw_npz: Path,
    aug_npz: Path,
    weights_json: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Run data.augment CLI for 2x left-right mirroring + class_weights.json."""
    aug_npz.parent.mkdir(parents=True, exist_ok=True)
    weights_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "data.augment",
        "--input",
        str(raw_npz),
        "--output",
        str(aug_npz),
        "--weights-out",
        str(weights_json),
    ]
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(
            f"data.augment failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    with np.load(aug_npz) as data:
        n_out = int(len(data["action_card_slot"]))
    return {"output_samples": n_out, "weights_json": str(weights_json)}


def run_bc_warmstart(
    aug_npz: Path,
    weights_json: Path,
    out_dir: Path,
    repo_root: Path,
    budget: RunBudget,
    seed: int,
) -> Path:
    """Invoke ml/train_bc.py on the 2x augmented dataset and return best_bc.pt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bc_cfg = repo_root / "ml" / "configs" / "ablation_bc_default.yaml"
    if not bc_cfg.is_file():
        raise FileNotFoundError(f"missing BC config: {bc_cfg}")

    cmd = [
        sys.executable,
        str(repo_root / "ml" / "train_bc.py"),
        "--config",
        str(bc_cfg),
        "--data",
        str(aug_npz),
        "--out",
        str(out_dir),
        "--class-weights",
        str(weights_json),
        "--epochs",
        str(budget.bc_epochs),
        "--batch-size",
        str(budget.bc_batch_size),
        "--seed",
        str(seed),
        "--no-wandb",
    ]
    if budget.mode == "fast":
        cmd.extend(["--device", "cpu"])

    bc_timeout = 600 if budget.mode == "fast" else 7200
    proc = subprocess.run(cmd, cwd=repo_root, check=False, timeout=bc_timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"ml/train_bc.py failed with exit code {proc.returncode}")

    best_ckpt = out_dir / "best_bc.pt"
    latest_ckpt = out_dir / "latest_bc.pt"
    if best_ckpt.is_file():
        return best_ckpt
    if latest_ckpt.is_file():
        return latest_ckpt
    raise FileNotFoundError(f"ml/train_bc.py produced no .pt checkpoint in {out_dir}")


def _prepare_ablation_config(
    spec: AblationSpec,
    repo_root: Path,
    work_dir: Path,
    budget: RunBudget,
) -> tuple[Path, Path]:
    """Return (canonical_config_path, runtime_config_path)."""
    canonical_cfg = repo_root / "ml" / "configs" / spec.config_filename
    if not canonical_cfg.is_file():
        raise FileNotFoundError(f"missing canonical ablation config: {canonical_cfg}")

    if budget.ppo_fast_overrides is None:
        return canonical_cfg, canonical_cfg

    cfg = yaml.safe_load(canonical_cfg.read_text(encoding="utf-8"))
    cfg.update(budget.ppo_fast_overrides)
    override_dir = work_dir / "configs_fast"
    override_dir.mkdir(parents=True, exist_ok=True)
    runtime_cfg = override_dir / spec.config_filename
    runtime_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return canonical_cfg, runtime_cfg


def run_ablation_ppo(
    spec: AblationSpec,
    runtime_cfg: Path,
    bc_ckpt: Path | None,
    work_dir: Path,
    repo_root: Path,
    budget: RunBudget,
    seed: int,
) -> tuple[Path, list[dict[str, Any]]]:
    """Run one ablation config through ml/train_ppo_league.py."""
    out_dir = work_dir / spec.slug
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(repo_root / "ml" / "train_ppo_league.py"),
        "--config",
        str(runtime_cfg),
        "--out",
        str(out_dir),
        "--seed",
        str(seed + spec.index * 17),
        "--no-wandb",
    ]
    if spec.accepts_bc_init and bc_ckpt is not None and bc_ckpt.is_file():
        cmd.extend(["--init-ckpt", str(bc_ckpt)])
    if budget.mode == "fast":
        cmd.extend(["--device", "cpu"])

    ppo_timeout = 900 if budget.mode == "fast" else 43200
    proc = subprocess.run(cmd, cwd=repo_root, check=False, timeout=ppo_timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ml/train_ppo_league.py failed for {spec.run_name} (rc={proc.returncode})"
        )

    metrics_csv = out_dir / "metrics.csv"
    rows = _read_ppo_metrics_csv(metrics_csv, spec.run_name)

    best_pt = out_dir / "best.pt"
    final_pt = out_dir / "final.pt"
    chosen_ckpt = best_pt if best_pt.is_file() else final_pt
    if not chosen_ckpt.is_file():
        raise FileNotFoundError(f"no .pt checkpoint produced for {spec.run_name} in {out_dir}")
    return chosen_ckpt, rows


def _load_canonical_model(repo_root: Path, checkpoint: Path):
    torch = _import_torch()
    model_path = repo_root / "ml" / "league_model.py"
    mod_name = f"clash_ai_eval_model_{model_path.stat().st_mtime_ns}_{id(model_path)}"
    spec = importlib.util.spec_from_file_location(mod_name, model_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {model_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    model = module.build_model()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.cpu()
    model.eval()
    return model, torch


def evaluate_final_checkpoint(
    checkpoint: Path,
    repo_root: Path,
    budget: RunBudget,
    seed: int,
    final_loss: float,
    domain_rand: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate the final checkpoint deterministically on clean simulator matches.

    Every ablation sees the identical episode seeds and opponent schedule, with no
    observation noise or action delay, so the comparison between ablations is fair.
    Pass ``domain_rand=True`` only for a separate robustness study.

    Actions come from ``model.select_action``, which decodes zone logits conditioned on the
    chosen card slot (FiLM card conditioning) and applies the legal card/tile masks. Calling
    ``model(sp, gv)`` with ``card_choice=None`` instead would feed a soft card mixture to the
    zone decoder and evaluate a different policy than the one PPO trained.
    """
    model, torch = _load_canonical_model(repo_root, checkpoint)
    opponents = ("passive", "bridge_spam", "heavy_beatdown", "random")
    rows: list[dict[str, Any]] = []
    wins: list[float] = []
    returns: list[float] = []
    total_steps = 0
    recurrent = bool(getattr(model, "use_gru", False))

    with torch.inference_mode():
        for ep in range(budget.final_eval_episodes):
            ep_seed = seed + 7777 + ep * 41
            opp = _make_bot(opponents[ep % len(opponents)], ep_seed + 3)
            base_env = ClashRoyaleEnv(opponent=opp, seed=ep_seed)
            env = DomainRandomizationWrapper(base_env, seed=ep_seed) if domain_rand else base_env
            if hasattr(model, "reset_hidden"):
                model.reset_hidden()

            obs, info = env.reset(seed=ep_seed)
            frame_buf: deque[np.ndarray] = deque(
                [obs["spatial_grid"].copy() for _ in range(FRAME_STACK)], maxlen=FRAME_STACK
            )
            terminated = False
            truncated = False
            ep_ret = 0.0
            steps = 0
            last_global = np.asarray(obs["global_vector"], dtype=np.float32)

            while not (terminated or truncated) and steps < budget.max_steps_per_ep:
                spatial = np.asarray(obs["spatial_grid"], dtype=np.float32)
                gvec = np.asarray(obs["global_vector"], dtype=np.float32)
                last_global = gvec
                if steps > 0:
                    frame_buf.append(spatial.copy())
                stacked = np.concatenate(list(frame_buf), axis=0).astype(np.float32, copy=False)
                card_mask = Validators.expected_card_mask(gvec)
                tile_mask = ((spatial[13, 0::2, :] > 0.5) & (spatial[13, 1::2, :] > 0.5)).astype(np.uint8)

                decision = model.select_action(
                    {
                        "spatial_grid": stacked,
                        "global_vector": gvec,
                        "legal_card_mask": card_mask,
                        "legal_tile_mask": tile_mask,
                    },
                    deterministic=True,
                    use_internal_hidden=recurrent,
                )
                slot = int(decision["action_card_slot"])
                row, col = (int(v) for v in decision["action_zone_xy"])
                if slot < 0 or slot > 4 or not bool(card_mask[slot]):
                    slot = 0
                if slot == 0:
                    row, col = 0, 0
                else:
                    cid = int(np.rint(float(gvec[4 + (slot - 1)])))
                    if not SPELL_BY_CARD_ID.get(cid, False) and not bool(tile_mask[row, col]):
                        slot, row, col = 0, 0, 0

                obs, reward, terminated, truncated, info = env.step(
                    {"action_card_slot": slot, "action_zone_xy": [row, col]}
                )
                ep_ret += float(reward)
                steps += 1
                total_steps += 1

            env.close()
            wins.append(_infer_win(info, last_global))
            returns.append(ep_ret)
            rows.append(
                {
                    "name": "Final Checkpoint",
                    "step": total_steps,
                    "loss": final_loss,
                    "reward": ep_ret,
                    "win_rate": float(np.mean(wins)),
                    "mean_return": float(np.mean(returns)),
                    "episodes": ep + 1,
                }
            )
    return rows


def export_dashboard_metrics(
    metrics_path: Path,
    ablation_histories: list[tuple[str, list[dict[str, Any]]]],
    mode: str,
) -> dict[str, Any]:
    runs_payload: list[dict[str, Any]] = []
    for label, rows in ablation_histories:
        pts = rows if len(rows) >= 2 else (rows * 2)
        loss_series = [round(float(r["loss"]), 4) for r in pts]
        reward_series = [round(float(r["reward"]), 4) for r in pts]
        win_series = [round(float(r["win_rate"]), 4) for r in pts]
        for arr in (loss_series, reward_series, win_series):
            if not all(math.isfinite(v) for v in arr):
                raise ValueError(f"non-finite metric exported for {label}")
        runs_payload.append(
            {
                "name": label,
                "loss": loss_series,
                "reward": reward_series,
                "win_rate": win_series,
            }
        )

    payload = {
        "is_real_run": True,
        "mode": mode,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runs": runs_payload,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run baselines, BC warm-start, 4 ablations, dashboard export, freeze, and submission audit."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--fast",
        action="store_true",
        help="2-minute local CPU verification budget (default when neither flag is set)",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Full training and evaluation budget for cloud GPU runs",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global RNG seed")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument("--logs-dir", default="audit/logs", help="Directory for W&B CSV logs")
    parser.add_argument("--work-dir", default="runs/ablation_suite", help="Intermediate datasets and checkpoints directory")
    parser.add_argument(
        "--metrics-out",
        default="ui/dashboard/public/learning/metrics.json",
        help="Dashboard metrics.json path",
    )
    parser.add_argument("--release-tag", default="v4-frozen", help="Release tag for freeze_release.py")
    parser.add_argument(
        "--release-root",
        default="stable_release",
        help="Output root for frozen release snapshots (default: stable_release)",
    )
    parser.add_argument(
        "--report-out",
        default=None,
        help="Optional override path for audit/BENCHMARK_REPORT.md",
    )
    parser.add_argument(
        "--force-freeze",
        action="store_true",
        help="Pass --force to scripts/freeze_release.py when overwriting an existing release tag",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip invoking audit/verify_submission.py at the end",
    )
    parser.add_argument(
        "--smoke-seconds",
        type=float,
        default=60.0,
        help="Passed to audit/verify_submission.py --smoke-seconds (default: 60.0)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    budget = FULL_BUDGET if args.full else FAST_BUDGET
    repo = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    logs_dir = (repo / args.logs_dir).resolve() if not Path(args.logs_dir).is_absolute() else Path(args.logs_dir)
    work_dir = (repo / args.work_dir).resolve() if not Path(args.work_dir).is_absolute() else Path(args.work_dir)
    metrics_path = (
        (repo / args.metrics_out).resolve()
        if not Path(args.metrics_out).is_absolute()
        else Path(args.metrics_out)
    )

    t0 = time.perf_counter()
    print(f"[ablations] starting mode={budget.mode} seed={args.seed} repo={repo}", flush=True)

    logs_dir.mkdir(parents=True, exist_ok=True)
    for old_csv in logs_dir.glob("*.csv"):
        old_csv.unlink()

    # Stage 1: Baselines (Random + Scripted)
    print("[ablations] stage 1/5: evaluating Random and Scripted baselines...", flush=True)
    random_rows = evaluate_scripted_baseline("Random", "random", budget, seed=args.seed)
    scripted_rows = evaluate_scripted_baseline("Scripted", "scripted", budget, seed=args.seed + 200)
    _write_wandb_csv(logs_dir / "random.csv", random_rows)
    _write_wandb_csv(logs_dir / "scripted.csv", scripted_rows)
    print(
        f"[ablations] Random win_rate={random_rows[-1]['win_rate']:.2%} | "
        f"Scripted win_rate={scripted_rows[-1]['win_rate']:.2%}",
        flush=True,
    )

    # Stage 2: Synthetic teacher dataset + data.augment (2x mirror + class_weights.json) + ml/train_bc.py
    print("[ablations] stage 2/5: generating teacher dataset, 2x mirroring, and BC warm-start...", flush=True)
    raw_npz = work_dir / "data" / "teacher_raw.npz"
    aug_npz = work_dir / "data" / "teacher_aug_2x.npz"
    weights_json = work_dir / "data" / "class_weights.json"
    ds_stats = generate_teacher_dataset(raw_npz, budget, seed=args.seed)
    aug_stats = run_data_augment(raw_npz, aug_npz, weights_json, repo)
    bc_ckpt = run_bc_warmstart(aug_npz, weights_json, work_dir / "bc_warmstart", repo, budget, seed=args.seed)
    print(
        f"[ablations] teacher raw={ds_stats['samples']} aug_2x={aug_stats['output_samples']} bc_ckpt={bc_ckpt}",
        flush=True,
    )

    # Stage 3: All 4 ablations + Final Checkpoint evaluation
    print("[ablations] stage 3/5: running Ablations 1-4 via ml/train_ppo_league.py...", flush=True)
    ablation_histories: list[tuple[str, list[dict[str, Any]]]] = []
    final_ckpt: Path | None = None
    final_canonical_cfg: Path | None = None

    for spec in ABLATIONS:
        canonical_cfg, runtime_cfg = _prepare_ablation_config(spec, repo, work_dir, budget)
        ckpt_path, rows = run_ablation_ppo(
            spec=spec,
            runtime_cfg=runtime_cfg,
            bc_ckpt=bc_ckpt,
            work_dir=work_dir,
            repo_root=repo,
            budget=budget,
            seed=args.seed,
        )
        _write_wandb_csv(logs_dir / spec.csv_filename, rows)
        ablation_histories.append((spec.label, rows))
        last = rows[-1]
        print(
            f"[ablations] {spec.run_name}: steps={last['step']} loss={last['loss']:.4f} "
            f"win_rate={last['win_rate']:.2%} mean_return={last['mean_return']:.3f}",
            flush=True,
        )
        if spec.index == 4:
            final_ckpt = ckpt_path
            final_canonical_cfg = canonical_cfg

    assert final_ckpt is not None and final_canonical_cfg is not None

    final_loss = float(ablation_histories[-1][1][-1]["loss"])
    final_rows = evaluate_final_checkpoint(
        checkpoint=final_ckpt,
        repo_root=repo,
        budget=budget,
        seed=args.seed,
        final_loss=final_loss,
    )
    _write_wandb_csv(logs_dir / "final_checkpoint.csv", final_rows)
    print(
        f"[ablations] Final Checkpoint: episodes={final_rows[-1]['episodes']} "
        f"win_rate={final_rows[-1]['win_rate']:.2%} mean_return={final_rows[-1]['mean_return']:.3f}",
        flush=True,
    )

    # Stage 4: Export real training curves to dashboard metrics.json
    print(f"[ablations] stage 4/5: exporting real curves to {metrics_path}...", flush=True)
    export_dashboard_metrics(metrics_path, ablation_histories, budget.mode)

    # Stage 5: Freeze release and invoke audit/verify_submission.py
    release_root = (
        (repo / args.release_root).resolve()
        if not Path(args.release_root).is_absolute()
        else Path(args.release_root)
    )
    print(f"[ablations] stage 5/5: freezing {release_root / args.release_tag} and verifying...", flush=True)
    freeze_cmd = [
        sys.executable,
        str(repo / "scripts" / "freeze_release.py"),
        "--tag",
        args.release_tag,
        "--checkpoint",
        str(final_ckpt),
        "--config",
        str(final_canonical_cfg),
        "--repo-root",
        str(repo),
        "--out-root",
        str(release_root),
    ]
    if args.force_freeze:
        freeze_cmd.append("--force")
    freeze_proc = subprocess.run(freeze_cmd, cwd=repo, check=False, timeout=300)
    if freeze_proc.returncode != 0:
        print("ERROR: scripts/freeze_release.py failed", file=sys.stderr)
        return freeze_proc.returncode

    frozen_ckpt = release_root / args.release_tag / "model.pt"
    if not args.skip_verify:
        verify_cmd = [
            sys.executable,
            str(repo / "audit" / "verify_submission.py"),
            "--repo-root",
            str(repo),
            "--checkpoint",
            str(frozen_ckpt),
            "--model",
            "ml/league_model.py",
            "--logs",
            str(logs_dir),
            "--smoke-seconds",
            str(args.smoke_seconds),
        ]
        if args.report_out:
            verify_cmd.extend(["--report", str(args.report_out)])
        verify_timeout = max(600, int(args.smoke_seconds) + 600)
        verify_proc = subprocess.run(verify_cmd, cwd=repo, check=False, timeout=verify_timeout)
        elapsed = time.perf_counter() - t0
        print(f"[ablations] complete in {elapsed:.1f}s (verify exit={verify_proc.returncode})", flush=True)
        return verify_proc.returncode

    elapsed = time.perf_counter() - t0
    print(f"[ablations] complete in {elapsed:.1f}s (verify skipped)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
