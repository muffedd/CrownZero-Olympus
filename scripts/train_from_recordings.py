"""One-command turnkey training pipeline from raw screen recordings to audited release.

Steps:
  1. Convert raw match recordings / folders -> data/dataset_store/processed/human_bc.npz
  2. Behavioral Cloning warm-start -> <out-dir>/bc_warmstart.pt (if human_bc.npz exists)
  3. Frontier PPO + Multi-Agent League self-play -> <out-dir>/ppo/best.pt
  4. ResFiT sim-to-real calibration -> <out-dir>/calibrated.pt (if human_bc.npz exists)
  5. Freeze release snapshot -> stable_release/v4-frozen/model.pt & stable_release/policy.pt
  6. Submission audit -> audit/verify_submission.py

Usage:
    python scripts/train_from_recordings.py \
        [--recordings-dir data/dataset_store/human_matches] \
        [--config ml/configs/frontier_full_8h.yaml] \
        [--out-dir runs/frontier_2026] \
        [--fast] [--skip-prep] [--skip-bc] [--no-freeze] [--skip-audit]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDINGS_DIR = "data/dataset_store/human_matches"
DEFAULT_PROCESSED_NPZ = "data/dataset_store/processed/human_bc.npz"
DEFAULT_PPO_CONFIG = "ml/configs/frontier_full_8h.yaml"
DEFAULT_BC_CONFIG = "ml/configs/ablation_bc_default.yaml"
DEFAULT_OUT_DIR = "runs/frontier_2026"


def _resolve(path_str: str | Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _run_step(label: str, cmd: list[str], timeout: int = 3600) -> None:
    print(f"\n[pipeline] === {label} ===", flush=True)
    print(f"[pipeline] cmd: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {proc.returncode}")


def _write_fast_ppo_config(base_config_path: Path, dst_path: Path) -> Path:
    raw = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    cfg: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
    cfg.update(
        {
            "total_steps": 512,
            "num_envs": 2,
            "rollout_steps": 64,
            "ppo_epochs": 2,
            "minibatch_size": 64,
            "eval_episodes": 2,
            "eval_every_updates": 1,
            "stage1_steps": 128,
            "stage2_steps": 256,
            "critic_warmup_updates": 0,
        }
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dst_path


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    recordings_dir = _resolve(args.recordings_dir)
    processed_npz = _resolve(args.processed_npz)
    config_path = _resolve(args.config)
    out_dir = _resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable

    # Step 1: Prepare recordings -> human_bc.npz
    if not args.skip_prep:
        prep_cmd = [
            py,
            str(REPO_ROOT / "scripts" / "prepare_recordings.py"),
            "--input-dir",
            str(recordings_dir),
            "--out",
            str(processed_npz),
            "--allow-empty",
        ]
        _run_step("Step 1/6: Prepare recordings", prep_cmd)
    else:
        print("\n[pipeline] Skipping Step 1/6 (--skip-prep).", flush=True)

    has_human_data = processed_npz.is_file()

    # Step 2: Behavioral Cloning warm-start
    bc_warmstart = out_dir / "bc_warmstart.pt"
    bc_ran = False
    if has_human_data and not args.skip_bc:
        bc_out = out_dir / "bc"
        bc_cmd = [
            py,
            str(REPO_ROOT / "ml" / "train_bc.py"),
            "--config",
            str(REPO_ROOT / DEFAULT_BC_CONFIG),
            "--data",
            str(processed_npz),
            "--out",
            str(bc_out),
            "--no-wandb",
        ]
        if args.fast:
            bc_cmd += ["--epochs", "2", "--batch-size", "16"]
        if args.device:
            bc_cmd += ["--device", args.device]
        if args.seed is not None:
            bc_cmd += ["--seed", str(args.seed)]
        _run_step("Step 2/6: Behavioral Cloning warm-start", bc_cmd)
        bc_src = bc_out / "best_bc.pt"
        if not bc_src.is_file():
            bc_src = bc_out / "latest_bc.pt"
        if not bc_src.is_file():
            raise FileNotFoundError(f"Expected BC checkpoint in {bc_out}")
        shutil.copy2(bc_src, bc_warmstart)
        bc_ran = True
    else:
        reason = "--skip-bc" if args.skip_bc else f"{processed_npz} not found"
        print(f"\n[pipeline] Skipping Step 2/6 BC warm-start ({reason}).", flush=True)

    # Step 3: PPO + League training
    ppo_out = out_dir / "ppo"
    effective_config = config_path
    ppo_cmd = [
        py,
        str(REPO_ROOT / "ml" / "train_ppo_league.py"),
        "--out",
        str(ppo_out),
    ]
    if args.fast:
        effective_config = _write_fast_ppo_config(config_path, out_dir / "ppo_fast_config.yaml")
        ppo_cmd += ["--config", str(effective_config), "--total-steps", "512", "--eval-episodes", "2", "--no-wandb"]
    else:
        ppo_cmd += ["--config", str(effective_config)]

    if bc_ran and bc_warmstart.is_file():
        ppo_cmd += ["--init-ckpt", str(bc_warmstart)]
    if args.device:
        ppo_cmd += ["--device", args.device]
    if args.seed is not None:
        ppo_cmd += ["--seed", str(args.seed)]

    _run_step("Step 3/6: PPO + League training", ppo_cmd, timeout=900 if args.fast else 43200)

    ppo_ckpt = ppo_out / "best.pt"
    if not ppo_ckpt.is_file():
        ppo_ckpt = ppo_out / "final.pt"
    if not ppo_ckpt.is_file():
        raise FileNotFoundError(f"Expected PPO checkpoint (best.pt or final.pt) in {ppo_out}")

    # Step 4: Sim-to-real ResFiT calibration on human_bc.npz
    calibrated_ckpt = out_dir / "calibrated.pt"
    if has_human_data:
        ft_cmd = [
            py,
            str(REPO_ROOT / "ml" / "finetune_live.py"),
            "--checkpoint",
            str(ppo_ckpt),
            "--data",
            str(processed_npz),
            "--out",
            str(calibrated_ckpt),
            "--residual-adapter",
        ]
        if args.fast:
            ft_cmd += ["--epochs", "2", "--batch-size", "16"]
        if args.device:
            ft_cmd += ["--device", args.device]
        if args.seed is not None:
            ft_cmd += ["--seed", str(args.seed)]
        _run_step("Step 4/6: Live ResFiT calibration", ft_cmd)
        final_ckpt = calibrated_ckpt
    else:
        print(
            f"\n[pipeline] Skipping Step 4/6 live calibration ({processed_npz} not found); using {ppo_ckpt}.",
            flush=True,
        )
        final_ckpt = ppo_ckpt

    # Step 5: Freeze release snapshot
    frozen_model = REPO_ROOT / "stable_release" / "v4-frozen" / "model.pt"
    policy_pt = REPO_ROOT / "stable_release" / "policy.pt"
    if not args.no_freeze:
        freeze_cmd = [
            py,
            str(REPO_ROOT / "scripts" / "freeze_release.py"),
            "--tag",
            "v4-frozen",
            "--checkpoint",
            str(final_ckpt),
            "--config",
            str(config_path),
            "--force",
        ]
        _run_step("Step 5/6: Freeze release v4-frozen", freeze_cmd)
        policy_pt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(frozen_model, policy_pt)
        print(f"[pipeline] Copied {frozen_model} -> {policy_pt}", flush=True)
    else:
        print("\n[pipeline] Skipping Step 5/6 (--no-freeze).", flush=True)

    # Step 6: Submission audit
    if not args.skip_audit:
        audit_ckpt = frozen_model if (not args.no_freeze and frozen_model.is_file()) else final_ckpt
        audit_cmd = [
            py,
            str(REPO_ROOT / "audit" / "verify_submission.py"),
            "--checkpoint",
            str(audit_ckpt),
            "--logs",
            str(REPO_ROOT / "audit" / "logs"),
        ]
        if args.fast:
            audit_cmd += ["--smoke-seconds", "5"]
        _run_step("Step 6/6: Submission verification audit", audit_cmd)
    else:
        print("\n[pipeline] Skipping Step 6/6 (--skip-audit).", flush=True)

    return {
        "processed_npz": str(processed_npz) if has_human_data else None,
        "bc_warmstart": str(bc_warmstart) if bc_ran else None,
        "ppo_ckpt": str(ppo_ckpt),
        "final_ckpt": str(final_ckpt),
        "frozen_model": str(frozen_model) if not args.no_freeze else None,
        "policy_pt": str(policy_pt) if not args.no_freeze else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-command training pipeline from screen recordings to audited release."
    )
    parser.add_argument(
        "--recordings-dir",
        default=DEFAULT_RECORDINGS_DIR,
        help=f"Directory with raw video recordings or match folders (default: {DEFAULT_RECORDINGS_DIR}).",
    )
    parser.add_argument(
        "--processed-npz",
        default=DEFAULT_PROCESSED_NPZ,
        help=f"Processed BC dataset .npz path (default: {DEFAULT_PROCESSED_NPZ}).",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_PPO_CONFIG,
        help=f"PPO league YAML config path (default: {DEFAULT_PPO_CONFIG}).",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for checkpoints and logs (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Smoke-test mode: tiny PPO steps (512), 2 envs, 2 BC/calibration epochs, 5s audit smoke.",
    )
    parser.add_argument("--skip-prep", action="store_true", help="Skip Step 1 (recording preparation).")
    parser.add_argument("--skip-bc", action="store_true", help="Skip Step 2 (Behavioral Cloning warm-start).")
    parser.add_argument("--no-freeze", action="store_true", help="Skip Step 5 (freeze_release & policy.pt copy).")
    parser.add_argument("--skip-audit", action="store_true", help="Skip Step 6 (submission verification audit).")
    parser.add_argument("--device", default=None, help="Device override (cpu or cuda).")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed override.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = run_pipeline(args)
    except Exception as exc:
        print(f"\n[pipeline] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    print(f"\n[pipeline] COMPLETE: final_ckpt={summary['final_ckpt']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
