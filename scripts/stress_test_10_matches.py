"""Slice 5 endurance and chaos stress test over 10 consecutive full matches.

Runs 10 consecutive matches inside sim.league_env.ClashRoyaleEnv across Passive,
BridgeSpam, HeavyBeatdown, Random, and DomainRandomizationWrapper noisy-vision
configs. Verifies zero exceptions, 100% Validators compliance, zero illegal
actions, and CPU inference p95 < 15.0 ms.

Usage:
    python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import sys
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.frame_validators import StateFrame, Validators  # noqa: E402
from sim.league_domain_rand import DomainRandomizationWrapper  # noqa: E402
from sim.league_opponents import (  # noqa: E402
    BridgeSpamBot,
    HeavyBeatdownBot,
    PassiveBot,
    RandomBot,
)

FRAME_STACK = int(Validators.SCHEMA.get("frame_stack", 4))
P95_BUDGET_MS_DEFAULT = float(Validators.SCHEMA["model_constraints"]["cpu_inference_p95_ms_budget"])
SPELL_BY_CARD_ID = {c["id"]: bool(c["is_spell"]) for c in Validators.DECK}
WARMUP_PASSES = 10

MATCH_ROSTER: tuple[tuple[str, bool], ...] = (
    ("passive", False),
    ("bridge_spam", False),
    ("heavy_beatdown", False),
    ("random", False),
    ("passive", True),
    ("bridge_spam", True),
    ("heavy_beatdown", True),
    ("random", True),
    ("bridge_spam", True),
    ("heavy_beatdown", True),
)


@dataclass
class MatchReport:
    match_index: int
    opponent: str
    domain_rand: bool
    seed: int
    steps: int
    outcome: str
    total_return: float
    validator_checks: int
    validator_failures: int
    legality_violations: int
    exceptions: int
    p50_ms: float
    p95_ms: float
    max_ms: float
    wall_seconds: float
    error_detail: str | None = None


def percentile_nearest_rank(samples: list[float], q: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    rank = max(1, min(len(ordered), math.ceil(q * len(ordered))))
    return float(ordered[rank - 1])


def _import_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError("PyTorch (torch) is required to run stress_test_10_matches.py") from exc
    return torch, nn


def _load_policy_model(repo_root: Path, checkpoint_path: Path):
    torch, nn = _import_torch()
    model_file = repo_root / "ml" / "league_model.py"
    if not model_file.is_file():
        raise FileNotFoundError(f"missing model module: {model_file}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint_path}")

    mod_name = f"clash_ai_stress_model_{model_file.stat().st_mtime_ns}_{id(model_file)}"
    spec = importlib.util.spec_from_file_location(mod_name, model_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load spec for {model_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    build = getattr(module, "build_model", None)
    if not callable(build):
        raise RuntimeError("ml/league_model.py does not define callable build_model()")

    model = build()
    if not isinstance(model, nn.Module):
        raise RuntimeError("build_model() did not return an nn.Module")

    # Plain weights only: a full pickle is refused, never executed.
    try:
        blob = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"failed to load checkpoint as plain weights (weights_only=True) {checkpoint_path}: {exc}") from exc

    state = None
    if isinstance(blob, nn.Module):
        state = blob.state_dict()
    elif isinstance(blob, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in blob:
                inner = blob[key]
                if isinstance(inner, nn.Module):
                    state = inner.state_dict()
                    break
                if isinstance(inner, dict) and inner and all(torch.is_tensor(v) for v in inner.values()):
                    state = inner
                    break
        if state is None and blob and all(torch.is_tensor(v) for v in blob.values()):
            state = blob
    if state is None:
        raise RuntimeError(f"checkpoint {checkpoint_path} does not contain a valid state_dict")

    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        stripped = {k.removeprefix("module."): v for k, v in state.items()}
        model.load_state_dict(stripped, strict=True)

    model.cpu()
    model.eval()
    return model, torch


def _make_opponent_bot(name: str, seed: int):
    if name == "passive":
        return PassiveBot()
    if name == "bridge_spam":
        return BridgeSpamBot()
    if name == "heavy_beatdown":
        return HeavyBeatdownBot()
    if name == "random":
        return RandomBot(seed=seed)
    raise ValueError(f"unknown opponent name: {name}")


def _build_env(opponent_name: str, seed: int, domain_rand: bool, max_steps: int):
    from sim.league_env import ClashRoyaleEnv

    bot = _make_opponent_bot(opponent_name, seed)
    sig = inspect.signature(ClashRoyaleEnv.__init__)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    def _try_construct(opp_value: Any):
        kwargs: dict[str, Any] = {}
        for key in ("opponent", "opponent_bot", "opponent_policy"):
            if key in params:
                kwargs[key] = opp_value
                break
        if "seed" in params:
            kwargs["seed"] = seed
        if "max_steps" in params:
            kwargs["max_steps"] = max_steps
        if not kwargs and accepts_var_kw:
            kwargs["opponent"] = opp_value
        return ClashRoyaleEnv(**kwargs)

    try:
        env = _try_construct(bot)
    except (TypeError, ValueError):
        env = _try_construct(opponent_name)

    if domain_rand:
        env = DomainRandomizationWrapper(env, seed=seed)
    return env


def _extract_single_spatial(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
    raw = np.asarray(obs["spatial_grid"], dtype=np.float32)
    if raw.shape == Validators.SPATIAL_SHAPE:
        return raw, None
    stacked_shape = tuple(Validators.SCHEMA["observation_spec"]["stacked_spatial_input_shape"])
    if raw.shape == stacked_shape:
        return raw[-Validators.SPATIAL_SHAPE[0] :], raw
    raise ValueError(f"unexpected spatial_grid shape {raw.shape}")


def _tile_mask_from_spatial(spatial: np.ndarray) -> np.ndarray:
    mask_ch = spatial[Validators.PLACEMENT_CHANNEL]
    tile_mask = ((mask_ch[0::2, :] > 0.5) & (mask_ch[1::2, :] > 0.5)).astype(np.uint8)
    return tile_mask


def _infer_outcome(info: dict[str, Any], global_vector: np.ndarray) -> str:
    for key in ("outcome", "result"):
        if key in info and isinstance(info[key], str):
            val = info[key].strip().lower()
            if val in {"win", "loss", "draw"}:
                return val
    if "win" in info:
        w = info["win"]
        if isinstance(w, (bool, np.bool_)):
            return "win" if bool(w) else "loss"
        if isinstance(w, (int, float, np.number)):
            wf = float(w)
            if wf >= 0.75:
                return "win"
            if wf <= 0.25:
                return "loss"
            return "draw"
    if "won" in info and isinstance(info["won"], (bool, np.bool_)):
        return "win" if bool(info["won"]) else "loss"
    if "winner" in info:
        winner = str(info["winner"]).strip().lower()
        if winner in {"ally", "agent", "player", "1", "true"}:
            return "win"
        if winner in {"enemy", "opponent", "bot", "-1", "false"}:
            return "loss"
        if winner in {"draw", "tie", "0"}:
            return "draw"

    ally_towers = global_vector[13:16]
    enemy_towers = global_vector[16:19]
    ally_crowns = int(np.sum(enemy_towers <= 1e-4))
    enemy_crowns = int(np.sum(ally_towers <= 1e-4))
    if enemy_towers[2] <= 1e-4:
        ally_crowns = 3
    if ally_towers[2] <= 1e-4:
        enemy_crowns = 3
    if ally_crowns > enemy_crowns:
        return "win"
    if enemy_crowns > ally_crowns:
        return "loss"
    ally_hp = float(np.sum(ally_towers))
    enemy_hp = float(np.sum(enemy_towers))
    if ally_hp > enemy_hp + 1e-4:
        return "win"
    if enemy_hp > ally_hp + 1e-4:
        return "loss"
    return "draw"


def _select_action_and_message(
    model,
    torch,
    stacked_spatial: np.ndarray,
    global_vector: np.ndarray,
    legal_card_mask: np.ndarray,
    legal_tile_mask: np.ndarray,
    timestamp_ms: int,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    spatial_t = torch.from_numpy(stacked_spatial[None, ...])
    global_t = torch.from_numpy(global_vector[None, ...])

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(spatial_t, global_t)
        card_logits = out["card_logits"].reshape(-1).to(torch.float32)
        zone_logits = out["zone_logits"].reshape(-1).to(torch.float32)
        win_logit = out["win_logit"].reshape(-1)[0]
        enemy_elixir_t = out["enemy_elixir"].reshape(-1)[0]

        card_mask_t = torch.from_numpy(legal_card_mask.astype(np.bool_))
        masked_card_logits = card_logits.masked_fill(~card_mask_t, -1e9)
        card_probs = torch.softmax(masked_card_logits, dim=-1)
        slot = int(torch.argmax(masked_card_logits).item())

        is_spell = False
        if slot > 0:
            card_id = int(np.rint(float(global_vector[4 + (slot - 1)])))
            is_spell = SPELL_BY_CARD_ID.get(card_id, False)

        tile_mask_flat = torch.from_numpy(legal_tile_mask.reshape(-1).astype(np.bool_))
        if slot > 0 and not is_spell:
            if not bool(tile_mask_flat.any()):
                slot = 0
                masked_zone_logits = zone_logits
            else:
                masked_zone_logits = zone_logits.masked_fill(~tile_mask_flat, -1e9)
        else:
            masked_zone_logits = zone_logits

        zone_probs = torch.softmax(masked_zone_logits, dim=-1)
        best_zone = int(torch.argmax(masked_zone_logits).item()) if slot > 0 else 0
        zone_row, zone_col = divmod(best_zone, Validators.TILE_MASK_SHAPE[1])

        win_prob = float(torch.sigmoid(win_logit).clamp(0.0, 1.0).item())
        est_enemy_elixir = float(enemy_elixir_t.clamp(0.0, 10.0).item())
    inference_ms = (time.perf_counter() - t0) * 1000.0

    heatmap = np.clip(zone_probs.cpu().numpy().reshape(Validators.TILE_MASK_SHAPE), 0.0, 1.0)
    card_probs_np = card_probs.cpu().numpy()
    zone_probs_all_np = torch.softmax(zone_logits, dim=-1).cpu().numpy()
    zone_probs_troop_np = (
        torch.softmax(zone_logits.masked_fill(~tile_mask_flat, -1e9), dim=-1).cpu().numpy()
        if bool(tile_mask_flat.any())
        else np.zeros_like(zone_probs_all_np)
    )

    candidates: list[tuple[float, str, list[int]]] = []
    for hand_idx in range(4):
        cand_slot = hand_idx + 1
        if legal_card_mask[cand_slot] != 1:
            continue
        cid = int(np.rint(float(global_vector[4 + hand_idx])))
        if cid not in Validators.CARD_NAME_BY_ID:
            continue
        cand_is_spell = SPELL_BY_CARD_ID.get(cid, False)
        zp = zone_probs_all_np if cand_is_spell else zone_probs_troop_np
        if float(zp.max()) <= 0.0:
            continue
        top_z = int(np.argmax(zp))
        tr, tc = divmod(top_z, Validators.TILE_MASK_SHAPE[1])
        joint_prob = float(np.clip(card_probs_np[cand_slot] * zp[top_z], 0.0, 1.0))
        candidates.append((joint_prob, Validators.CARD_NAME_BY_ID[cid], [int(tr), int(tc)]))
    candidates.sort(key=lambda item: item[0], reverse=True)
    top3_plays = [
        {"card": card_name, "zone": zone_rc, "prob": round(prob, 6)}
        for prob, card_name, zone_rc in candidates[:3]
    ]

    action_dict = {
        "action_card_slot": int(slot),
        "action_zone_xy": [int(zone_row), int(zone_col)],
    }
    policy_msg = {
        "schema_version": Validators.SCHEMA_VERSION,
        "timestamp_ms": int(timestamp_ms),
        "action_card_slot": int(slot),
        "action_zone_xy": [int(zone_row), int(zone_col)],
        "heatmap_8x12": heatmap.astype(float).tolist(),
        "top3_plays": top3_plays,
        "win_prob": win_prob,
        "est_enemy_elixir": est_enemy_elixir,
        "inference_ms": inference_ms,
    }
    return action_dict, policy_msg, inference_ms


def run_stress_test(
    checkpoint: Path,
    matches: int = 10,
    *,
    repo_root: Path = REPO_ROOT,
    seed: int = 42,
    max_steps: int = 360,
    p95_budget_ms: float = P95_BUDGET_MS_DEFAULT,
) -> dict[str, Any]:
    model, torch = _load_policy_model(repo_root, checkpoint)

    # CPU warmup matching audit/verify_submission.py
    stacked_shape = tuple(Validators.SCHEMA["observation_spec"]["stacked_spatial_input_shape"])
    dummy_spatial = torch.zeros((1, *stacked_shape), dtype=torch.float32)
    dummy_global = torch.zeros((1, Validators.GLOBAL_SHAPE[0]), dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(WARMUP_PASSES):
            model(dummy_spatial, dummy_global)

    period_ms = 1000 // Validators.DECISION_HZ
    match_reports: list[MatchReport] = []
    all_latencies: list[float] = []

    for idx in range(matches):
        opponent_name, use_dr = MATCH_ROSTER[idx % len(MATCH_ROSTER)]
        match_seed = seed + idx * 101
        latencies: list[float] = []
        validator_checks = 0
        validator_failures = 0
        legality_violations = 0
        exceptions = 0
        error_detail: str | None = None
        total_return = 0.0
        steps = 0
        outcome = "error"
        match_t0 = time.perf_counter()

        try:
            env = _build_env(opponent_name, match_seed, use_dr, max_steps=max_steps)
            if hasattr(model, "reset_hidden") and callable(model.reset_hidden):
                model.reset_hidden()
            obs, info = env.reset(seed=match_seed)
            single_spatial, pre_stacked = _extract_single_spatial(obs)
            frame_buf: deque[np.ndarray] = deque(
                [single_spatial.copy() for _ in range(FRAME_STACK)], maxlen=FRAME_STACK
            )

            terminated = False
            truncated = False
            last_global = np.asarray(obs["global_vector"], dtype=np.float32)

            while not (terminated or truncated) and steps < max_steps:
                single_spatial, pre_stacked = _extract_single_spatial(obs)
                global_vec = np.asarray(obs["global_vector"], dtype=np.float32)
                last_global = global_vec
                if steps > 0:
                    frame_buf.append(single_spatial.copy())
                stacked_spatial = (
                    pre_stacked
                    if pre_stacked is not None
                    else np.concatenate(list(frame_buf), axis=0).astype(np.float32, copy=False)
                )

                legal_card_mask = Validators.expected_card_mask(global_vec)
                legal_tile_mask = _tile_mask_from_spatial(single_spatial)
                ts_ms = steps * period_ms

                # 1. Validate state contract (vision_to_policy)
                validator_checks += 1
                try:
                    frame = StateFrame(
                        timestamp_ms=ts_ms,
                        source="local_sim",
                        spatial_grid=single_spatial,
                        global_vector=global_vec,
                        legal_card_mask=legal_card_mask,
                        legal_tile_mask=legal_tile_mask,
                    )
                    encoded_state = Validators.encode_state_message(frame)
                    Validators.validate_state_message(encoded_state)
                except Exception as exc:  # noqa: BLE001
                    validator_failures += 1
                    if error_detail is None:
                        error_detail = f"state validator failed at step {steps}: {exc}"

                # 2. Policy forward pass + masking
                action_dict, policy_msg, inf_ms = _select_action_and_message(
                    model=model,
                    torch=torch,
                    stacked_spatial=stacked_spatial,
                    global_vector=global_vec,
                    legal_card_mask=legal_card_mask,
                    legal_tile_mask=legal_tile_mask,
                    timestamp_ms=ts_ms,
                )
                latencies.append(inf_ms)
                all_latencies.append(inf_ms)

                # 3. Validate action contract (policy_to_executor_and_ui) + legality
                validator_checks += 1
                try:
                    Validators.validate_action_message(policy_msg)
                except Exception as exc:  # noqa: BLE001
                    validator_failures += 1
                    if error_detail is None:
                        error_detail = f"action validator failed at step {steps}: {exc}"

                slot = action_dict["action_card_slot"]
                row, col = action_dict["action_zone_xy"]
                if legal_card_mask[slot] != 1:
                    legality_violations += 1
                elif slot > 0:
                    cid = int(np.rint(float(global_vec[4 + (slot - 1)])))
                    if not SPELL_BY_CARD_ID.get(cid, False) and legal_tile_mask[row, col] != 1:
                        legality_violations += 1

                obs, reward, terminated, truncated, info = env.step(action_dict)
                total_return += float(reward)
                steps += 1

            outcome = _infer_outcome(info if isinstance(info, dict) else {}, last_global)
            if hasattr(env, "close"):
                env.close()
        except Exception as exc:  # noqa: BLE001
            exceptions += 1
            error_detail = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"

        wall_s = time.perf_counter() - match_t0
        match_reports.append(
            MatchReport(
                match_index=idx + 1,
                opponent=opponent_name,
                domain_rand=use_dr,
                seed=match_seed,
                steps=steps,
                outcome=outcome,
                total_return=round(total_return, 4),
                validator_checks=validator_checks,
                validator_failures=validator_failures,
                legality_violations=legality_violations,
                exceptions=exceptions,
                p50_ms=round(percentile_nearest_rank(latencies, 0.50), 3),
                p95_ms=round(percentile_nearest_rank(latencies, 0.95), 3),
                max_ms=round(max(latencies) if latencies else 0.0, 3),
                wall_seconds=round(wall_s, 3),
                error_detail=error_detail,
            )
        )

    total_exceptions = sum(m.exceptions for m in match_reports)
    total_checks = sum(m.validator_checks for m in match_reports)
    total_val_failures = sum(m.validator_failures for m in match_reports)
    total_legality_violations = sum(m.legality_violations for m in match_reports)
    total_steps = sum(m.steps for m in match_reports)
    wins = sum(1 for m in match_reports if m.outcome == "win")
    draws = sum(1 for m in match_reports if m.outcome == "draw")
    losses = sum(1 for m in match_reports if m.outcome == "loss")

    overall_p50 = percentile_nearest_rank(all_latencies, 0.50)
    overall_p95 = percentile_nearest_rank(all_latencies, 0.95)
    overall_max = max(all_latencies) if all_latencies else 0.0

    passed = (
        total_exceptions == 0
        and total_val_failures == 0
        and total_legality_violations == 0
        and total_steps > 0
        and overall_p95 < p95_budget_ms
    )

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoint": str(checkpoint),
        "matches_requested": matches,
        "matches_completed": sum(1 for m in match_reports if m.exceptions == 0),
        "total_steps": total_steps,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round(wins / max(1, matches), 4),
        "mean_return": round(float(np.mean([m.total_return for m in match_reports])), 4),
        "validator_checks": total_checks,
        "validator_failures": total_val_failures,
        "validator_pass_rate": round(1.0 - (total_val_failures / max(1, total_checks)), 6),
        "legality_violations": total_legality_violations,
        "exceptions": total_exceptions,
        "latency_p50_ms": round(overall_p50, 3),
        "latency_p95_ms": round(overall_p95, 3),
        "latency_max_ms": round(overall_max, 3),
        "p95_budget_ms": p95_budget_ms,
        "passed": passed,
        "matches": [asdict(m) for m in match_reports],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    status = "PASS" if summary["passed"] else "FAIL"
    lines = [
        f"# Endurance Stress Test ({summary['matches_requested']} Matches): {status}",
        "",
        f"- Checkpoint: `{summary['checkpoint']}`",
        f"- Timestamp (UTC): `{summary['timestamp_utc']}`",
        f"- Record: `{summary['wins']}W / {summary['draws']}D / {summary['losses']}L` (win rate `{summary['win_rate']:.2%}`, mean return `{summary['mean_return']:.3f}`)",
        f"- Exceptions: `{summary['exceptions']}`",
        f"- Validators compliance: `{summary['validator_checks'] - summary['validator_failures']}/{summary['validator_checks']}` (`{summary['validator_pass_rate']:.2%}`)",
        f"- Legality violations: `{summary['legality_violations']}`",
        f"- CPU inference latency: p50 `{summary['latency_p50_ms']:.3f} ms`, p95 `{summary['latency_p95_ms']:.3f} ms` (budget `< {summary['p95_budget_ms']:.1f} ms`), max `{summary['latency_max_ms']:.3f} ms`",
        "",
        "| Match | Opponent | Domain Rand | Steps | Outcome | Return | Validators | p50 ms | p95 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in summary["matches"]:
        dr_text = "yes" if m["domain_rand"] else "no"
        val_text = f"{m['validator_checks'] - m['validator_failures']}/{m['validator_checks']}"
        lines.append(
            f"| {m['match_index']} | {m['opponent']} | {dr_text} | {m['steps']} | {m['outcome']} | "
            f"{m['total_return']:.3f} | {val_text} | {m['p50_ms']:.2f} | {m['p95_ms']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run consecutive ClashRoyaleEnv matches to verify endurance, contracts, and latency."
    )
    parser.add_argument(
        "--checkpoint",
        default="stable_release/v4-frozen/model.pt",
        help="Path to the .pt checkpoint to test",
    )
    parser.add_argument("--matches", type=int, default=10, help="Number of consecutive matches (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    parser.add_argument("--max-steps", type=int, default=360, help="Max 2 Hz steps per match (default: 360 = 180s)")
    parser.add_argument(
        "--p95-budget-ms",
        type=float,
        default=P95_BUDGET_MS_DEFAULT,
        help="CPU p95 latency gate in milliseconds (default: 15.0)",
    )
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON summary")
    parser.add_argument("--md-out", default=None, help="Optional path to write Markdown summary")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = (repo / ckpt).resolve()

    summary = run_stress_test(
        checkpoint=ckpt,
        matches=args.matches,
        repo_root=repo,
        seed=args.seed,
        max_steps=args.max_steps,
        p95_budget_ms=args.p95_budget_ms,
    )
    md = render_markdown(summary)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")

    print(md)
    print("=== JSON SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
