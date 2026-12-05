"""Create an immutable frozen release snapshot under stable_release/<tag>/.

Usage:
    python scripts/freeze_release.py --tag v4-frozen --checkpoint path/to/model.pt --config ml/configs/ablation_4.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
HARD_PARAMETER_CAP = 10_000_000


class FreezeError(RuntimeError):
    """Raised when a release snapshot violates contract or immutability rules."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def git_metadata(repo_root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        return proc.stdout.strip()

    sha = _run(["rev-parse", "HEAD"]) or "unknown"
    branch = _run(["rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    status = _run(["status", "--porcelain"])
    dirty = bool(status) if status is not None else None
    return {"git_sha": sha, "git_branch": branch, "git_dirty": dirty}


def _extract_state_dict(blob: Any, torch: Any, nn: Any) -> dict[str, Any]:
    if isinstance(blob, nn.Module):
        return blob.state_dict()
    if isinstance(blob, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key not in blob:
                continue
            inner = blob[key]
            if isinstance(inner, nn.Module):
                return inner.state_dict()
            if isinstance(inner, dict) and inner and all(torch.is_tensor(v) for v in inner.values()):
                return inner
        if blob and all(torch.is_tensor(v) for v in blob.values()):
            return blob
    raise FreezeError("checkpoint does not contain a PyTorch state_dict")


def _load_checkpoint_blob(checkpoint: Path, torch: Any) -> Any:
    """Load a checkpoint as plain weights only. A full pickle is refused, never executed."""
    try:
        return torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise FreezeError(f"cannot read checkpoint as plain weights (weights_only=True) {checkpoint}: {exc}") from exc


def _import_build_model(repo_root: Path):
    model_path = repo_root / "ml" / "league_model.py"
    if not model_path.is_file():
        return None
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    mod_name = f"clash_ai_freeze_model_{model_path.stat().st_mtime_ns}_{id(model_path)}"
    spec = importlib.util.spec_from_file_location(mod_name, model_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    build = getattr(module, "build_model", None)
    return build if callable(build) else None


def inspect_checkpoint(
    checkpoint: Path,
    repo_root: Path,
    max_parameters: int,
    require_torch: bool = False,
) -> tuple[int | None, str]:
    """Return (parameter_count, verification_mode) for checkpoint."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        if require_torch:
            raise FreezeError("torch is required to verify parameter count") from exc
        return None, "torch_unavailable"

    blob = _load_checkpoint_blob(checkpoint, torch)
    state = _extract_state_dict(blob, torch, nn)

    build = _import_build_model(repo_root)
    if build is not None:
        model = build()
        if not isinstance(model, nn.Module):
            raise FreezeError("ml/league_model.py build_model() did not return an nn.Module")
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError:
            stripped = {k.removeprefix("module."): v for k, v in state.items()}
            try:
                model.load_state_dict(stripped, strict=True)
            except RuntimeError as exc:
                raise FreezeError(f"checkpoint does not match ml/league_model.py build_model(): {exc}") from exc
        count = sum(int(p.numel()) for p in model.parameters())
        mode = "build_model_strict"
    else:
        count = sum(int(t.numel()) for t in state.values() if torch.is_tensor(t))
        mode = "state_dict_sum"

    if count <= 0:
        raise FreezeError(f"checkpoint has invalid parameter count: {count}")
    if count >= max_parameters:
        raise FreezeError(f"parameter count {count} violates limit < {max_parameters}")
    return count, mode


def _remove_readonly(func, path, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _resolve_default_config(repo_root: Path) -> Path | None:
    candidates = [
        repo_root / "ml" / "configs" / "ablation_4_league_final.yaml",
        repo_root / "ml" / "configs" / "ablation_4.yaml",
        repo_root / "ml" / "configs" / "ablation4.yaml",
        repo_root / "ml" / "configs" / "final.yaml",
    ]
    for path in candidates:
        if path.is_file():
            return path
    configs_dir = repo_root / "ml" / "configs"
    if configs_dir.is_dir():
        yamls = sorted(configs_dir.glob("*.yaml"))
        if yamls:
            return yamls[-1]
    return None


def freeze_release(
    tag: str,
    checkpoint: Path | str,
    config: Path | str | None = None,
    *,
    repo_root: Path | str | None = None,
    out_root: Path | str | None = None,
    force: bool = False,
    require_torch: bool = False,
) -> dict[str, Any]:
    """Create stable_release/<tag>/ with model.pt, config.yaml, state_schema.json, and manifest.json."""
    if not TAG_RE.match(tag):
        raise FreezeError(
            f"invalid release tag {tag!r}: use 1-64 alphanumeric characters, dots, underscores, or hyphens"
        )

    repo = Path(repo_root).resolve() if repo_root else REPO_ROOT
    release_root = Path(out_root).resolve() if out_root else (repo / "stable_release")
    target_dir = release_root / tag

    if target_dir.exists() and not force:
        raise FreezeError(
            f"refusing to overwrite existing frozen release at {target_dir}; pass --force to replace it"
        )

    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = (repo / ckpt_path).resolve()
    if not ckpt_path.is_file():
        raise FreezeError(f"missing checkpoint file: {ckpt_path}")

    schema_path = repo / "contracts" / "state_schema.json"
    if not schema_path.is_file():
        raise FreezeError(f"missing canonical state schema: {schema_path}")
    schema_data = json.loads(schema_path.read_text(encoding="utf-8"))
    schema_cap = int(schema_data["model_constraints"]["max_parameters"])
    max_parameters = min(schema_cap, HARD_PARAMETER_CAP)

    config_path: Path | None
    if config is not None:
        config_path = Path(config)
        if not config_path.is_absolute():
            config_path = (repo / config_path).resolve()
        if not config_path.is_file():
            raise FreezeError(f"missing config file: {config_path}")
    else:
        config_path = _resolve_default_config(repo)

    param_count, param_mode = inspect_checkpoint(
        ckpt_path,
        repo,
        max_parameters=max_parameters,
        require_torch=require_torch,
    )

    release_root.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{tag}_staging_", dir=str(release_root)))
    try:
        dst_model = staging_dir / "model.pt"
        dst_schema = staging_dir / "state_schema.json"
        dst_config = staging_dir / "config.yaml"
        dst_manifest = staging_dir / "manifest.json"

        shutil.copy2(ckpt_path, dst_model)
        shutil.copy2(schema_path, dst_schema)
        if config_path is not None:
            shutil.copy2(config_path, dst_config)
            source_config_str = _rel_or_abs(repo, config_path)
        else:
            dst_config.write_text(
                "# Auto-generated release metadata config (no --config YAML was supplied).\n"
                f"release_tag: {tag}\n"
                f"schema_version: {schema_data.get('version', '1.0.0')}\n",
                encoding="utf-8",
            )
            source_config_str = "generated_default"

        created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        git_info = git_metadata(repo)
        manifest: dict[str, Any] = {
            "tag": tag,
            "created_at_utc": created_utc,
            "git_sha": git_info["git_sha"],
            "git_branch": git_info["git_branch"],
            "git_dirty": git_info["git_dirty"],
            "schema_version": schema_data.get("version", "1.0.0"),
            "parameter_count": param_count,
            "parameter_cap": max_parameters,
            "parameter_verification": param_mode,
            "checkpoint_sha256": sha256_file(dst_model),
            "checkpoint_bytes": dst_model.stat().st_size,
            "config_sha256": sha256_file(dst_config),
            "schema_sha256": sha256_file(dst_schema),
            "source_checkpoint": _rel_or_abs(repo, ckpt_path),
            "source_config": source_config_str,
            "files": [
                "model.pt",
                "config.yaml",
                "state_schema.json",
                "manifest.json",
            ],
        }
        dst_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        if target_dir.exists():
            shutil.rmtree(target_dir, onerror=_remove_readonly)
        staging_dir.rename(target_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return manifest


def _rel_or_abs(repo: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze an immutable model snapshot under stable_release/<tag>/."
    )
    parser.add_argument("--tag", required=True, help="Release tag name, e.g. v4-frozen")
    parser.add_argument("--checkpoint", required=True, help="Path to the .pt checkpoint to freeze")
    parser.add_argument("--config", default=None, help="Path to the training YAML config")
    parser.add_argument("--repo-root", default=None, help="Repository root override")
    parser.add_argument("--out-root", default=None, help="Output root override (default: stable_release)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Explicitly overwrite an existing frozen release directory",
    )
    parser.add_argument(
        "--require-torch",
        action="store_true",
        help="Fail if PyTorch is unavailable to verify parameter_count",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = freeze_release(
            tag=args.tag,
            checkpoint=args.checkpoint,
            config=args.config,
            repo_root=args.repo_root,
            out_root=args.out_root,
            force=args.force,
            require_torch=args.require_torch,
        )
    except FreezeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
