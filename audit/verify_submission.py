"""Audit a submission against the PS-AI-02 contract.

Checks the parameter cap, ml/ and serve/ for gameplay rules, external AI APIs,
and pretrained gameplay weights, CPU p95 over 500 forwards, and a 60 second
blank-weight train that must lower loss. Writes the benchmark report from W&B
CSV logs. A cell with no logged value is the word missing.

ml/model.py must define build_model() -> nn.Module, or build_model(cfg, ...)
where cfg is loaded from ml/configs/base.yaml (or configs/base.yaml).
forward(spatial, global_vector) uses the schema shapes and returns either a dict
or a tuple/list in the order card_logits, zone_logits, win_logit, enemy_elixir.
zone_logits may be [B, zones] or per card [B, cards, zones].
The checkpoint is a state_dict for that module.
"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import inspect
import io
import json
import math
import re
import sys
import time
from pathlib import Path


# Vendor names are split so tests/test_no_forbidden.py does not flag the deny-list itself.
_OA = "open" + "ai"
_AN = "anth" + "ropic"


class AuditError(Exception):
    """One check failed. The message is printed as-is."""


DEFAULT_MODEL, FALLBACK_MODEL = "ml/model.py", "ml/league_model.py"
CONFIG_PATHS = (Path("ml") / "configs" / "base.yaml", Path("configs") / "base.yaml")


class SubmissionVerifier:
    """Run the submission checks. Methods are static so the script stays one class."""

    PARAMETER_CAP = 10_000_000
    P95_BUDGET_MS = 15.0
    SMOKE_SECONDS = 60.0
    FORWARD_PASSES = 500
    WARMUP_PASSES = 10

    FORBIDDEN_MODULES = (
        _OA,
        _AN,
        "cohere",
        "groq",
        "mistralai",
        "together",
        "replicate",
        "google.generativeai",
        "google.genai",
        "vertexai",
        "huggingface_hub",
        "transformers",
        "langchain",
        "langchain_" + _OA,
        "langchain_" + _AN,
        "langchain_community",
    )
    API_HOSTS = (
        f"api.{_OA}.com",
        f"api.{_AN}.com",
        "generativelanguage.googleapis.com",
        "api.groq.com",
        "api.cohere.ai",
        "api.cohere.com",
        "api.together.xyz",
        "api.together.ai",
        "api.replicate.com",
        "api.mistral.ai",
        "api.deepseek.com",
        "openrouter.ai",
        "api.perplexity.ai",
        "inference.huggingface.co",
        "api-inference.huggingface.co",
        "bedrock-runtime",
    )
    WEIGHT_URL = re.compile(r"https?://\S+\.(?:pt|pth|ckpt|safetensors|onnx|bin)\b", re.IGNORECASE)
    PRETRAINED_TEXT = re.compile(r"(?i)pretrained\s*[:=]\s*(true|yes|on)\b")
    FROM_PRETRAINED_TEXT = re.compile(r"from_pretrained\s*\(")
    CARD_NAMES = frozenset(
        {"knight", "archers", "giant", "musketeer", "valkyrie", "minions", "fireball", "arrows"}
    )
    SITUATION_NAMES = frozenset(
        {
            "enemy_at_bridge",
            "at_bridge",
            "bridge",
            "bridge_spam",
            "beatdown",
            "spell_cycle",
            "counter_push",
        }
    )
    ACTION_NAMES = frozenset(
        {"action", "card", "choice", "play", "selected", "selected_card", "card_name", "drop"}
    )
    PLAY_RE = re.compile(
        r"^(play|should_play|deploy|drop)_(knight|archers|giant|musketeer|valkyrie|minions|fireball|arrows)$",
        re.IGNORECASE,
    )
    POLICY_TOKENS = ("logit", "q_value", "preference", "policy", "action_score")
    FORBIDDEN_CALLS = {
        "torch.hub.load",
        "torch.hub.load_state_dict_from_url",
        "torch.utils.model_zoo.load_url",
    }
    RUNS = (
        "Random",
        "Scripted",
        "Ablation 1",
        "Ablation 2",
        "Ablation 3",
        "Ablation 4",
        "Final Checkpoint",
    )
    METRICS = ("win_rate", "mean_return", "episodes")
    METRIC_ALIASES = {
        "win_rate": ("win_rate", "winrate"),
        "mean_return": ("mean_return", "mean_reward", "avg_return"),
        "episodes": ("episodes", "episode_count", "n_episodes", "games"),
    }
    NAME_COLUMNS = frozenset({"name", "run", "run_name", "id"})
    EMPTY_CELLS = frozenset({"", "nan", "none", "null", "na", "n/a"})
    CONFIG_SUFFIXES = {".yml", ".yaml", ".json", ".toml", ".cfg", ".ini", ".txt", ".md"}
    OUTPUT_KEYS = ("card_logits", "zone_logits", "win_logit", "enemy_elixir")

    @staticmethod
    def main(argv: list[str] | None = None) -> int:
        args = SubmissionVerifier.parse_args(sys.argv[1:] if argv is None else argv)
        repo = SubmissionVerifier.repo_root_from(args.repo_root)
        schema_path = Path(__file__).resolve().parents[1] / "contracts" / "state_schema.json"
        failures: list[str] = []
        measured: dict[str, str | None] = {
            "parameter_count": None,
            "p95_latency_ms": None,
            "smoke_loss_start": None,
            "smoke_loss_end": None,
        }
        try:
            contract = SubmissionVerifier.load_contract(schema_path)
        except AuditError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        checkpoint = SubmissionVerifier.resolve_path(repo, args.checkpoint)
        logs = Path(args.logs).resolve() if args.logs else (repo / "audit" / "logs")
        report_path = Path(args.report).resolve() if args.report else (repo / "audit" / "BENCHMARK_REPORT.md")
        explicit_model = args.model is not None  # an explicit --model is never second-guessed
        model_path = SubmissionVerifier.resolve_path(repo, args.model or DEFAULT_MODEL)
        fallback_path = None if explicit_model else SubmissionVerifier.resolve_path(repo, FALLBACK_MODEL)

        if not checkpoint.is_file():
            failures.append(f"missing checkpoint: {checkpoint.as_posix()}")
        if not model_path.is_file():
            failures.append(f"missing model module: {model_path}")
        failures.extend(SubmissionVerifier.scan(repo))
        table, source, log_failures = SubmissionVerifier.load_wandb(logs)
        if source != "missing":
            source = SubmissionVerifier._relative(repo, logs)  # no local absolute path in the committed report
        failures.extend(log_failures)

        if checkpoint.is_file() and model_path.is_file():
            SubmissionVerifier._run_model_checks(
                repo, checkpoint, contract, args.smoke_seconds, failures, measured, model_path, fallback_path
            )

        note_path = logs / "NOTE.md" if logs.is_dir() else None
        note = note_path.read_text(encoding="utf-8").strip() if note_path and note_path.is_file() else None
        latency_path = logs / "LATENCY.md" if logs.is_dir() else None
        latency = latency_path.read_text(encoding="utf-8").strip() if latency_path and latency_path.is_file() else None
        text = SubmissionVerifier.render_report(table, source, measured, note, latency)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
        print(f"report: {report_path}")
        for msg in failures:
            print(f"ERROR: {msg}", file=sys.stderr)
        return 1 if failures else 0

    @staticmethod
    def _run_model_checks(
        repo, checkpoint, contract, smoke_seconds, failures, measured, model_file=None, fallback_file=None
    ) -> None:
        try:
            torch, nn, functional = SubmissionVerifier.import_torch()
            try:
                model, build = SubmissionVerifier.load_model(repo, checkpoint, torch, nn, model_file)
            except AuditError as exc:
                # No --model given and the default module's state_dict does not fit (e.g. a league checkpoint):
                # try the league architecture before calling the submission broken.
                if (
                    fallback_file is None
                    or not Path(fallback_file).is_file()
                    or not str(exc).startswith("checkpoint does not match build_model()")
                ):
                    raise
                print(f"note: checkpoint does not fit {Path(model_file).name}; retrying with {Path(fallback_file).name}")
                try:
                    model, build = SubmissionVerifier.load_model(repo, checkpoint, torch, nn, fallback_file)
                except AuditError as exc2:
                    first = str(exc).splitlines()[0] if str(exc) else "checkpoint does not match build_model()"
                    raise AuditError(f"{first} ({Path(model_file).name}); fallback {Path(fallback_file).name}: {exc2}") from exc2
        except AuditError as exc:
            failures.append(str(exc))
            return

        count = SubmissionVerifier.parameter_count(model)
        measured["parameter_count"] = str(count)
        print(f"parameter_count: {count}")
        if not count < contract["max_parameters"]:
            failures.append(f"parameter_count {count} is not < {contract['max_parameters']}")

        try:
            p95 = SubmissionVerifier.benchmark_latency(model, torch, contract)
        except AuditError as exc:
            failures.append(str(exc))
        else:
            measured["p95_latency_ms"] = repr(p95)
            print(f"p95_latency_ms: {p95!r}")
            print(f"forward_passes: {SubmissionVerifier.FORWARD_PASSES}")
            if not p95 < contract["p95_budget_ms"]:
                failures.append(f"p95 latency {p95!r} ms is not < {contract['p95_budget_ms']} ms")

        try:
            blank = SubmissionVerifier.call_build(build, nn, SubmissionVerifier.load_build_config(repo))
            start, end, steps = SubmissionVerifier.smoke_train(
                blank, torch, functional, contract, smoke_seconds
            )
        except AuditError as exc:
            failures.append(str(exc))
            return
        measured["smoke_loss_start"] = repr(start)
        measured["smoke_loss_end"] = repr(end)
        print(f"smoke_loss_start: {start!r}")
        print(f"smoke_loss_end: {end!r}")
        print(f"smoke_steps: {steps}")
        print(f"smoke_seconds: {smoke_seconds}")
        if steps < 1:
            failures.append("smoke training completed 0 steps")
        elif not end < start:
            failures.append(f"smoke training did not reduce loss (start={start!r} end={end!r})")

    @staticmethod
    def parse_args(argv: list[str]) -> argparse.Namespace:
        parser = argparse.ArgumentParser(description="Audit a PS-AI-02 submission.")
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument(
            "--model",
            default=None,
            help=f"module defining build_model(), relative to the repo root (default {DEFAULT_MODEL}, "
            f"falling back to {FALLBACK_MODEL} when the checkpoint is a league checkpoint)",
        )
        parser.add_argument("--repo-root", default=None)
        parser.add_argument("--logs", default=None)
        parser.add_argument("--report", default=None)
        parser.add_argument("--smoke-seconds", type=float, default=SubmissionVerifier.SMOKE_SECONDS)
        return parser.parse_args(argv)

    @staticmethod
    def repo_root_from(value: str | None) -> Path:
        if value:
            return Path(value).resolve()
        return Path(__file__).resolve().parents[1]

    @staticmethod
    def resolve_path(repo: Path, value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        return (repo / path).resolve()

    @staticmethod
    def load_contract(path: Path) -> dict:
        if not path.is_file():
            raise AuditError(f"missing state schema: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cap = int(data["model_constraints"]["max_parameters"])
            budget = float(data["model_constraints"]["cpu_inference_p95_ms_budget"])
            spatial = tuple(int(x) for x in data["observation_spec"]["stacked_spatial_input_shape"])
            global_dim = int(data["observation_spec"]["global_vector"]["shape"][0])
            card_n = int(data["action_spec"]["head_1_card_choice"]["choices"])
            zone_n = int(data["action_spec"]["head_2_spatial_zone"]["choices"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise AuditError(f"state schema is missing a required field: {exc}") from exc
        if len(spatial) != 3 or global_dim <= 0 or card_n <= 0 or zone_n <= 0:
            raise AuditError("state schema has an empty observation or action shape")
        # The card cap and budget are a ceiling. A tighter schema value stays in force.
        return {
            "max_parameters": min(cap, SubmissionVerifier.PARAMETER_CAP),
            "p95_budget_ms": min(budget, SubmissionVerifier.P95_BUDGET_MS),
            "spatial_shape": spatial,
            "global_dim": global_dim,
            "card_choices": card_n,
            "zone_choices": zone_n,
        }

    @staticmethod
    def parameter_count(model) -> int:
        return sum(p.numel() for p in model.parameters())

    @staticmethod
    def import_torch():
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as functional
        except ImportError as exc:
            raise AuditError("missing dependency: torch") from exc
        return torch, nn, functional

    @staticmethod
    def import_build_model(repo: Path, model_file: Path | None = None):
        path = Path(model_file) if model_file else repo / "ml" / "model.py"
        if not path.is_file():
            raise AuditError(f"missing model module: {path}")
        mod_name = f"clash_ai_ml_model_{path.stat().st_mtime_ns}_{id(path)}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise AuditError(f"missing model module: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise AuditError(f"cannot import {path}: {exc}") from exc
        build = getattr(module, "build_model", None)
        if not callable(build):
            raise AuditError(f"missing build_model() in {path}")
        return build

    @staticmethod
    def load_build_config(repo: Path):
        """ml/configs/base.yaml (else configs/base.yaml) as a dict, or None when neither exists."""
        path = next((p for p in CONFIG_PATHS if (repo / p).is_file()), None)
        if path is None:
            return None
        path = repo / path
        try:
            import yaml
        except ImportError as exc:
            raise AuditError("missing dependency: pyyaml") from exc
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AuditError(f"cannot read {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise AuditError(f"config is not a mapping: {path}")
        return data

    @staticmethod
    def _needs_config(build) -> bool:
        try:
            params = inspect.signature(build).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for p in params
        )

    @staticmethod
    def call_build(build, nn, cfg=None):
        if SubmissionVerifier._needs_config(build):
            if cfg is None:
                raise AuditError("build_model() needs a config but ml/configs/base.yaml is missing")
            call = lambda: build(cfg)  # noqa: E731
        else:
            call = build
        try:
            model = call()
        except AuditError:
            raise
        except Exception as exc:
            raise AuditError(f"build_model() failed: {exc}") from exc
        if not isinstance(model, nn.Module):
            raise AuditError("build_model() did not return an nn.Module")
        return model

    @staticmethod
    def read_checkpoint(path: Path, torch):
        """Load a checkpoint as plain weights only. A full pickle is refused, never executed."""
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise AuditError(f"cannot read checkpoint as plain weights (weights_only=True): {path}: {exc}") from exc

    @staticmethod
    def _tensor_dict(blob, torch) -> bool:
        return isinstance(blob, dict) and bool(blob) and all(torch.is_tensor(value) for value in blob.values())

    @staticmethod
    def extract_state_dict(blob, nn, torch):
        if isinstance(blob, nn.Module):
            return blob.state_dict()
        if isinstance(blob, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key not in blob:
                    continue
                inner = blob[key]
                if isinstance(inner, nn.Module):
                    return inner.state_dict()
                if SubmissionVerifier._tensor_dict(inner, torch):
                    return inner
            if SubmissionVerifier._tensor_dict(blob, torch):
                return blob
        raise AuditError("checkpoint is not a model state_dict")

    @staticmethod
    def load_model(repo: Path, checkpoint: Path, torch, nn, model_file: Path | None = None):
        if not checkpoint.is_file():
            raise AuditError(f"missing checkpoint: {checkpoint}")
        build = SubmissionVerifier.import_build_model(repo, model_file)
        model = SubmissionVerifier.call_build(build, nn, SubmissionVerifier.load_build_config(repo))
        blob = SubmissionVerifier.read_checkpoint(checkpoint, torch)
        state = SubmissionVerifier.extract_state_dict(blob, nn, torch)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError:
            stripped = {key.removeprefix("module."): value for key, value in state.items()}
            try:
                model.load_state_dict(stripped, strict=True)
            except RuntimeError as exc:
                raise AuditError(f"checkpoint does not match build_model(): {exc}") from exc
        model.cpu()
        model.eval()
        return model, build

    @staticmethod
    def benchmark_latency(model, torch, contract: dict, passes: int | None = None) -> float:
        total = SubmissionVerifier.FORWARD_PASSES if passes is None else passes
        if total < 1:
            raise AuditError("forward pass count must be at least 1")
        spatial = torch.zeros((1, *contract["spatial_shape"]), dtype=torch.float32)
        glob = torch.zeros((1, contract["global_dim"]), dtype=torch.float32)
        model.cpu()
        model.eval()
        samples: list[float] = []
        try:
            with torch.inference_mode():
                for _ in range(SubmissionVerifier.WARMUP_PASSES):
                    model(spatial, glob)
                for _ in range(total):
                    start = time.perf_counter()
                    model(spatial, glob)
                    samples.append((time.perf_counter() - start) * 1000.0)
        except AuditError:
            raise
        except Exception as exc:
            raise AuditError(f"forward() failed during the latency check: {exc}") from exc
        return SubmissionVerifier.percentile_95(samples)

    @staticmethod
    def percentile_95(samples: list[float]) -> float:
        if not samples:
            raise AuditError("missing latency samples")
        ordered = sorted(samples)
        # Nearest rank uses a measured sample.
        rank = math.ceil(0.95 * len(ordered))
        return ordered[rank - 1]

    @staticmethod
    def smoke_train(model, torch, functional, contract: dict, seconds: float):
        if SubmissionVerifier.parameter_count(model) <= 0:
            raise AuditError("blank model has no parameters")
        model.cpu()
        model.train()
        torch.manual_seed(0)
        batch = 4
        spatial = torch.randn(batch, *contract["spatial_shape"])
        glob = torch.randn(batch, contract["global_dim"])
        card_y = torch.randint(0, contract["card_choices"], (batch,))
        zone_y = torch.randint(0, contract["zone_choices"], (batch,))
        win_y = torch.randint(0, 2, (batch,), dtype=torch.float32)
        elixir_y = torch.rand(batch) * 10.0
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)

        def loss_value():
            try:
                out = model(spatial, glob)
            except Exception as exc:
                raise AuditError(f"smoke forward failed: {exc}") from exc
            out = SubmissionVerifier.normalize_outputs(out)
            win = out["win_logit"]
            elixir = out["enemy_elixir"]
            if win.ndim == 2 and win.shape[-1] == 1:
                win = win.squeeze(-1)
            if elixir.ndim == 2 and elixir.shape[-1] == 1:
                elixir = elixir.squeeze(-1)
            try:
                zone = SubmissionVerifier.zone_for_card(out["zone_logits"], card_y)
                return (
                    functional.cross_entropy(out["card_logits"], card_y)
                    + functional.cross_entropy(zone, zone_y)
                    + functional.binary_cross_entropy_with_logits(win, win_y)
                    + functional.mse_loss(elixir, elixir_y)
                )
            except Exception as exc:
                raise AuditError(f"smoke loss failed: {exc}") from exc

        loss_start_t = loss_value()
        loss_start = float(loss_start_t.detach())
        deadline = time.perf_counter() + seconds
        steps = 0
        while time.perf_counter() < deadline:
            opt.zero_grad(set_to_none=True)
            loss = loss_value()
            try:
                loss.backward()
            except RuntimeError as exc:
                raise AuditError(f"smoke backward failed: {exc}") from exc
            opt.step()
            steps += 1
        loss_end = float(loss_value().detach())
        return loss_start, loss_end, steps

    @staticmethod
    def normalize_outputs(out) -> dict:
        """Accept a dict, or a tuple/list in OUTPUT_KEYS order (extra items are ignored)."""
        keys = SubmissionVerifier.OUTPUT_KEYS
        if isinstance(out, (tuple, list)):
            if len(out) < len(keys):
                raise AuditError(
                    f"forward() returned {len(out)} outputs; expected {len(keys)}: " + ", ".join(keys)
                )
            return dict(zip(keys, out))
        if not isinstance(out, dict):
            raise AuditError("forward() must return a dict or tuple of " + ", ".join(keys))
        missing = [key for key in keys if key not in out]
        if missing:
            raise AuditError("forward() is missing keys: " + ", ".join(missing))
        return out

    @staticmethod
    def zone_for_card(zone_logits, card_y):
        """Per-card zone logits [B, cards, zones] -> the target card's row [B, zones]."""
        if zone_logits.ndim != 3:
            return zone_logits
        index = card_y.view(-1, 1, 1).expand(-1, 1, zone_logits.shape[-1])
        return zone_logits.gather(1, index).squeeze(1)

    @staticmethod
    def scan(repo: Path) -> list[str]:
        failures: list[str] = []
        for name in ("ml", "serve"):
            root = repo / name
            if not root.is_dir():
                failures.append(f"missing directory: {root}")
                continue
            files = SubmissionVerifier._python_files(root)
            if not files:
                failures.append(f"missing Python sources under {root}")
                continue
            for path in files:
                failures.extend(SubmissionVerifier._scan_python(repo, path))
            for path in SubmissionVerifier._config_files(root):
                failures.extend(SubmissionVerifier._scan_config(repo, path))
        return failures

    @staticmethod
    def _python_files(root: Path) -> list[Path]:
        return sorted(
            path for path in root.rglob("*.py") if "__pycache__" not in path.parts and path.is_file()
        )

    @staticmethod
    def _config_files(root: Path) -> list[Path]:
        found = []
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() in SubmissionVerifier.CONFIG_SUFFIXES:
                found.append(path)
        return sorted(found)

    @staticmethod
    def _relative(repo: Path, path: Path) -> str:
        try:
            return path.resolve().relative_to(repo.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    @staticmethod
    def _read_text(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeError as exc:
            raise AuditError(f"cannot read {path}: {exc}") from exc

    @staticmethod
    def _scan_python(repo: Path, path: Path) -> list[str]:
        rel = SubmissionVerifier._relative(repo, path)
        try:
            source = SubmissionVerifier._read_text(path)
        except AuditError as exc:
            return [str(exc)]
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            return [f"cannot parse {rel}: {exc}"]
        hits = []
        hits.extend(SubmissionVerifier._import_hits(tree, rel))
        hits.extend(SubmissionVerifier._pretrained_hits(tree, rel))
        hits.extend(SubmissionVerifier._gameplay_hits(tree, rel))
        hits.extend(SubmissionVerifier._url_hits(source, rel))
        return hits

    @staticmethod
    def _scan_config(repo: Path, path: Path) -> list[str]:
        rel = SubmissionVerifier._relative(repo, path)
        try:
            source = SubmissionVerifier._read_text(path)
        except AuditError as exc:
            return [str(exc)]
        hits = SubmissionVerifier._url_hits(source, rel)
        for line_no, line in enumerate(source.splitlines(), start=1):
            if SubmissionVerifier.PRETRAINED_TEXT.search(line) or SubmissionVerifier.FROM_PRETRAINED_TEXT.search(line):
                hits.append(f"pretrained gameplay weights in {rel}:{line_no}: {line.strip()}")
        return hits

    @staticmethod
    def _forbidden_module(name: str | None) -> bool:
        if not name:
            return False
        for banned in SubmissionVerifier.FORBIDDEN_MODULES:
            if name == banned or name.startswith(banned + "."):
                return True
        return False

    @staticmethod
    def _dotted_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = SubmissionVerifier._dotted_name(node.value)
            if base is None:
                return None
            return f"{base}.{node.attr}"
        return None

    @staticmethod
    def _import_hits(tree: ast.AST, rel: str) -> list[str]:
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if SubmissionVerifier._forbidden_module(alias.name):
                        hits.append(f"external AI API in {rel}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if SubmissionVerifier._forbidden_module(module):
                    hits.append(f"external AI API in {rel}:{node.lineno}: from {module}")
                else:
                    for alias in node.names:
                        joined = f"{module}.{alias.name}" if module else alias.name
                        if SubmissionVerifier._forbidden_module(joined):
                            hits.append(f"external AI API in {rel}:{node.lineno}: from {joined}")
            elif isinstance(node, ast.Call):
                called = SubmissionVerifier._dotted_name(node.func)
                if called in {"importlib.import_module", "__import__"} and node.args:
                    arg = node.args[0]
                    if isinstance(arg, ast.Constant) and SubmissionVerifier._forbidden_module(str(arg.value)):
                        hits.append(f"external AI API in {rel}:{node.lineno}: {called}({arg.value})")
        return hits

    @staticmethod
    def _pretrained_hits(tree: ast.AST, rel: str) -> list[str]:
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "pretrained" and SubmissionVerifier._is_true(node.value):
                        hits.append(f"pretrained gameplay weights in {rel}:{node.lineno}: pretrained = True")
            if not isinstance(node, ast.Call):
                continue
            called = SubmissionVerifier._dotted_name(node.func) or ""
            short = called.split(".")[-1]
            if called in SubmissionVerifier.FORBIDDEN_CALLS or short in {"from_pretrained", "load_state_dict_from_url"}:
                hits.append(f"pretrained gameplay weights in {rel}:{node.lineno}: {called or short}")
            for keyword in node.keywords:
                if keyword.arg == "pretrained" and SubmissionVerifier._is_true(keyword.value):
                    hits.append(f"pretrained gameplay weights in {rel}:{node.lineno}: pretrained=True")
                elif keyword.arg == "weights" and not SubmissionVerifier._is_none(keyword.value):
                    hits.append(f"pretrained gameplay weights in {rel}:{node.lineno}: weights=")
        return hits

    @staticmethod
    def _is_true(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and node.value is True

    @staticmethod
    def _is_none(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and node.value is None

    @staticmethod
    def _card_string(node: ast.AST | None) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.strip().lower()
            if text in SubmissionVerifier.CARD_NAMES:
                return text
        return None

    @staticmethod
    def _is_mask_value(node: ast.AST) -> bool:
        # -1e9 and -inf are the legality mask from the state contract.
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = node.operand
            if isinstance(operand, ast.Constant) and isinstance(operand.value, (int, float)):
                return operand.value >= 1e8
            if isinstance(operand, ast.Call) and SubmissionVerifier._dotted_name(operand.func) == "float":
                if operand.args and isinstance(operand.args[0], ast.Constant):
                    return str(operand.args[0].value).lower() in {"inf", "-inf"}
        if isinstance(node, ast.Constant) and isinstance(node.value, float) and math.isinf(node.value) and node.value < 0:
            return True
        return False

    @staticmethod
    def _mentions_situation(node: ast.AST) -> bool:
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and child.id.lower() in SubmissionVerifier.SITUATION_NAMES:
                return True
            if isinstance(child, ast.Constant) and isinstance(child.value, str):
                if child.value.strip().lower() in SubmissionVerifier.SITUATION_NAMES:
                    return True
        return False

    @staticmethod
    def _policy_target(target: ast.AST) -> bool:
        names: list[str] = []
        current = target
        while isinstance(current, (ast.Subscript, ast.Attribute)):
            if isinstance(current, ast.Attribute):
                names.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            names.append(current.id)
        blob = ".".join(reversed(names)).lower()
        return any(token in blob for token in SubmissionVerifier.POLICY_TOKENS)

    @staticmethod
    def _positive_number(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and node.value > 0

    @staticmethod
    def _gameplay_hits(tree: ast.AST, rel: str) -> list[str]:
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and SubmissionVerifier.PLAY_RE.match(node.name):
                hits.append(f"gameplay rule in {rel}:{node.lineno}: {node.name}")
            if isinstance(node, ast.Call):
                called = SubmissionVerifier._dotted_name(node.func) or ""
                short = called.split(".")[-1]
                if SubmissionVerifier.PLAY_RE.match(short):
                    hits.append(f"gameplay rule in {rel}:{node.lineno}: {short}")
            if isinstance(node, ast.Dict):
                hits.extend(SubmissionVerifier._dict_rule_hits(node, rel))
            if isinstance(node, ast.IfExp) and SubmissionVerifier._mentions_situation(node.test):
                for branch in (node.body, node.orelse):
                    card = SubmissionVerifier._card_string(branch)
                    if card:
                        hits.append(f"gameplay rule in {rel}:{node.lineno}: {card}")
            if isinstance(node, ast.If) and SubmissionVerifier._mentions_situation(node.test):
                statements = list(node.body)
                for stmt in node.orelse:
                    if not isinstance(stmt, ast.If):
                        statements.append(stmt)
                for stmt in statements:
                    hits.extend(SubmissionVerifier._body_rule_hits(stmt, rel))
        return hits

    @staticmethod
    def _dict_rule_hits(node: ast.Dict, rel: str) -> list[str]:
        hits = []
        for key, value in zip(node.keys, node.values):
            if key is None or value is None:
                continue
            situation = isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.strip().lower() in SubmissionVerifier.SITUATION_NAMES
            card = SubmissionVerifier._card_string(value)
            if situation and card:
                hits.append(f"gameplay rule in {rel}:{node.lineno}: {key.value} -> {card}")
        return hits

    @staticmethod
    def _body_rule_hits(stmt: ast.stmt, rel: str) -> list[str]:
        if isinstance(stmt, ast.Assign) and SubmissionVerifier._is_mask_value(stmt.value):
            return []
        hits = []
        if isinstance(stmt, ast.Return):
            card = SubmissionVerifier._card_string(stmt.value)
            if card:
                hits.append(f"gameplay rule in {rel}:{stmt.lineno}: return {card}")
        if isinstance(stmt, ast.Assign):
            card = SubmissionVerifier._card_string(stmt.value)
            named = any(isinstance(target, ast.Name) and target.id.lower() in SubmissionVerifier.ACTION_NAMES for target in stmt.targets)
            if card and named:
                hits.append(f"gameplay rule in {rel}:{stmt.lineno}: assign {card}")
            if any(SubmissionVerifier._policy_target(target) for target in stmt.targets) and SubmissionVerifier._positive_number(stmt.value):
                hits.append(f"gameplay rule in {rel}:{stmt.lineno}: logit boost")
        if isinstance(stmt, ast.AugAssign) and SubmissionVerifier._policy_target(stmt.target) and SubmissionVerifier._positive_number(stmt.value):
            hits.append(f"gameplay rule in {rel}:{stmt.lineno}: logit boost")
        return hits

    @staticmethod
    def _url_hits(source: str, rel: str) -> list[str]:
        hits = []
        for line_no, line in enumerate(source.splitlines(), start=1):
            lower = line.lower()
            for host in SubmissionVerifier.API_HOSTS:
                if host in lower:
                    hits.append(f"external AI API in {rel}:{line_no}: {host}")
                    break
            match = SubmissionVerifier.WEIGHT_URL.search(line)
            if match:
                hits.append(f"pretrained gameplay weights in {rel}:{line_no}: {match.group(0)}")
        return hits

    @staticmethod
    def normalize_run(name: str) -> str:
        text = name.strip().lower().replace("_", " ").replace("-", " ")
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"([a-z])(\d+)$", r"\1 \2", text)
        text = text.replace("finalcheckpoint", "final checkpoint")
        if text == "final":
            text = "final checkpoint"
        return text

    @staticmethod
    def metric_for_column(header: str) -> str | None:
        key = header.strip().lower()
        suffix = key.split("/")[-1].strip()
        for metric, aliases in SubmissionVerifier.METRIC_ALIASES.items():
            if key in aliases or suffix in aliases:
                return metric
        return None

    @staticmethod
    def load_wandb(logs: Path) -> tuple[dict[str, dict[str, str]], str, list[str]]:
        if not logs.exists():
            return {}, "missing", [f"missing W&B CSV logs: {logs}"]
        if logs.is_file():
            files = [logs] if logs.suffix.lower() == ".csv" else []
        else:
            files = sorted(path for path in logs.rglob("*.csv") if path.is_file())
        if not files:
            return {}, "missing", [f"missing W&B CSV logs: {logs}"]

        required = {SubmissionVerifier.normalize_run(run): run for run in SubmissionVerifier.RUNS}
        table: dict[str, dict[str, str]] = {run: {} for run in SubmissionVerifier.RUNS}
        seen: set[str] = set()
        failures: list[str] = []
        for path in files:
            try:
                text = path.read_text(encoding="utf-8-sig")
            except UnicodeError as exc:
                failures.append(f"cannot read W&B CSV {path}: {exc}")
                continue
            reader = csv.DictReader(io.StringIO(text))
            if not reader.fieldnames:
                failures.append(f"W&B CSV has no header: {path}")
                continue
            fields = [field for field in reader.fieldnames if field]
            name_field = next((field for field in fields if field.strip().lower() in SubmissionVerifier.NAME_COLUMNS), None)
            metric_fields = []
            for field in fields:
                metric = SubmissionVerifier.metric_for_column(field)
                if metric is not None:
                    metric_fields.append((field, metric))
            stem_run = SubmissionVerifier.normalize_run(path.stem)
            for row in reader:
                if name_field:
                    raw_name = (row.get(name_field) or "").strip()
                    if not raw_name:
                        continue
                    key = SubmissionVerifier.normalize_run(raw_name)
                else:
                    key = stem_run
                display = required.get(key)
                if display is None:
                    continue
                seen.add(display)
                for field, metric in metric_fields:
                    raw = (row.get(field) or "").strip()
                    if raw.lower() in SubmissionVerifier.EMPTY_CELLS:
                        continue
                    # The last logged token is copied as written.
                    table[display][metric] = raw
        for run in SubmissionVerifier.RUNS:
            if run not in seen:
                failures.append(f"missing W&B row for {run}")
                continue
            for metric in SubmissionVerifier.METRICS:
                if metric not in table[run]:
                    failures.append(f"missing W&B metric {run} {metric}")
        source = str(logs) if seen else "missing"
        return table, source, failures

    @staticmethod
    def render_report(
        table: dict[str, dict[str, str]],
        source: str,
        measured: dict[str, str | None],
        note: str | None = None,
        latency: str | None = None,
    ) -> str:
        lines = ["# Benchmark report", ""]
        lines.append("| Run | " + " | ".join(SubmissionVerifier.METRICS) + " |")
        lines.append("| --- | " + " | ".join("---" for _ in SubmissionVerifier.METRICS) + " |")
        for run in SubmissionVerifier.RUNS:
            cells = []
            for metric in SubmissionVerifier.METRICS:
                value = table.get(run, {}).get(metric)
                cells.append(value if value else "missing")
            lines.append(f"| {run} | " + " | ".join(cells) + " |")
        lines.append("")
        if note:
            lines.extend([note, ""])
        lines.append(f"Source: {source}")
        lines.append("")
        lines.append("## This run")
        lines.append("")
        lines.append("| Check | Value |")
        lines.append("| --- | --- |")
        for key in ("parameter_count", "p95_latency_ms", "smoke_loss_start", "smoke_loss_end"):
            value = measured.get(key)
            lines.append(f"| {key} | {value if value else 'missing'} |")
        lines.append("")
        if latency:  # hand-written latency text from audit/logs/LATENCY.md
            lines.extend([latency, ""])
        return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(SubmissionVerifier.main())
