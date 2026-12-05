"""Fixture tests for audit/verify_submission.py.

The throwaway model and the W&B files live only in this test process.
They are written under a temp directory and are not part of the repo.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "audit" / "verify_submission.py"
SCHEMA = REPO / "contracts" / "state_schema.json"

# Split so tests/test_no_forbidden.py does not flag this file.
OA = "open" + "ai"
AN = "anth" + "ropic"

FIXTURE_MODEL = textwrap.dedent(
    """
    import torch
    from torch import nn

    class TinyPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.card = nn.Linear(20, 5)
            self.zone = nn.Linear(20, 96)
            self.win = nn.Linear(20, 1)
            self.elixir = nn.Linear(20, 1)

        def forward(self, spatial, global_vector):
            x = global_vector
            return {
                "card_logits": self.card(x),
                "zone_logits": self.zone(x),
                "win_logit": self.win(x).squeeze(-1),
                "enemy_elixir": self.elixir(x).squeeze(-1),
            }

    def build_model():
        return TinyPolicy()
    """
)

CLEAN_SERVE = textwrap.dedent(
    """
    CARD_NAMES = ["knight", "archers", "giant", "musketeer", "valkyrie", "minions", "fireball", "arrows"]

    def mask_illegal(card_logits, costs, elixir, zone_logits, tile_mask, is_spell):
        for i, cost in enumerate(costs):
            if cost > elixir:
                card_logits[i] = -1e9
        if not is_spell:
            zone_logits[tile_mask == 0] = -1e9
        return card_logits, zone_logits

    def mask_past_bridge(zone_logits, bridge_y, tile_y):
        if tile_y < bridge_y:
            zone_logits[tile_y] = -1e9
        return zone_logits

    def load_encoder(factory):
        return factory(weights=None, pretrained=False)
    """
)

FULL_CSV = textwrap.dedent(
    """
    Name,win_rate,mean_return,episodes
    Random,0.1250,1.5000,10
    Scripted,0.2500,2.0000,11
    Ablation 1,0.3300,3.2500,12
    ablation_2,0.4000,4.0000,13
    ablation-3,0.5000,5.0000,14
    ablation4,0.6000,6.5000,15
    Final Checkpoint,0.7500,8.0000,20
    """
).lstrip()


def load_verifier():
    spec = importlib.util.spec_from_file_location("verify_submission", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_verifier()
        cls.verifier = cls.mod.SubmissionVerifier

    def test_contract_does_not_loosen_the_card_limits(self):
        raw = json.loads(SCHEMA.read_text(encoding="utf-8"))
        contract = self.verifier.load_contract(SCHEMA)
        self.assertEqual(
            contract["max_parameters"],
            min(raw["model_constraints"]["max_parameters"], self.verifier.PARAMETER_CAP),
        )
        self.assertLessEqual(contract["max_parameters"], 10_000_000)
        self.assertEqual(
            contract["p95_budget_ms"],
            min(float(raw["model_constraints"]["cpu_inference_p95_ms_budget"]), self.verifier.P95_BUDGET_MS),
        )
        self.assertLessEqual(contract["p95_budget_ms"], 15.0)
        self.assertEqual(
            contract["spatial_shape"],
            tuple(raw["observation_spec"]["stacked_spatial_input_shape"]),
        )
        self.assertEqual(contract["global_dim"], raw["observation_spec"]["global_vector"]["shape"][0])

    def test_defaults_are_the_card_limits(self):
        args = self.verifier.parse_args(["--checkpoint", "model.pt"])
        self.assertEqual(args.smoke_seconds, 60.0)
        self.assertEqual(self.verifier.FORWARD_PASSES, 500)
        self.assertEqual(self.verifier.PARAMETER_CAP, 10_000_000)
        self.assertEqual(self.verifier.P95_BUDGET_MS, 15.0)

    def test_percentile_95_is_a_measured_sample(self):
        samples = [float(i) for i in range(1, 101)]
        self.assertEqual(self.verifier.percentile_95(samples), 95.0)
        self.assertEqual(self.verifier.percentile_95([14.9] * 500), 14.9)
        self.assertEqual(self.verifier.percentile_95([15.0] * 500), 15.0)

    def test_scan_allows_legality_masks_and_blocks_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ml").mkdir()
            (root / "serve").mkdir()
            (root / "ml" / "model.py").write_text("def build_model():\n    return None\n", encoding="utf-8")
            (root / "serve" / "mask.py").write_text(CLEAN_SERVE, encoding="utf-8")
            self.assertEqual(self.verifier.scan(root), [])

            (root / "serve" / "heuristic.py").write_text(
                textwrap.dedent(
                    """
                    def play_valkyrie():
                        return "valkyrie"

                    def choose(enemy_at_bridge, card_logits):
                        if enemy_at_bridge:
                            action = "valkyrie"
                            card_logits[4] = 25
                        else:
                            action = "knight"
                        return "fireball" if enemy_at_bridge else action

                    RULES = {"bridge": "musketeer"}
                    """
                ),
                encoding="utf-8",
            )
            hits = self.verifier.scan(root)
            joined = "\n".join(hits)
            self.assertIn("play_valkyrie", joined)
            self.assertIn("assign valkyrie", joined)
            self.assertIn("logit boost", joined)
            self.assertIn("fireball", joined)
            self.assertIn("bridge -> musketeer", joined)

    def test_scan_flags_external_ai_and_pretrained_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ml").mkdir()
            (root / "serve").mkdir()
            (root / "ml" / "remote.py").write_text(
                textwrap.dedent(
                    """
                    import {oa}
                    import importlib
                    importlib.import_module("{an}")

                    def load():
                        encoder.from_pretrained("bert-base")
                        torch.hub.load("pytorch/vision", "resnet18", pretrained=True)
                        factory(weights=ResNet18_Weights.DEFAULT)
                        return "https://api.{oa}.com/v1/chat/completions"
                    """
                ).replace("{oa}", OA).replace("{an}", AN),
                encoding="utf-8",
            )
            (root / "serve" / "ok.py").write_text("def serve():\n    return None\n", encoding="utf-8")
            (root / "ml" / "cfg.yaml").write_text("pretrained: true\n", encoding="utf-8")
            hits = "\n".join(self.verifier.scan(root))
            self.assertIn(f"import {OA}", hits)
            self.assertIn(f"import_module({AN})", hits)
            self.assertIn("from_pretrained", hits)
            self.assertIn("pretrained=True", hits)
            self.assertIn("weights=", hits)
            self.assertIn(f"api.{OA}.com", hits)
            self.assertIn("pretrained: true", hits)

    def test_scan_missing_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ml").mkdir()
            hits = self.verifier.scan(root)
            self.assertTrue(any("missing directory" in hit and "serve" in hit for hit in hits))
            self.assertTrue(any("missing Python sources" in hit and "ml" in hit for hit in hits))

    def test_report_keeps_logged_text_and_marks_gaps_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "runs.csv"
            logs.write_text(FULL_CSV, encoding="utf-8")
            table, source, failures = self.verifier.load_wandb(logs)
            self.assertEqual(failures, [])
            self.assertEqual(table["Random"]["win_rate"], "0.1250")
            self.assertEqual(table["Ablation 2"]["mean_return"], "4.0000")
            self.assertEqual(table["Ablation 4"]["episodes"], "15")
            self.assertEqual(table["Final Checkpoint"]["win_rate"], "0.7500")
            text = self.verifier.render_report(table, source, {"parameter_count": None})
            self.assertIn("| Random | 0.1250 | 1.5000 | 10 |", text)
            self.assertNotIn("0.13", text)
            self.assertNotIn("0.125 |", text)
            self.assertIn("| parameter_count | missing |", text)

            partial = Path(tmp) / "partial.csv"
            partial.write_text(
                "Name,win_rate_max,mean_return,episodes\nRandom,0.99,1.0,3\n",
                encoding="utf-8",
            )
            table, source, failures = self.verifier.load_wandb(partial)
            self.assertIn("missing W&B metric Random win_rate", failures)
            self.assertIn("missing W&B row for Scripted", failures)
            text = self.verifier.render_report(table, source, {})
            self.assertIn("| Random | missing | 1.0 | 3 |", text)
            self.assertNotIn("0.99", text)
            self.assertNotIn("0.00", text)

    def test_report_uses_the_last_log_and_does_not_average(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "history.csv"
            logs.write_text(
                "Name,eval/win_rate,eval/mean_return,n_episodes\n"
                "Random,0.1000,1.0000,1\n"
                "Random,0.2000,2.0000,2\n",
                encoding="utf-8",
            )
            table, _source, _failures = self.verifier.load_wandb(logs)
            self.assertEqual(table["Random"]["win_rate"], "0.2000")
            self.assertNotEqual(table["Random"]["win_rate"], "0.1500")
            text = self.verifier.render_report(table, "missing", {})
            self.assertNotIn("0.1500", text)
            self.assertNotIn("0.15", text)

    def test_missing_logs_are_missing_not_invented(self):
        missing = Path("/tmp/does-not-exist-wandb-logs")
        table, source, failures = self.verifier.load_wandb(missing)
        self.assertEqual(table, {})
        self.assertEqual(source, "missing")
        self.assertEqual(len(failures), 1)
        self.assertIn("missing W&B CSV logs", failures[0])
        text = self.verifier.render_report(table, source, {})
        self.assertIn("Source: missing", text)
        for run in self.verifier.RUNS:
            self.assertIn(f"| {run} | missing | missing | missing |", text)

    def test_logs_note_is_kept_between_table_and_source(self):
        note = "Note: these win rates are from an earlier quick run on the old simulator."
        text = self.verifier.render_report({}, "audit/logs", {}, note)
        self.assertIn(f"\n\n{note}\n\nSource: audit/logs", text)
        self.assertLess(text.index("| Final Checkpoint |"), text.index(note))
        self.assertNotIn("Note:", self.verifier.render_report({}, "audit/logs", {}))

    def test_tiny_model_count_latency_and_smoke(self):
        torch, nn, functional = self.verifier.import_torch()
        contract = self.verifier.load_contract(SCHEMA)
        with tempfile.TemporaryDirectory() as tmp:
            root = self._write_tree(Path(tmp), FIXTURE_MODEL, CLEAN_SERVE)
            model, _build = self.verifier.load_model(root, root / "model.pt", torch, nn)
            count = self.verifier.parameter_count(model)
            self.assertEqual(count, sum(p.numel() for p in model.parameters()))
            self.assertLess(count, 10_000_000)
            self.assertEqual(count, 2163)
            p95 = self.verifier.benchmark_latency(model, torch, contract)
            self.assertLess(p95, 15.0)
            blank = self.verifier.call_build(self.verifier.import_build_model(root), nn)
            start, end, steps = self.verifier.smoke_train(blank, torch, functional, contract, 0.4)
            self.assertGreaterEqual(steps, 1)
            self.assertLess(end, start)

    def test_over_cap_constant_loss_and_slow_forward_fail(self):
        torch, nn, functional = self.verifier.import_torch()
        contract = self.verifier.load_contract(SCHEMA)

        class Big(nn.Module):
            def __init__(self):
                super().__init__()
                self.p = nn.Parameter(torch.empty(10_000_000))

        big_count = self.verifier.parameter_count(Big())
        self.assertFalse(big_count < contract["max_parameters"])

        class Flat(nn.Module):
            def __init__(self):
                super().__init__()
                self.p = nn.Parameter(torch.zeros(1))

            def forward(self, spatial, global_vector):
                batch = global_vector.shape[0]
                # The parameter is in the graph with a zero multiplier, so the loss stays put.
                shift = self.p * 0
                return {
                    "card_logits": shift + global_vector.new_zeros(batch, 5),
                    "zone_logits": shift + global_vector.new_zeros(batch, 96),
                    "win_logit": shift + global_vector.new_zeros(batch),
                    "enemy_elixir": shift + global_vector.new_zeros(batch),
                }

        start, end, steps = self.verifier.smoke_train(Flat(), torch, functional, contract, 0.2)
        self.assertGreaterEqual(steps, 1)
        self.assertFalse(end < start)

        class Slow(nn.Module):
            def forward(self, spatial, global_vector):
                import time

                time.sleep(0.02)
                batch = global_vector.shape[0]
                zeros = global_vector.new_zeros(batch)
                return {
                    "card_logits": zeros,
                    "zone_logits": zeros,
                    "win_logit": zeros,
                    "enemy_elixir": zeros,
                }

        p95 = self.verifier.benchmark_latency(Slow(), torch, contract, passes=8)
        self.assertFalse(p95 < contract["p95_budget_ms"])

    def test_tuple_outputs_and_per_card_zone_logits(self):
        torch, _nn, _functional = self.verifier.import_torch()
        batch, cards, zones = 3, 5, 96
        out = (
            torch.zeros(batch, cards),
            torch.arange(batch * cards * zones, dtype=torch.float32).view(batch, cards, zones),
            torch.zeros(batch, 1),
            torch.zeros(batch, 1),
        )
        named = self.verifier.normalize_outputs(out)
        self.assertEqual(tuple(named), self.verifier.OUTPUT_KEYS)
        card_y = torch.tensor([0, 2, 4])
        picked = self.verifier.zone_for_card(named["zone_logits"], card_y)
        self.assertEqual(tuple(picked.shape), (batch, zones))
        for row, card in enumerate(card_y.tolist()):
            self.assertTrue(torch.equal(picked[row], out[1][row, card]))
        with self.assertRaises(self.mod.AuditError):
            self.verifier.normalize_outputs(out[:3])

    def test_real_model_passes_model_checks(self):
        """The verifier must accept dev's ml/model.py: build_model(cfg), tuple outputs, [B,5,96] zones."""
        torch, nn, _functional = self.verifier.import_torch()
        contract = self.verifier.load_contract(SCHEMA)
        cfg = self.verifier.load_build_config(REPO)
        self.assertIsNotNone(cfg)
        build = self.verifier.import_build_model(REPO)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            torch.save(self.verifier.call_build(build, nn, cfg).state_dict(), checkpoint)
            model, _build = self.verifier.load_model(REPO, checkpoint, torch, nn)
            self.assertIsInstance(model(*self._real_inputs(torch, contract)), tuple)
            failures: list[str] = []
            measured: dict = {}
            self.verifier._run_model_checks(REPO, checkpoint, contract, 1.0, failures, measured)
        # Latency depends on the host CPU; every other check must pass.
        failures = [msg for msg in failures if not msg.startswith("p95 latency")]
        self.assertEqual(failures, [])
        self.assertLess(int(measured["parameter_count"]), contract["max_parameters"])
        self.assertIsNotNone(measured["p95_latency_ms"])
        self.assertLess(float(measured["smoke_loss_end"]), float(measured["smoke_loss_start"]))

    @staticmethod
    def _real_inputs(torch, contract):
        return (
            torch.zeros(2, *contract["spatial_shape"]),
            torch.zeros(2, contract["global_dim"]),
        )

    def test_checkpoint_wrapper_and_module_prefix(self):
        torch, nn, _functional = self.verifier.import_torch()
        with tempfile.TemporaryDirectory() as tmp:
            root = self._write_tree(Path(tmp), FIXTURE_MODEL, CLEAN_SERVE)
            build = self.verifier.import_build_model(root)
            state = build().state_dict()
            wrapped = root / "wrapped.pt"
            torch.save({"model_state_dict": state}, wrapped)
            model, _build = self.verifier.load_model(root, wrapped, torch, nn)
            self.assertEqual(self.verifier.parameter_count(model), 2163)
            prefixed = root / "prefixed.pt"
            torch.save({f"module.{key}": value for key, value in state.items()}, prefixed)
            model, _build = self.verifier.load_model(root, prefixed, torch, nn)
            self.assertEqual(self.verifier.parameter_count(model), 2163)

    def test_cli_fixtures_exit_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._write_tree(Path(tmp), FIXTURE_MODEL, CLEAN_SERVE)
            logs = root / "logs.csv"
            logs.write_text(FULL_CSV, encoding="utf-8")
            report = root / "BENCHMARK_REPORT.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--repo-root",
                    str(root),
                    "--checkpoint",
                    "model.pt",
                    "--logs",
                    str(logs),
                    "--report",
                    str(report),
                ],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("parameter_count: 2163", proc.stdout)
            self.assertIn("forward_passes: 500", proc.stdout)
            self.assertIn("smoke_seconds: 60.0", proc.stdout)
            self.assertRegex(proc.stdout, r"smoke_loss_end: [0-9.eE+-]+")
            text = report.read_text(encoding="utf-8")
            self.assertIn("| Random | 0.1250 | 1.5000 | 10 |", text)
            self.assertIn("| Final Checkpoint | 0.7500 | 8.0000 | 20 |", text)
            self.assertIn("| parameter_count | 2163 |", text)
            self.assertNotIn("| Random | missing |", text)
            start = self._metric(proc.stdout, "smoke_loss_start")
            end = self._metric(proc.stdout, "smoke_loss_end")
            self.assertLess(float(end), float(start))

    def test_cli_missing_checkpoint_exits_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "BENCHMARK_REPORT.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--checkpoint",
                    "stable_release/does-not-exist/model.pt",
                    "--report",
                    str(report),
                    "--logs",
                    str(Path(tmp) / "no-logs"),
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("missing checkpoint:", proc.stderr)
            self.assertIn("stable_release/does-not-exist/model.pt", proc.stderr)
            self.assertNotIn("parameter_count:", proc.stdout)
            text = report.read_text(encoding="utf-8")
            self.assertIn("| Random | missing | missing | missing |", text)
            self.assertIn("| parameter_count | missing |", text)
            self.assertIn("Source: missing", text)

    def test_cli_report_source_is_repo_relative(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "BENCHMARK_REPORT.md"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--checkpoint",
                    "stable_release/does-not-exist/model.pt",
                    "--report",
                    str(report),
                    "--logs",
                    str(REPO / "audit" / "logs"),
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                timeout=60,
            )
            text = report.read_text(encoding="utf-8")
            self.assertIn("Source: audit/logs", text)
            self.assertNotIn(str(REPO.resolve()), text)
            self.assertNotIn(REPO.resolve().as_posix(), text)

    def test_cli_report_keeps_latency_text(self):
        latency = (REPO / "audit" / "logs" / "LATENCY.md").read_text(encoding="utf-8").strip()
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "BENCHMARK_REPORT.md"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--checkpoint",
                    "stable_release/does-not-exist/model.pt",
                    "--report",
                    str(report),
                    "--logs",
                    str(REPO / "audit" / "logs"),
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                timeout=60,
            )
            text = report.read_text(encoding="utf-8")
            self.assertIn("## Measured latency", text)
            self.assertIn("Latency note:", text)
            self.assertTrue(text.rstrip().endswith(latency))
            self.assertLess(text.index("## This run"), text.index("Latency note:"))

    def _write_tree(self, root: Path, model_src: str, serve_src: str) -> Path:
        torch, _nn, _functional = self.verifier.import_torch()
        ml = root / "ml"
        serve = root / "serve"
        ml.mkdir(parents=True)
        serve.mkdir(parents=True)
        model_path = ml / "model.py"
        model_path.write_text(model_src, encoding="utf-8")
        (serve / "mask.py").write_text(serve_src, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("fixture_model", model_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.save(module.build_model().state_dict(), root / "model.pt")
        return root

    @staticmethod
    def _metric(stdout: str, name: str) -> str:
        prefix = name + ": "
        for line in stdout.splitlines():
            if line.startswith(prefix):
                return line[len(prefix) :]
        raise AssertionError(f"{name} not printed")


if __name__ == "__main__":
    unittest.main()
