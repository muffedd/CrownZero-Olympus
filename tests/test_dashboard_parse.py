import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

SCRIPT = (
    "import { parsePolicyMessage } from './ui/dashboard/src/parse.js';"
    "const out = JSON.parse(process.argv[1]).map((r) => { const p = parsePolicyMessage(r); return p && { slot: p.slot, plays: p.plays.length }; });"
    "console.log(JSON.stringify(out));"
)


def test_parse_rejects_garbage_and_missing_policy():
    inputs = ["not json", "null", "42", json.dumps({"vision_to_policy": {}}), json.dumps({})]
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT, json.dumps(inputs)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    assert json.loads(proc.stdout) == [None] * 5


def test_parse_accepts_bare_policy_without_top3():
    bare = {"action_card_slot": 2, "action_zone_xy": [5, 3]}
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT, json.dumps([json.dumps(bare)])],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    assert json.loads(proc.stdout) == [{"slot": 2, "plays": 0}]
