"""Unit types on real frames from recording 002, named only from the other recordings' references."""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import vision.unit_types as T  # noqa: E402

# frame, badge left/top px, unit checked by eye (the level-11 badge at 157,720 hides its body)
SEEN = [("52", 130, 556, "valkyrie"), ("52", 134, 384, "bowler"), ("90", 123, 748, "bowler"), ("90", 154, 834, "rascal-girl"),
        ("90", 193, 848, "rascal-girl"), ("90", 214, 916, "rascal-boy")]


def test_types_are_right_or_unknown(monkeypatch):
    with np.load(T.REFS) as z:
        keep = z["recording"] != "002"
        monkeypatch.setattr(T, "_refs", (z["feat"][keep].astype(np.float32), z["side"][keep], z["unit"][keep], None))
    got = {f: T.read_units(cv2.imread(str(HERE / f"fixtures/units_00{f}.png"))[..., ::-1].copy()) for f in ("52", "90")}
    named = 0
    for f, x, y, unit in SEEN:
        u = min(got[f], key=lambda u: abs(u["badge"][0] - x) + abs(u["badge"][1] - y))
        assert u["type"] in (unit, "unknown"), (unit, u)
        named += u["type"] == unit
        side = 6 * (u["side"] == "enemy")
        assert T.channel(u) == (None if u["type"] == "unknown" else T.ORDER.index(T.ARCHETYPE[unit]) + side)
    assert named >= 4, named
