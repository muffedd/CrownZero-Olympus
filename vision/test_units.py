"""Units checked by eye on real frames (everything outside the arena is blacked out)."""
import sys
from pathlib import Path

import cv2
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from units import find_units  # noqa: E402


# side, badge left/top px, HP read off the bar by eye
@pytest.mark.parametrize("name, want", [
    ("units_0046", []),  # our undamaged Valkyrie has no badge: the known gap
    ("units_0052", [("ally", 130, 556, .8), ("enemy", 133, 384, 1)]),
    ("units_0090", [("enemy", 123, 748, .9), ("enemy", 157, 720, 1), ("enemy", 154, 834, .05), ("enemy", 193, 848, .05),
                    ("enemy", 214, 916, .4)]),
])
def test_units_on_real_frames(name, want):
    got = find_units(cv2.imread(str(HERE / f"fixtures/{name}.png"))[..., ::-1].copy())
    assert len(got) == len(want), got
    for side, x, y, hp in want:
        near = [u for u in got if u["side"] == side and abs(u["badge"][0] - x) < 5 and abs(u["badge"][1] - y) < 5]
        assert len(near) == 1 and abs(near[0]["hp"] - hp) < .08, (side, x, y, hp, got)
        assert 0 <= near[0]["x"] < 18 and 0 <= near[0]["y"] < 32
