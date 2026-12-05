"""Name the units the badge finder (units.py) sees on a 720x1600 RGB match frame, and give their archetype and channel.

Nearest neighbour on colour histograms of the body under each badge, against the hand-labelled sightings in
unit_labels.csv (stored as unit_refs.npz). A unit whose best match is weaker than MIN_SIM stays "unknown".
Units without a badge (ours, undamaged) are not found at all.
  python3 vision/unit_types.py --build     rebuild unit_refs.npz from unit_labels.csv and the recordings
  python3 vision/unit_types.py IMAGE OUT.png
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vision.units import ARENA, find_units

HERE = Path(__file__).parent
REFS = HERE / "unit_refs.npz"
MIN_SIM = .75  # chosen on 000_slow, which is not in the test numbers
# The deck in contracts/state_schema.json sets knight and valkyrie as ground_tank; melee units count the same.
ARCHETYPE = {"bandit": "ground_tank", "bowler": "ground_tank", "mini-pekka": "ground_tank", "rascal-boy": "ground_tank",
             "valkyrie": "ground_tank", "knight": "ground_tank", "goblin": "swarm", "skeleton": "swarm",
             "magic-archer": "ranged_dps", "rascal-girl": "ranged_dps", "wizard": "ranged_dps", "archer": "ranged_dps",
             "musketeer": "ranged_dps", "dart-goblin": "ranged_dps", "baby-dragon": "air_unit", "minion": "air_unit",
             "giant": "building_targeter", "suspicious-bush": "building_targeter"}
ORDER = ("ground_tank", "swarm", "ranged_dps", "air_unit", "building_targeter", "building")  # spatial_grid channels 0-5 / 6-11
_refs = None


def crop(im, u):
    """84x84 px of body under the badge."""
    cx, y = int((ARENA[0] + u["x"] / 18 * (ARENA[2] - ARENA[0])) * im.shape[1]), u["badge"][1] + 20
    p = cv2.copyMakeBorder(im, 0, 100, 60, 60, cv2.BORDER_REPLICATE)
    return p[y:y + 84, cx + 18:cx + 102]


def feat(c):
    """Colour histogram (4 levels per channel) in each of 3x3 cells, square-rooted and unit length."""
    q = (c // 64).astype(int)
    q = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    f = np.sqrt(np.concatenate([np.bincount(q[i:i + 28, j:j + 28].ravel(), minlength=64)
                                for i in (0, 28, 56) for j in (0, 28, 56)]).astype(np.float32))
    return f / np.linalg.norm(f)


def read_units(im):
    """find_units() plus type, archetype and similarity for each; type "unknown" and archetype None when unsure."""
    global _refs
    if _refs is None:
        with np.load(REFS) as z:
            _refs = z["feat"].astype(np.float32), z["side"], z["unit"], z["recording"]
    f, side, unit, _ = _refs
    units = find_units(im)
    for u in units:
        m = side == u["side"]
        s = f[m] @ feat(crop(im, u))
        j = int(s.argmax())
        u["score"] = round(float(s[j]), 3)
        u["type"] = str(unit[m][j]) if s[j] >= MIN_SIM else "unknown"
        u["archetype"] = ARCHETYPE.get(u["type"])
    return units


def channel(u):
    """spatial_grid channel (0-11) for a read_units() entry, or None when its type is unknown."""
    return None if u["archetype"] is None else ORDER.index(u["archetype"]) + (6 if u["side"] == "enemy" else 0)


def frame(rec, f):
    im = cv2.imread(str(HERE.parent / f"data/dataset_store/phone_live_sample_{rec}/frames/{f:04d}.png"))
    return cv2.resize(im, (720, 1600), interpolation=cv2.INTER_AREA)[..., ::-1].copy()  # some recordings are 1080 wide


def build():
    feats, sides, units, recs = [], [], [], []
    with open(HERE / "unit_labels.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["unit"] == "unknown":
                continue
            im, x, y = frame(r["recording"], int(r["frame"])), int(r["badge_x"]), int(r["badge_y"])
            u = min(find_units(im), key=lambda u: abs(u["badge"][0] - x) + abs(u["badge"][1] - y))
            if abs(u["badge"][0] - x) + abs(u["badge"][1] - y) > 12:
                raise ValueError(f"badge not found again: {r}")
            feats.append(feat(crop(im, u))), sides.append(r["side"]), units.append(r["unit"]), recs.append(r["recording"])
    np.savez_compressed(REFS, feat=np.array(feats, np.float16), side=np.array(sides), unit=np.array(units), recording=np.array(recs))
    print(len(units), "references")


if __name__ == "__main__":
    if sys.argv[1] == "--build":
        build()
    else:
        im = cv2.imread(sys.argv[1])[..., ::-1].copy()
        o = im[..., ::-1].copy()
        for u in read_units(im):
            x, y = u["badge"]
            for col, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                cv2.putText(o, f"{u['type']} {u['score']}", (x - 20, y - 6), 0, .5, col, th)
        cv2.imwrite(sys.argv[2], o)
