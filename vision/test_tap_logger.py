import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from tap_logger import lifts, touch_device  # noqa: E402

LISTING = """add device 1: /dev/input/event0
  name:     "gpio-keys"
  events:
    KEY (0001): KEY_VOLUMEUP
add device 2: /dev/input/event3
  name:     "touch"
  events:
    ABS (0003): ABS_MT_SLOT           : value 0, min 0, max 9, fuzz 0, flat 0, resolution 0
                ABS_MT_POSITION_X     : value 0, min 0, max 10799, fuzz 0, flat 0, resolution 0
                ABS_MT_POSITION_Y     : value 0, min 0, max 24079, fuzz 0, flat 0, resolution 0
                ABS_MT_TRACKING_ID    : value 0, min 0, max 65535, fuzz 0, flat 0, resolution 0
  input props:
    INPUT_PROP_DIRECT
"""


def ev(*pairs):
    return [f"EV_ABS       {n:<20} {v & 0xffffffff:08x}\r\n" for n, v in pairs] + ["EV_SYN       SYN_REPORT           00000000\r\n"]


def test_touch_device():
    assert touch_device(LISTING) == ("/dev/input/event3", 0, 10799, 0, 24079)
    with pytest.raises(RuntimeError):
        touch_device("add device 1: /dev/input/event0\n  name: \"gpio-keys\"\n")
    # a touch block without a device path is skipped, not a TypeError
    pathless = LISTING.replace("/dev/input/event3", "unknown")
    with pytest.raises(RuntimeError):
        touch_device(pathless)
    assert touch_device(pathless + LISTING) == ("/dev/input/event3", 0, 10799, 0, 24079)


def test_lifts():
    s, t, x, y = "ABS_MT_SLOT", "ABS_MT_TRACKING_ID", "ABS_MT_POSITION_X", "ABS_MT_POSITION_Y"
    lines = (ev((t, 7), (x, 1080), (y, 21672)) + ev((x, 5400), (y, 12040)) + ev((t, -1))  # drag: the end counts
             + ev((t, 8), (y, 2408)) + ev((t, -1))  # same x again, so the phone does not repeat it
             + ev((t, 9), (x, 2700)) + ev((s, 1), (t, 10), (x, 8100), (y, 4816)) + ev((t, -1)) + ev((s, 0), (t, -1)))  # two fingers
    assert list(lifts(lines, 0, 10799, 0, 24079)) == [(.5, .5), (.5, .1), (.75, .2), (.25, .1)]
