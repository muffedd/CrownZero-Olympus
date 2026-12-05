"""Optional compiled C physics accelerator for sim/league_env.py.

When ``sim/_fast_c_sim.so`` (Linux/macOS) or ``sim/_fast_c_sim.dll`` (Windows) is built via
``python scripts/build_fast_sim.py``, ``ClashRoyaleEnv._simulate_tick`` offloads all 4
physics sub-steps and soft unit separation to C with the GIL released. Falls back
automatically to pure Python when the shared library is absent.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_LIB_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
LIB_PATH = _HERE / f"_fast_c_sim{_LIB_EXT}"

_C_INT_P = ctypes.POINTER(ctypes.c_int)
_C_DBL_P = ctypes.POINTER(ctypes.c_double)

_LIB: ctypes.CDLL | None = None
_LOADED = False


def load_fast_sim() -> ctypes.CDLL | None:
    """Load the compiled C physics shared library if present, else return None."""
    global _LIB, _LOADED
    if _LOADED:
        return _LIB
    _LOADED = True
    if not LIB_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(LIB_PATH))
        lib.run_substeps_c.restype = None
        lib.run_substeps_c.argtypes = [
            ctypes.c_int,  # n_units
            _C_INT_P,      # u_uid
            _C_INT_P,      # u_side
            _C_DBL_P,      # u_y
            _C_DBL_P,      # u_x
            _C_DBL_P,      # u_hp
            _C_INT_P,      # u_deploy
            _C_DBL_P,      # u_cd
            _C_INT_P,      # u_target_uid
            _C_DBL_P,      # u_dmg
            _C_DBL_P,      # u_hit_speed
            _C_DBL_P,      # u_speed
            _C_DBL_P,      # u_range
            _C_DBL_P,      # u_sight
            _C_DBL_P,      # u_splash
            _C_INT_P,      # u_flying
            _C_INT_P,      # u_hits_air
            _C_INT_P,      # u_bldg_only
            _C_DBL_P,      # t_y
            _C_DBL_P,      # t_x
            _C_DBL_P,      # t_hp
            _C_DBL_P,      # t_dmg
            _C_DBL_P,      # t_hit_speed
            _C_DBL_P,      # t_range
            _C_DBL_P,      # t_radius
            _C_INT_P,      # t_active
            _C_DBL_P,      # t_cd
        ]
        _LIB = lib
    except OSError:
        _LIB = None
    return _LIB


def run_substeps_fast(units: list[Any], players: tuple[Any, Any]) -> bool:
    """Execute 4 physics sub-steps + soft separation in C. Returns False if library unavailable."""
    lib = load_fast_sim()
    if lib is None:
        return False

    n = len(units)
    # Tower arrays (6 fixed slots: side 0 left/right/king, side 1 left/right/king).
    towers = players[0].towers + players[1].towers
    if n == 0:
        # Decay tower cooldowns only; skip array allocations on empty-board ticks.
        for t in towers:
            if t.attack_cd > 0.0:
                t.attack_cd = max(t.attack_cd - 0.5, -0.125)
        return True

    t_y = np.array([t.y for t in towers], dtype=np.float64)
    t_x = np.array([t.x for t in towers], dtype=np.float64)
    t_hp = np.array([t.hp for t in towers], dtype=np.float64)
    t_dmg = np.array([t.damage for t in towers], dtype=np.float64)
    t_hs = np.array([t.hit_speed for t in towers], dtype=np.float64)
    t_rng = np.array([t.attack_range for t in towers], dtype=np.float64)
    t_rad = np.array([t.radius for t in towers], dtype=np.float64)
    t_act = np.array([1 if t.active else 0 for t in towers], dtype=np.int32)
    t_cd = np.array([t.attack_cd for t in towers], dtype=np.float64)

    u_uid = np.array([u.uid for u in units], dtype=np.int32)
    u_side = np.array([u.side for u in units], dtype=np.int32)
    u_y = np.array([u.y for u in units], dtype=np.float64)
    u_x = np.array([u.x for u in units], dtype=np.float64)
    u_hp = np.array([u.hp for u in units], dtype=np.float64)
    u_dep = np.array([u.deploy_ticks for u in units], dtype=np.int32)
    u_cd = np.array([u.attack_cd for u in units], dtype=np.float64)
    u_tgt = np.array([u.target_uid for u in units], dtype=np.int32)
    u_dmg = np.array([u.spec.damage for u in units], dtype=np.float64)
    u_hs = np.array([u.spec.hit_speed for u in units], dtype=np.float64)
    u_spd = np.array([u.spec.speed for u in units], dtype=np.float64)
    u_rng = np.array([u.spec.attack_range for u in units], dtype=np.float64)
    u_sgt = np.array([u.spec.sight_range for u in units], dtype=np.float64)
    u_spl = np.array([u.spec.splash_radius for u in units], dtype=np.float64)
    u_fly = np.array([1 if u.spec.flying else 0 for u in units], dtype=np.int32)
    u_air = np.array([1 if u.spec.hits_air else 0 for u in units], dtype=np.int32)
    u_bld = np.array([1 if u.spec.targets_buildings_only else 0 for u in units], dtype=np.int32)

    lib.run_substeps_c(
        n,
        u_uid.ctypes.data_as(_C_INT_P),
        u_side.ctypes.data_as(_C_INT_P),
        u_y.ctypes.data_as(_C_DBL_P),
        u_x.ctypes.data_as(_C_DBL_P),
        u_hp.ctypes.data_as(_C_DBL_P),
        u_dep.ctypes.data_as(_C_INT_P),
        u_cd.ctypes.data_as(_C_DBL_P),
        u_tgt.ctypes.data_as(_C_INT_P),
        u_dmg.ctypes.data_as(_C_DBL_P),
        u_hs.ctypes.data_as(_C_DBL_P),
        u_spd.ctypes.data_as(_C_DBL_P),
        u_rng.ctypes.data_as(_C_DBL_P),
        u_sgt.ctypes.data_as(_C_DBL_P),
        u_spl.ctypes.data_as(_C_DBL_P),
        u_fly.ctypes.data_as(_C_INT_P),
        u_air.ctypes.data_as(_C_INT_P),
        u_bld.ctypes.data_as(_C_INT_P),
        t_y.ctypes.data_as(_C_DBL_P),
        t_x.ctypes.data_as(_C_DBL_P),
        t_hp.ctypes.data_as(_C_DBL_P),
        t_dmg.ctypes.data_as(_C_DBL_P),
        t_hs.ctypes.data_as(_C_DBL_P),
        t_rng.ctypes.data_as(_C_DBL_P),
        t_rad.ctypes.data_as(_C_DBL_P),
        t_act.ctypes.data_as(_C_INT_P),
        t_cd.ctypes.data_as(_C_DBL_P),
    )

    for i, u in enumerate(units):
        u.y = float(u_y[i])
        u.x = float(u_x[i])
        u.hp = float(u_hp[i])
        u.attack_cd = float(u_cd[i])
        u.target_uid = int(u_tgt[i])

    for i, t in enumerate(towers):
        t.hp = float(t_hp[i])
        t.active = bool(t_act[i])
        t.attack_cd = float(t_cd[i])

    return True
