"""Drop-in Rust vectorized Clash Royale environment (zero Python per-env loop).

Loads ``sim/_rust_vec_env.dll`` (Windows) or ``sim/_rust_vec_env.so`` (Linux/Colab),
stepping all N environments in parallel inside Rust threads and writing observations
directly into contiguous NumPy arrays.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
RUST_VEC_LIB_PATH = _HERE / f"_rust_vec_env{_EXT}"

_C_INT_P = ctypes.POINTER(ctypes.c_int)
_C_FLT_P = ctypes.POINTER(ctypes.c_float)
_C_U8_P = ctypes.POINTER(ctypes.c_uint8)

_LIB: ctypes.CDLL | None = None


def load_rust_vec_lib() -> ctypes.CDLL | None:
    """Load the compiled full Rust vectorized environment library."""
    global _LIB
    if _LIB is not None:
        return _LIB
    if not RUST_VEC_LIB_PATH.is_file():
        return None
    lib = ctypes.CDLL(str(RUST_VEC_LIB_PATH))
    lib.rust_vec_create.restype = ctypes.c_void_p
    lib.rust_vec_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int]
    lib.rust_vec_destroy.restype = None
    lib.rust_vec_destroy.argtypes = [ctypes.c_void_p]
    lib.rust_vec_set_opponent.restype = None
    lib.rust_vec_set_opponent.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.rust_vec_reset.restype = None
    lib.rust_vec_reset.argtypes = [
        ctypes.c_void_p, _C_FLT_P, _C_FLT_P, _C_U8_P, _C_U8_P, _C_FLT_P,
    ]
    lib.rust_vec_step.restype = None
    lib.rust_vec_step.argtypes = [
        ctypes.c_void_p,
        _C_INT_P, _C_INT_P, _C_INT_P,
        _C_FLT_P, _C_FLT_P, _C_U8_P, _C_U8_P,
        _C_FLT_P, _C_U8_P, _C_FLT_P, _C_FLT_P, _C_FLT_P,
    ]
    _LIB = lib
    return lib


class RustVectorizedClashEnv:
    """Full Rust multi-threaded vectorized Clash Royale environment."""

    accepts_dict_actions: bool = True

    def __init__(
        self,
        num_envs: int = 32,
        num_workers: int = 8,
        seed: int = 42,
        opponent_mode: int = -1,
        domain_rand: bool = False,
    ) -> None:
        lib = load_rust_vec_lib()
        if lib is None:
            raise RuntimeError(
                f"Rust vectorized env library missing at {RUST_VEC_LIB_PATH}. "
                "Compile with: rustc --crate-type=cdylib -C opt-level=3 -C target-cpu=native "
                f"sim/rust_vec_env.rs -o {RUST_VEC_LIB_PATH}"
            )
        self._lib = lib
        self.num_envs = int(num_envs)
        self._domain_rand = bool(domain_rand)
        self._dr_progress = 0.0
        self._rng = np.random.default_rng(int(seed) + 1337)
        self._mirror_mask = (np.arange(self.num_envs) % 2) == 1
        self._ptr = lib.rust_vec_create(self.num_envs, int(num_workers), int(seed), int(opponent_mode))

        # Preallocated zero-copy NumPy buffers filled directly by Rust.
        self._spatial = np.zeros((self.num_envs, 14, 16, 12), dtype=np.float32)
        self._global = np.zeros((self.num_envs, 20), dtype=np.float32)
        self._card_mask = np.zeros((self.num_envs, 5), dtype=np.uint8)
        self._tile_mask = np.zeros((self.num_envs, 8, 12), dtype=np.uint8)
        self._rewards = np.zeros(self.num_envs, dtype=np.float32)
        self._dones = np.zeros(self.num_envs, dtype=np.uint8)
        self._dones_bool = np.zeros(self.num_envs, dtype=bool)
        self._truncs = np.zeros(self.num_envs, dtype=bool)
        self._wins = np.zeros(self.num_envs, dtype=np.float32)
        self._enemy_elixir = np.zeros(self.num_envs, dtype=np.float32)
        self._opp_hand = np.zeros((self.num_envs, 8), dtype=np.float32)

        self._slots_buf = np.zeros(self.num_envs, dtype=np.int32)
        self._rows_buf = np.zeros(self.num_envs, dtype=np.int32)
        self._cols_buf = np.zeros(self.num_envs, dtype=np.int32)

        # Cached ctypes pointers for fixed backing buffers.
        self._spatial_p = self._spatial.ctypes.data_as(_C_FLT_P)
        self._global_p = self._global.ctypes.data_as(_C_FLT_P)
        self._card_mask_p = self._card_mask.ctypes.data_as(_C_U8_P)
        self._tile_mask_p = self._tile_mask.ctypes.data_as(_C_U8_P)
        self._rewards_p = self._rewards.ctypes.data_as(_C_FLT_P)
        self._dones_p = self._dones.ctypes.data_as(_C_U8_P)
        self._wins_p = self._wins.ctypes.data_as(_C_FLT_P)
        self._enemy_elixir_p = self._enemy_elixir.ctypes.data_as(_C_FLT_P)
        self._opp_hand_p = self._opp_hand.ctypes.data_as(_C_FLT_P)
        self._slots_p = self._slots_buf.ctypes.data_as(_C_INT_P)
        self._rows_p = self._rows_buf.ctypes.data_as(_C_INT_P)
        self._cols_p = self._cols_buf.ctypes.data_as(_C_INT_P)

        self._obs: dict[str, np.ndarray] = {
            "spatial_grid": self._spatial,
            "global_vector": self._global,
            "legal_card_mask": self._card_mask,
            "legal_tile_mask": self._tile_mask,
        }
        self._infos: list[dict[str, Any]] = [
            {"enemy_elixir": 5.0, "win": 0.5, "opp_hand_multihot": self._opp_hand[i]}
            for i in range(self.num_envs)
        ]

    def set_opponent_mode(self, mode: int) -> None:
        self._lib.rust_vec_set_opponent(self._ptr, int(mode))

    def set_opponent(self, opponent: Any, env_idx: int | None = None) -> None:
        name = type(opponent).__name__.lower() if opponent is not None else "passive"
        if "policy" in name or "league" in name:
            raise ValueError(
                "RustVectorizedClashEnv only supports global scripted opponent modes; "
                "set use_rust_vec_env: false when using per-env league PolicyOpponents"
            )
        if env_idx is not None and env_idx != 0:
            return
        if "passive" in name:
            mode = 0
        elif "random" in name:
            mode = 1
        elif "bridge" in name or "spam" in name or "rush" in name:
            mode = 2
        elif "heavy" in name or "beatdown" in name or "reactive" in name:
            mode = 3
        else:
            mode = -1
        self._lib.rust_vec_set_opponent(self._ptr, mode)

    def set_progress(self, progress: float) -> None:
        self._dr_progress = float(np.clip(progress, 0.0, 1.0))

    def _apply_obs_transforms(self) -> None:
        if not self._domain_rand:
            return
        # 1. Symmetrize half the parallel envs horizontally so the policy cannot collapse to one bridge.
        m = self._mirror_mask
        self._spatial[m] = self._spatial[m, :, :, ::-1]
        self._tile_mask[m] = self._tile_mask[m, :, ::-1]
        g = self._global
        a_l, a_r = g[m, 13].copy(), g[m, 14].copy()
        e_l, e_r = g[m, 16].copy(), g[m, 17].copy()
        g[m, 13], g[m, 14] = a_r, a_l
        g[m, 16], g[m, 17] = e_r, e_l

        # 2. Phone-matched vision domain randomization: troop dropout (20% -> 55%) + minor HP read jitter.
        drop_p = 0.20 + 0.35 * self._dr_progress
        keep = self._rng.random((self.num_envs, 12, 16, 12), dtype=np.float32) >= drop_p
        self._spatial[:, :12] *= keep
        hp_noise = self._rng.normal(0.0, 0.015, size=(self.num_envs, 6)).astype(np.float32)
        g[:, 12:18] = np.clip(g[:, 12:18] + hp_noise, 0.0, 1.0)

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        del seed, options
        self._lib.rust_vec_reset(
            self._ptr,
            self._spatial_p,
            self._global_p,
            self._card_mask_p,
            self._tile_mask_p,
            self._opp_hand_p,
        )
        self._apply_obs_transforms()
        for item in self._infos:
            item["enemy_elixir"] = 5.0
            item["win"] = 0.5
            item.pop("final_info", None)
        return self._obs, self._infos

    def step(
        self, actions: dict[str, Any] | list[dict[str, Any]]
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if isinstance(actions, dict):
            self._slots_buf[:] = actions["action_card_slot"]
            zones = np.asarray(actions["action_zone_xy"], dtype=np.int32)
            self._rows_buf[:] = zones[:, 0]
            self._cols_buf[:] = zones[:, 1]
        else:
            slots = self._slots_buf
            rows = self._rows_buf
            cols = self._cols_buf
            for i, a in enumerate(actions):
                slots[i] = int(a["action_card_slot"])
                xy = a["action_zone_xy"]
                rows[i] = int(xy[0])
                cols[i] = int(xy[1])

        if self._domain_rand:
            # Un-mirror columns for mirrored envs before stepping the Rust simulator.
            m = self._mirror_mask
            self._cols_buf[m] = 11 - self._cols_buf[m]

        self._lib.rust_vec_step(
            self._ptr,
            self._slots_p,
            self._rows_p,
            self._cols_p,
            self._spatial_p,
            self._global_p,
            self._card_mask_p,
            self._tile_mask_p,
            self._rewards_p,
            self._dones_p,
            self._wins_p,
            self._enemy_elixir_p,
            self._opp_hand_p,
        )
        self._apply_obs_transforms()
        np.not_equal(self._dones, 0, out=self._dones_bool)
        elixirs = self._enemy_elixir.tolist()
        wins = self._wins.tolist()
        dones_list = self._dones_bool.tolist()
        infos = self._infos
        for i in range(self.num_envs):
            item = infos[i]
            ex = elixirs[i]
            w = wins[i]
            item["enemy_elixir"] = ex
            item["win"] = w
            if dones_list[i]:
                item["final_info"] = {"win": w, "enemy_elixir": ex}
            elif "final_info" in item:
                del item["final_info"]
        return self._obs, self._rewards, self._dones_bool, self._truncs, infos

    def current_opp_hand_multihot(self) -> np.ndarray:
        return self._opp_hand

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.rust_vec_destroy(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()
