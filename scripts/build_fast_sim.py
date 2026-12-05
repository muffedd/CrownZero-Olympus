"""Build the optional native physics accelerators (sim/_fast_c_sim and sim/_rust_vec_env).

Uses gcc, clang, or MSVC cl to compile sim/fast_c_sim.c, falling back to rustc
with sim/fast_rust_sim.rs when no C compiler is available. When rustc is on PATH,
also compiles sim/rust_vec_env.rs into sim/_rust_vec_env.

Usage:
    python scripts/build_fast_sim.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "sim" / "fast_c_sim.c"
RUST_SIM_SRC = REPO_ROOT / "sim" / "fast_rust_sim.rs"
RUST_VEC_SRC = REPO_ROOT / "sim" / "rust_vec_env.rs"
EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
DST = REPO_ROOT / "sim" / f"_fast_c_sim{EXT}"
RUST_VEC_DST = REPO_ROOT / "sim" / f"_rust_vec_env{EXT}"
BUILD_TIMEOUT_S = 120


def _run_compile(cmd: list[str], dst: Path) -> Path:
    print(f"[build_fast_sim] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, timeout=BUILD_TIMEOUT_S)
    print(f"[build_fast_sim] built {dst} ({dst.stat().st_size} bytes)", flush=True)
    return dst


def build_rust_vec() -> Path | None:
    """Compile sim/rust_vec_env.rs into sim/_rust_vec_env{EXT} when rustc is available."""
    rustc = shutil.which("rustc")
    if rustc is None or not RUST_VEC_SRC.is_file():
        return None
    cmd = [
        rustc,
        "--crate-type=cdylib",
        "-C",
        "opt-level=3",
        "-C",
        "target-cpu=native",
        str(RUST_VEC_SRC),
        "-o",
        str(RUST_VEC_DST),
    ]
    return _run_compile(cmd, RUST_VEC_DST)


def build() -> Path:
    cc = shutil.which("gcc") or shutil.which("clang")
    cl = shutil.which("cl") if sys.platform == "win32" else None
    rustc = shutil.which("rustc")

    if cc is not None and SRC.is_file():
        cmd = [cc, "-O3", "-shared"]
        if sys.platform != "win32":
            cmd += ["-fPIC", "-march=native"]
        cmd += [str(SRC), "-o", str(DST)]
        if sys.platform != "win32":
            cmd.append("-lm")
        _run_compile(cmd, DST)
    elif cl is not None and SRC.is_file():
        cmd = [cl, "/nologo", "/O2", "/LD", str(SRC), f"/Fe:{DST}"]
        _run_compile(cmd, DST)
    elif rustc is not None and RUST_SIM_SRC.is_file():
        cmd = [
            rustc,
            "--crate-type=cdylib",
            "-C",
            "opt-level=3",
            "-C",
            "target-cpu=native",
            str(RUST_SIM_SRC),
            "-o",
            str(DST),
        ]
        _run_compile(cmd, DST)
    else:
        raise RuntimeError(
            "No gcc, clang, cl, or rustc compiler found on PATH; pure-Python simulator will be used."
        )

    build_rust_vec()
    return DST


if __name__ == "__main__":
    build()
