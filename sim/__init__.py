"""MuJoCo conveyor + Franka Panda simulation.

Headless rendering: on a normal machine set MUJOCO_GL yourself (egl with a GPU, osmesa with system Mesa) and nothing
happens here. Our NPU server had no GL libraries and no root, so we unpacked Mesa/OSMesa into a user-space sysroot
(`apt-get download` + `dpkg-deb -x`). Point OSMESA_LIB_DIR at its lib directory and importing this package re-executes
the interpreter once with LD_LIBRARY_PATH set (the dynamic loader reads it only at process start).
"""
from __future__ import annotations

import os
import sys

SYSROOT_LIB = os.environ.get("OSMESA_LIB_DIR", "")   # e.g. $HOME/sysroot/usr/lib/x86_64-linux-gnu


def _ensure_render_env() -> None:
    if os.environ.get("VLM_CONVEYOR_NO_REEXEC") or not SYSROOT_LIB:
        return
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if SYSROOT_LIB in ld.split(":") and os.environ.get("MUJOCO_GL") == "osmesa":
        return
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    if sys.argv and sys.argv[0] in ("-c", "", "-") or hasattr(sys, "ps1"):
        # python -c / stdin script / interactive: re-exec would lose the program text, preload the libraries instead
        _preload_mesa()
        return
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = SYSROOT_LIB + (":" + ld if ld else "")
    # Re-launch with the original command line. While a package __init__ runs under `python -m pkg.mod`,
    # sys.argv is still ['-m', ...] and __main__.__spec__ is None, so /proc/self/cmdline is the reliable source.
    try:
        with open("/proc/self/cmdline", "rb") as f:
            argv = [a.decode() for a in f.read().split(b"\0")[:-1]]
    except OSError:
        argv = []
    if len(argv) < 2 or argv[1:] == ["-m"]:
        main = sys.modules.get("__main__")
        spec = getattr(main, "__spec__", None)
        if spec is not None and spec.name:
            argv = [sys.executable, "-m", spec.name] + sys.argv[1:]
        else:
            argv = [sys.executable] + sys.argv
    os.execve(sys.executable, [sys.executable] + argv[1:], env)


def _preload_mesa() -> None:
    """dlopen every Mesa/LLVM library in the sysroot with RTLD_GLOBAL, retrying until the
    dependency order works out, so a later dlopen by soname finds them already loaded."""
    import ctypes
    import glob

    pending = sorted(glob.glob(os.path.join(SYSROOT_LIB, "*.so*")))
    for _ in range(6):
        failed = []
        for path in pending:
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                failed.append(path)
        if not failed or len(failed) == len(pending):
            break
        pending = failed


_ensure_render_env()
