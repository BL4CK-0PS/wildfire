"""Entry point for blind inference in a guarded process:
`python -m fireline.blackout.offline <candidate_dir> <data_dir> <out_dir>`."""

from __future__ import annotations

import json
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .freeze import run_blind
from .guard import BlackoutGuardError, install_guard


def peak_rss_mb() -> float:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("peak_ws", "ws", "qpp", "qp", "qnp", "qn", "pf", "peak_pf")]

        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        counters = Counters(cb=ctypes.sizeof(Counters))
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.peak_ws / 2**20
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 2**10)


def main(candidate_dir, data_dir, out_dir) -> None:
    install_guard()
    try:  # prove the guard is live in this process
        socket.getaddrinfo("example.invalid", 80)
        active = False
    except BlackoutGuardError:
        active = True
    except OSError:
        active = False
    timings = []

    def record(scenario, step, seconds):
        timings.append({"scenario_id": scenario, "cutoff_step": step, "seconds": round(seconds, 3)})
        print(f"{scenario} step {step}: {seconds:.2f}s", flush=True)

    started = time.perf_counter()
    out = run_blind(candidate_dir, data_dir, out_dir, on_checkpoint=record)
    root = Path(__file__).resolve().parents[2]
    used = sorted({Path(m.__file__).resolve().relative_to(root).as_posix()
                   for name, m in sys.modules.items()
                   if name.split(".")[0] == "fireline" and getattr(m, "__file__", None)})
    report = {
        "guard_active": active,
        "truth_file_present_in_inference_inputs": (Path(data_dir) / "calibration_truth.csv").exists(),
        "total_seconds": round(time.perf_counter() - started, 3),
        "checkpoints": timings, "peak_rss_mb": round(peak_rss_mb(), 1),
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "platform": platform.platform(), "torch_loaded": "torch" in sys.modules, "fireline_files": used,
    }
    (out / "offline_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
