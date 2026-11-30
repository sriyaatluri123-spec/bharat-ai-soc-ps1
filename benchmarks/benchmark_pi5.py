#!/usr/bin/env python3
"""Latency / memory benchmark for the vision pipeline.

Tag every number with the host that produced it. x86 laptop figures must not
be reported as Arm (Android phone or Raspberry Pi 5) results.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return -1.0


def main():
    from vision.pipeline import VisionEngine, preprocess_bgr
    import cv2

    machine = platform.machine().lower()
    system = platform.system()
    is_arm = any(k in machine for k in ("arm", "aarch64"))
    tag = "arm" if is_arm else "x86_dev"
    note = (
        "Measured on this Arm device (Android / Pi 5 / other Arm Linux)."
        if is_arm else
        "Measured on an x86 development laptop/server. NOT a submission Arm figure. "
        "Re-run this script on an Arm Android phone (Termux) or a Raspberry Pi 5 "
        "and replace [TO MEASURE ON ARM] in the report."
    )
    print("host", system, machine, "tag", tag)

    eng = VisionEngine(prefer="auto")
    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    dummy[:] = (40, 140, 40)
    # warmup
    for _ in range(3):
        eng.predict(dummy)
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        pred = eng.predict(dummy)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    report = {
        "platform": {"system": system, "machine": machine, "python": platform.python_version(), "tag": tag},
        "backend": eng.backend,
        "n_classes": len(eng.labels),
        "n_runs": len(times),
        "latency_ms": {
            "mean": float(np.mean(times)),
            "p50": float(times[len(times)//2]),
            "p90": float(times[int(len(times)*0.9)]),
            "min": float(times[0]),
            "max": float(times[-1]),
        },
        "rss_mb": rss_mb(),
        "note": note,
        "power_watts": "[TO MEASURE ON ARM]",
        "battery_or_hat_notes": "[TO MEASURE ON ARM]",
    }
    out = REPO / "results" / f"benchmark_{tag}_{machine}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
