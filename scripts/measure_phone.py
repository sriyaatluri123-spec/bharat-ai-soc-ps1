#!/usr/bin/env python3
"""Measure vision latency, RAM and (where the phone exposes it) power on the
Arm Android phone in Termux. Nothing here is estimated: every value printed is
read from the device during the run, and fields the phone does not expose are
written as null.

Usage (in Termux, from the repo folder):
    pkg install termux-api            # plus the Termux:API app, for battery status
    python scripts/measure_phone.py --image path/to/leaf.jpg --runs 50 --min-seconds 30

Writes results/phone_measure.json.
  RAM:   VmRSS / VmHWM of this process from /proc/self/status (model loaded + inference).
  Power: battery current from `termux-battery-status` (and voltage from
         /sys/class/power_supply/battery when readable), sampled while the
         inference loop runs. Unplug the charger first; keep the screen on.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def proc_status_mb(key: str):
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024.0  # kB -> MB
    except OSError:
        pass
    return None


def read_sys(name: str):
    p = Path("/sys/class/power_supply/battery") / name
    try:
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


def battery_sample():
    s = {"t": time.time(), "current_uA": None, "voltage_uV": read_sys("voltage_now"),
         "percentage": None, "plugged": None}
    if shutil.which("termux-battery-status"):
        try:
            out = subprocess.run(["termux-battery-status"], capture_output=True, text=True, timeout=10).stdout
            b = json.loads(out)
            s["current_uA"] = b.get("current")
            s["percentage"] = b.get("percentage")
            s["plugged"] = b.get("plugged")
        except Exception:
            pass
    if s["current_uA"] is None:
        s["current_uA"] = read_sys("current_now")
    return s


def preprocess(path: Path):
    im = Image.open(path).convert("RGB").resize((224, 224))
    x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(REPO / "models/android/crop_pest_vision_int8.onnx"))
    ap.add_argument("--image", default=str(REPO / "models/hailo_calib/calib_000.jpg"))
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--min-seconds", type=float, default=20.0,
                    help="keep the loop running at least this long so battery samples are meaningful")
    ap.add_argument("--out", default=str(REPO / "results/phone_measure.json"))
    a = ap.parse_args()

    rss_start = proc_status_mb("VmRSS")
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    x = preprocess(Path(a.image))
    sess.run(None, {inp: x})  # warm-up
    rss_loaded = proc_status_mb("VmRSS")

    idle = battery_sample()
    samples, stop = [], threading.Event()

    def sampler():
        while not stop.is_set():
            samples.append(battery_sample())
            stop.wait(1.0)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    lat = []
    t0 = time.time()
    while len(lat) < a.runs or (time.time() - t0) < a.min_seconds:
        t = time.perf_counter()
        sess.run(None, {inp: x})
        lat.append((time.perf_counter() - t) * 1000)
    wall = time.time() - t0
    stop.set(); th.join()

    cur = [abs(s["current_uA"]) for s in samples if s["current_uA"] is not None]
    volt = [s["voltage_uV"] for s in samples if s["voltage_uV"]]
    power_w = None
    if cur and volt:
        power_w = statistics.mean(cur) / 1e6 * statistics.mean(volt) / 1e6
        # some kernels report mA / mV instead of uA / uV; flag implausible values
        if not (0.05 < power_w < 30):
            power_w = None

    res = {
        "platform": {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version()},
        "model": Path(a.model).name,
        "runs": len(lat),
        "latency_ms": {"mean": statistics.mean(lat), "p50": statistics.median(lat),
                       "min": min(lat), "max": max(lat)},
        "loop_seconds": wall,
        "ram_mb": {"rss_before_model": rss_start, "rss_after_model_load": rss_loaded,
                   "rss_end": proc_status_mb("VmRSS"), "peak_hwm": proc_status_mb("VmHWM")},
        "battery": {"idle_sample": idle, "n_samples_during_inference": len(samples),
                    "mean_abs_current_mA": statistics.mean(cur) / 1000 if cur else None,
                    "mean_voltage_V": statistics.mean(volt) / 1e6 if volt else None,
                    "estimated_device_power_W": power_w,
                    "note": "Whole-device draw while the loop runs (screen on). Null = not exposed by this phone."},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
