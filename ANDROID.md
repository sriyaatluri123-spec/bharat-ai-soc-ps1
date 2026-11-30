# Arm Android phone demo (Phase 1 airplane-mode video)

Sriya and Gauri do **not** need a Raspberry Pi 5 or a Hailo AI HAT+ for Phase 1. Mentoring Q&A allows teams to develop on a laptop (x86) and film the official offline demo on an **Arm Android phone**. This folder is set up for that path.

The laptop Flask app already runs fully offline. The phone demo is the Arm measurement + the 2-minute 1080p airplane-mode video.

## What to copy onto the phone

After training (`python vision/train.py`) and export:

```bash
python scripts/export_android_vision.py
```

That writes `models/android/` containing:

- `crop_pest_vision_int8.onnx` (or FP32 if INT8 is missing)
- `labels.json`
- `manifest.json` (input name `input`, shape `1×3×224×224`, ImageNet mean/std)
- `crop_pest_vision_xnnpack.pte` — only if ExecuTorch is installed on the export machine

Also copy, if you want on-device advice in four languages:

- `advisory/kb.json`
- optionally `advisory/kb.py` + `advisory/runner.py`

Llama 3.2 1B Instruct `.pte` is **optional**. It is ~1.76 GB and wants ~2 GB of peak RAM. A 4 GB phone should use the grounded KB only. Export it on a PC with `advisory/setup_executorch_llama.sh` after you have Hugging Face access; never commit the weights.

## Option A — Termux (fastest way to film)

1. Install [Termux](https://termux.dev/) from the official site or F-Droid (not a stale Play Store build).
2. In Termux:

```bash
pkg update && pkg install python opencv-python git
pip install onnxruntime flask pillow numpy
```

3. Copy this repo (or at least `app/`, `advisory/`, `vision/`, `models/android/`) onto the phone, e.g. into `~/bharat-ai-soc-ps1`. Point `models/crop_pest_vision_int8.onnx` and `models/labels.json` at the files you copied (or keep them under `models/android/` and symlink).
4. Start the same Flask app: `python app/app.py` (or `bash run_local.sh` if you created a venv).
5. Open `http://127.0.0.1:5000` in the phone browser.
6. Turn on **Airplane mode**. Photograph a leaf / pest, switch English / हिन्दी / తెలుగు / ਪੰਜਾਬੀ, and film the 16:9 1080p clip.

This is a real Arm Android offline demo: INT8 ONNX + OpenCV severity + grounded KB. It does not need Hailo.

## Option B — Official ExecuTorch Android demo app

1. Export `models/android/crop_pest_vision_xnnpack.pte` with `scripts/export_android_vision.py` on a machine that has ExecuTorch.
2. Follow the official guides (APIs change between releases — use the current README):
   - https://pytorch.org/executorch/stable/llm/llama-demo-android.html
   - https://github.com/pytorch/executorch/tree/main/examples/demo-apps/android
3. Drop the vision `.pte` and, if you have it, `llama3_2_1b_instruct_q8.pte` into the app’s model folder.
4. Build and install the demo APK, then film in airplane mode. If Llama will not load on your phone, keep the vision `.pte` (or ONNX) and show the KB text from Option A / a simple screen of `kb.json`.

## Option C — Flutter (optional wrapper)

A Flutter app can call the same INT8 ONNX model through `onnxruntime_flutter` (or an ExecuTorch FFI plugin) and render `advisory/kb.json` in the four scripts. This repo does not vendor a full Flutter project; if you go this way, reuse `models/android/manifest.json` and do not add a network permission you do not need. The airplane-mode test is the point.

## What to say in the video

- The phone is in airplane mode (show the status bar).
- A field-style leaf or pest photo is taken or picked.
- The app returns a class, a confidence, a Healthy / Mild / Moderate / Severe overlay, and advice in at least two of: English, Hindi, Telugu, Punjabi.
- If the model is unsure or the case is severe, the KVK escalation banner appears.
- Optionally show a second crop (wheat or rice or sugarcane).

## Measurements

Run on the phone (Termux):

```bash
python benchmarks/benchmark_pi5.py
```

The script labels the host as Arm and writes `results/benchmark_arm_*.json`. Laptop numbers in `results/benchmark_x86_dev_*.json` are **not** Arm figures. For RAM and power on the phone, run `python scripts/measure_phone.py` in Termux (see README). In the report, RAM and power are listed as to be measured until that run is done.
