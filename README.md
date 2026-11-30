# Bharat Field Assistant

**Bharat AI-SoC Challenge 2026–27 — Problem Statement 1**  
Offline crop-disease and pest Field Assistant for farmers.

Team: **Atluri Sriya** and **Gauri Gupta**, NIT Delhi  
Faculty mentor: **Dr. Dhandapani Vaithiyanathan**

This repository is a complete Phase 1 package. The official demo runs **fully offline on an Arm Android phone** (Termux + a local Flask app, including in airplane mode). The same code also runs on a Windows or Linux laptop, and can later be deployed on a Raspberry Pi 5 + Hailo AI HAT+.

---

## What the system does

A farmer (or a judge) photographs a leaf, ear, cane or pest. The app, with **no internet**:

- classifies the crop disease or pest with a Hailo-friendly **MobileNetV2** model (**INT8 ONNX**, **167 classes**) on the phone or laptop; a `.hef` can be used later on a Pi with an AI HAT+;
- estimates **severity** (Healthy / Mild / Moderate / Severe) from the diseased-pixel / leaf-area ratio and draws an overlay;
- if confidence is low, the top-2 classes are close, or symptoms look severe, it **escalates to the nearest KVK / extension officer**;
- returns a short **grounded advisory** in **English, Hindi, Telugu or Punjabi**, with stronger India-region guidance for wheat–rice–sugarcane belts (Punjab, Haryana, western UP, Maharashtra, Andhra Pradesh, Telangana).

Priority crops are **wheat, rice and sugarcane**, then **corn**, then horticulture crops and 102 insect pests.

Advice is looked up from a curated knowledge base. Pesticide **doses are not invented**. The optional Llama 3.2 1B Instruct ExecuTorch `.pte` (when you have Hugging Face access) may only *rephrase* that card; if the `.pte` is absent, the KB text is shown as-is.

---

## Phase 1 results (Arm Android phone)

| Metric | Value |
| --- | --- |
| Model | MobileNetV2, INT8 ONNX, 167 classes |
| Model size | **2.82 MB** INT8 (FP32: **9.72 MB**) |
| Vision latency on the phone | **~28–30 ms** per image (INT8) |
| INT8 test accuracy | rice **82.8%**, sugarcane **85.9%**, corn **88.7%**, wheat **73.0%**, overall **68.6%** |
| Languages | English, Hindi, Telugu, Punjabi |
| Network | None (airplane mode) |

All accuracy figures are on held-out test data. Full tables, plots and limitations are in `report/phase1_report.pdf`.

---

## How to run it

### Mode 1 — Arm Android phone (Phase 1 airplane-mode demo)

This is the official Phase 1 path. Full notes are in **[ANDROID.md](ANDROID.md)**.

1. Install [Termux](https://termux.dev/) from the official site or F-Droid (not a stale Play Store build).
2. In Termux:

```bash
pkg update && pkg install python opencv-python git
pip install onnxruntime flask pillow numpy
```

3. Copy this repo (or at least `app/`, `advisory/`, `vision/`, and `models/android/`) onto the phone, for example into `~/bharat-ai-soc-ps1`. Point `models/crop_pest_vision_int8.onnx` and `models/labels.json` at the copied files, or keep them under `models/android/` and symlink.
4. Start the Flask app: `python app/app.py` (or `bash run_local.sh` if you created a venv).
5. Open `http://127.0.0.1:5000` in the phone browser.
6. Turn on **airplane mode**. Take a photo with the camera or choose one from the gallery, switch English / हिन्दी / తెలుగు / ਪੰਜਾਬੀ, and review the class, confidence, severity overlay and advisory.

The UI has no CDN and makes no cloud calls. Llama 3.2 1B `.pte` is optional and large (~1.76 GB, ~2 GB peak RAM). A 4 GB phone should use the grounded KB only. Export the LLM with `advisory/setup_executorch_llama.sh` after accepting the Meta licence; **never commit those weights**.

### Mode 2 — Offline laptop demo (Windows or Linux)

1. Install Python 3.10+ if needed.
2. The trained INT8 model is already in this repo at `models/crop_pest_vision_int8.onnx`. To retrain from scratch you need the datasets in a local data directory, then:

```bash
python vision/prepare_datasets.py
python vision/train.py              # ~15–25 minutes on a CPU
```

3. One-click start:

- **Linux / macOS:** `./run_local.sh`
- **Windows:** double-click `run_local.bat`

4. Open http://127.0.0.1:5000 and drop a leaf photo. The UI has no CDN and makes no cloud calls.

### Mode 3 — Raspberry Pi 5 + Hailo AI HAT+ (Phase 2 / lab)

Two pipelines, as required by the problem statement:

| Pipeline | Model | Runtime | Hardware |
| --- | --- | --- | --- |
| Vision | MobileNetV2 INT8 | HailoRT `.hef` | Hailo-8L on the AI HAT+ (ONNX fallback if the HAT is absent) |
| Advisory | Llama 3.2 1B Instruct (optional) | ExecuTorch `.pte` on the Pi CPU | Pi 5 ARM CPU; KB fallback if `.pte` is missing |

Steps, once the hardware is in hand:

1. On a PC with the Hailo Dataflow Compiler: `bash vision/compile_hailo_hef.sh` (uses `models/crop_pest_vision_fp32.onnx` and the 100-image `models/hailo_calib/` set).
2. Copy `crop_pest_vision.hef` to the Pi. `VisionEngine` prefers Hailo automatically when HailoRT and the `.hef` are present.
3. On the Pi: `bash advisory/setup_pi5_executorch.sh`, then copy `llama3_2_1b_instruct_q8.pte` if you have exported it.
4. Measure on the device: `python benchmarks/benchmark_pi5.py`.

---

## Datasets (priority crops first)

PlantVillage does **not** contain wheat, rice, sugarcane or millets, so those were added from open Indian / field sources and trained with a **higher sampling weight**.

| Source | Role | Notes |
| --- | --- | --- |
| PlantVillage (unaugmented) | Lab leaves, 38 classes | Background class dropped |
| PlantDoc | Official test as a **field** generalisation set | Mapped onto PlantVillage names where confident |
| Sethy et al. rice (India) | Rice blight / blast / brown spot / tungro | Priority crop |
| Rice bacterial/fungal (raw) | Rice healthy + scald, sheath blight, hispa, … | Priority crop |
| Sugarcane, Daphal & Koli (Maharashtra, Mendeley) + Yaswanth 5-class set | Red rot, mosaic, rust, yellow leaf, white leaf, healthy | Priority crop |
| AgriDrone classified wheat folders + AgML / GDFC-YOLO wheat detection (Ma 2024; Qian et al. 2025) | Yellow (stripe) rust, brown (leaf) rust, scab/FHB, powdery mildew, glume blotch, healthy, … | Priority crop. AgML category IDs were verified against the paper’s Table 1 instance counts. |
| IP102 v1.1 (official) | 102 pest species | Cereal pests (rice, wheat, maize, …) up-weighted |
| Pearl millet (Zenodo 17086194) | Not acquired | The download was blocked (HTTP 403); documented honestly, millet accuracy left blank |

Exact counts are in `results/dataset_summary.json`.

---

## Model and training

- Architecture: **MobileNetV2** (ImageNet transfer, Hailo-friendly, static `1×3×224×224`, ONNX opset 13, input `input`, output `logits`).
- 2-stage training on CPU: frozen backbone, then last 6 blocks. Time budget ~15–25 minutes.
- `WeightedRandomSampler`: Wheat / Rice / Sugarcane ×3.2, Corn / Millets ×2.0, cereal pests ×1.6.
- Exports: `models/crop_pest_vision.pt`, `crop_pest_vision_fp32.onnx`, `crop_pest_vision_int8.onnx` (ONNX Runtime INT8 PTQ), 100-image `models/hailo_calib/`.
- Metrics and plots: `results/metrics.json`, `results/training_curves.png`, confusion matrices. Per-crop accuracy is reported for Wheat, Rice, Sugarcane, Corn, Fruits/Others, Millets (if present), and Pests.
- Field test: PlantDoc official test. Pest test: IP102 official test split.

---

## Repository map

```
run_local.sh / run_local.bat   one-click offline laptop demo
app/                           Flask UI (no CDN); camera or gallery upload
vision/                        dataset prep, train, severity, ONNX/Hailo infer, compile_hailo_hef.sh
advisory/                      4-language KB, ExecuTorch runner, Llama / Pi 5 setup scripts
scripts/export_android_vision.py
scripts/smoke_test.py
benchmarks/benchmark_pi5.py    tags the host automatically
ANDROID.md                     phone filming and Termux steps
report/                        Phase 1 report (.md, .docx, .pdf)
models/                        weights and calib (no Llama weights)
results/                       metrics, plots, dataset_summary.json
```

---

## Submission checklist (organizers)

- Public GitHub link to this repo.
- Demo video of the Arm Android phone running in airplane mode (see ANDROID.md).
- Phase 1 report: `report/phase1_report.pdf`, `report/phase1_report.docx` and `report/phase1_report.md`.
- Submit **once** via the official form: https://forms.gle/3KyscquPFG8rS9ASA

---

## Licence and data use

Code in this repository is for the Bharat AI-SoC Challenge submission. Dataset licences remain with the original authors (PlantVillage, PlantDoc, IP102, Sethy, Daphal & Koli / Mendeley, AgML / Qian et al., AgriDrone, etc.). Llama 3.2 weights are Meta’s, gated, and must not be redistributed from this repo.
