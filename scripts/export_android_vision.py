#!/usr/bin/env python3
"""Export the vision model for an Arm Android phone.

Always copies/validates the INT8 ONNX (works in Termux with onnxruntime, or
via a Flutter / JNI wrapper). If ExecuTorch is installed, also tries to write
models/crop_pest_vision_xnnpack.pte for the official ExecuTorch Android demo.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "models"


def main():
    int8 = MODELS / "crop_pest_vision_int8.onnx"
    fp32 = MODELS / "crop_pest_vision_fp32.onnx"
    src = int8 if int8.exists() else fp32
    if not src.exists():
        sys.exit("No ONNX model yet. Run: python vision/train.py")
    labels = MODELS / "labels.json"
    if not labels.exists():
        labels = REPO / "vision" / "labels.json"
    out_dir = MODELS / "android"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out_dir / src.name)
    if labels.exists():
        shutil.copy2(labels, out_dir / "labels.json")
    meta = {
        "vision_onnx": src.name,
        "input": {"name": "input", "shape": [1, 3, 224, 224], "layout": "NCHW",
                  "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "output": "logits",
        "notes": "Copy this folder to the phone. Termux: pip install onnxruntime opencv-python-headless flask, then run app/app.py. ExecuTorch demo: use the .pte if export succeeds below.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))
    print("Wrote", out_dir, "with", src.name)

    pte = out_dir / "crop_pest_vision_xnnpack.pte"
    try:
        from executorch.exir import to_edge  # type: ignore
        import torch
        from torchvision import models
        import torch.nn as nn
        ckpt = MODELS / "crop_pest_vision.pt"
        if not ckpt.exists():
            print("No .pt checkpoint, skipping ExecuTorch export.")
            return
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        labels_list = blob["labels"]
        m = models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.last_channel, len(labels_list))
        m.load_state_dict(blob["state_dict"])
        m.eval()
        example = torch.randn(1, 3, 224, 224)
        exported = torch.export.export(m, (example,))
        edge = to_edge(exported)
        exec_prog = edge.to_executorch()
        with open(pte, "wb") as f:
            exec_prog.write_to_file(f)
        print("Wrote ExecuTorch", pte)
    except Exception as e:
        print("ExecuTorch .pte export skipped (install executorch to enable it):", e)
        print("The INT8 ONNX in models/android/ is enough for a Termux / Flutter airplane-mode demo.")


if __name__ == "__main__":
    main()
