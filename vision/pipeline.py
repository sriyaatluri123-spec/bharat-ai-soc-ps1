#!/usr/bin/env python3
"""Vision inference: HailoRT .hef on Pi 5, else ONNX Runtime INT8/FP32 fallback."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .severity import estimate_severity, SeverityResult

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "models"
LABELS_PATH = REPO / "vision" / "labels.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_labels(path: Path | None = None):
    p = path or LABELS_PATH
    if not p.exists():
        p = MODELS / "labels.json"
    return json.loads(p.read_text())["labels"]


def preprocess_bgr(image_bgr, size=224):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))[None, ...].astype(np.float32)
    return x


def entropy(prob: np.ndarray) -> float:
    p = np.clip(prob, 1e-8, 1.0)
    return float(-(p * np.log(p)).sum())


class VisionEngine:
    def __init__(self, prefer="auto"):
        self.labels = load_labels()
        self.backend = None
        self.session = None
        self.hef = None
        self._init_backend(prefer)

    def _init_backend(self, prefer):
        hef = MODELS / "crop_pest_vision.hef"
        if prefer in ("auto", "hailo") and hef.exists():
            try:
                from hailo_platform import (HEF, VDevice, HailoStreamInterface,
                                            InferVStreams, ConfigureParams, InputVStreamParams,
                                            OutputVStreamParams, FormatType)
                self._hailo_mods = dict(
                    HEF=HEF, VDevice=VDevice, HailoStreamInterface=HailoStreamInterface,
                    InferVStreams=InferVStreams, ConfigureParams=ConfigureParams,
                    InputVStreamParams=InputVStreamParams, OutputVStreamParams=OutputVStreamParams,
                    FormatType=FormatType,
                )
                self.hef_path = hef
                self.backend = "hailo"
                return
            except Exception as e:
                print("HailoRT unavailable, falling back to ONNX:", e)
        import onnxruntime as ort
        int8 = MODELS / "crop_pest_vision_int8.onnx"
        fp32 = MODELS / "crop_pest_vision_fp32.onnx"
        path = int8 if int8.exists() else fp32
        if not path.exists():
            raise FileNotFoundError("No vision model found under models/")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.backend = "onnxint8" if path.name.endswith("int8.onnx") else "onnxfp32"
        self.model_path = path

    def _infer_onnx(self, x: np.ndarray) -> np.ndarray:
        logits = self.session.run(None, {self.input_name: x})[0][0]
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def _infer_hailo(self, image_bgr) -> np.ndarray:
        # Minimal HailoRT infer — compiled HEF expected to take 224x224 RGB uint8 or normalized float
        # depending on DFC settings in compile_hailo_hef.sh
        m = self._hailo_mods
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (224, 224))
        inp = np.expand_dims(rgb, 0)
        with m["VDevice"]() as target:
            hef = m["HEF"](str(self.hef_path))
            cfg = m["ConfigureParams"].create_from_hef(hef, interface=m["HailoStreamInterface"].PCIe)
            network_groups = target.configure(hef, cfg)
            network_group = network_groups[0]
            network_group_params = network_group.create_params()
            in_params = m["InputVStreamParams"].make_from_network_group(
                network_group, quantized=False, format_type=m["FormatType"].UINT8)
            out_params = m["OutputVStreamParams"].make_from_network_group(
                network_group, quantized=False, format_type=m["FormatType"].FLOAT32)
            with m["InferVStreams"](network_group, in_params, out_params) as infer:
                with network_group.activate(network_group_params):
                    in_name = list(infer.get_input_vstream_infos())[0].name
                    out = infer.infer({in_name: inp})
                    arr = list(out.values())[0]
        logits = np.array(arr).reshape(-1)
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def predict(self, image_bgr, topk=5):
        t0 = time.perf_counter()
        if self.backend == "hailo":
            prob = self._infer_hailo(image_bgr)
        else:
            x = preprocess_bgr(image_bgr)
            prob = self._infer_onnx(x)
        ms = (time.perf_counter() - t0) * 1000
        idx = int(prob.argmax())
        k = min(topk, len(self.labels))
        top = np.argsort(-prob)[:k]
        return {
            "label": self.labels[idx],
            "confidence": float(prob[idx]),
            "entropy": entropy(prob),
            "topk": [{"label": self.labels[int(i)], "confidence": float(prob[int(i)])} for i in top],
            "latency_ms": ms,
            "backend": self.backend,
            "n_classes": len(self.labels),
        }


def uncertainty_gate(pred: dict, severity: SeverityResult, conf_thresh=0.45, entropy_thresh=3.2):
    """Flag low-confidence or severe cases for KVK / extension escalation."""
    reasons = []
    if pred["confidence"] < conf_thresh:
        reasons.append("low_confidence")
    if pred["entropy"] > entropy_thresh:
        reasons.append("high_entropy")
    if severity.tier == "Severe":
        reasons.append("severe_symptoms")
    # If top-2 are close
    if len(pred["topk"]) >= 2 and abs(pred["topk"][0]["confidence"] - pred["topk"][1]["confidence"]) < 0.08:
        reasons.append("ambiguous_top2")
    escalate = bool(reasons)
    return {
        "escalate": escalate,
        "reasons": reasons,
        "message_key": "escalate_kvk" if escalate else "ok",
    }


def run_vision(image_path: str, overlay_path: str | None = None) -> dict:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    eng = VisionEngine()
    pred = eng.predict(img)
    healthy = pred["label"].lower().endswith("healthy") or "___healthy" in pred["label"].lower()
    sev = estimate_severity(img, pred_is_healthy=healthy)
    if overlay_path:
        Path(overlay_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(overlay_path), sev.overlay_bgr)
    gate = uncertainty_gate(pred, sev)
    crop, _, disease = pred["label"].partition("___")
    return {
        "prediction": pred,
        "severity": sev.to_dict(),
        "gate": gate,
        "crop": crop,
        "disease": disease or pred["label"],
        "overlay_path": overlay_path,
    }
