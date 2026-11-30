#!/usr/bin/env python3
"""Offline Flask demo: INT8/FP32 ONNX vision + OpenCV severity + 4-language KB.

No CDN, no network calls at request time. Bind to localhost by default so a
Windows / Linux laptop can run the Phase 1 demo in airplane mode.
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory, url_for

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from advisory.runner import advise, LANGS  # noqa: E402
from vision.pipeline import VisionEngine, uncertainty_gate  # noqa: E402
from vision.severity import estimate_severity  # noqa: E402

UPLOAD = REPO / "app" / "uploads"
UPLOAD.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

_ENGINE = None
_ENGINE_ERROR = None


def get_engine():
    global _ENGINE, _ENGINE_ERROR
    if _ENGINE is None and _ENGINE_ERROR is None:
        try:
            _ENGINE = VisionEngine(prefer="auto")
        except Exception as e:
            _ENGINE_ERROR = str(e)
    return _ENGINE


@app.get("/")
def index():
    eng = get_engine()
    return render_template(
        "index.html",
        backend=(eng.backend if eng else "unavailable"),
        n_classes=(len(eng.labels) if eng else 0),
        engine_error=_ENGINE_ERROR,
        langs=[
            ("en", "English"),
            ("hi", "हिन्दी"),
            ("te", "తెలుగు"),
            ("pa", "ਪੰਜਾਬੀ"),
        ],
    )


@app.get("/uploads/<path:name>")
def uploads(name):
    return send_from_directory(UPLOAD, name)


@app.post("/api/predict")
def api_predict():
    eng = get_engine()
    if eng is None:
        return jsonify({"ok": False, "error": _ENGINE_ERROR or "model not loaded"}), 500
    lang = (request.form.get("lang") or "en").strip().lower()
    if lang not in LANGS:
        lang = "en"
    f = request.files.get("image")
    if not f or not f.filename:
        f = request.files.get("camera")
    if not f or not f.filename:
        return jsonify({"ok": False, "error": "Please choose a leaf or pest photo."}), 400
    suffix = Path(f.filename).suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
        suffix = ".jpg"
    name = f"{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:8]}{suffix}"
    path = UPLOAD / name
    f.save(path)
    overlay_name = f"overlay_{name}.jpg"
    overlay_path = UPLOAD / overlay_name

    import cv2
    img = cv2.imread(str(path))
    if img is None:
        return jsonify({"ok": False, "error": "Could not read that image."}), 400
    pred = eng.predict(img)
    healthy = pred["label"].lower().endswith("healthy") or "___healthy" in pred["label"].lower()
    sev = estimate_severity(img, pred_is_healthy=healthy)
    cv2.imwrite(str(overlay_path), sev.overlay_bgr)
    gate = uncertainty_gate(pred, sev)
    crop, _, disease = pred["label"].partition("___")
    card = advise(
        pred["label"], lang=lang, severity_tier=sev.tier,
        escalate=gate["escalate"], crop=crop, disease=disease, pred=pred,
    )
    return jsonify({
        "ok": True,
        "prediction": pred,
        "severity": sev.to_dict(),
        "gate": gate,
        "crop": crop,
        "disease": disease or pred["label"],
        "advisory": card,
        "image_url": url_for("uploads", name=name),
        "overlay_url": url_for("uploads", name=overlay_name),
        "device_note": (
            f"Vision backend: {pred['backend']} on this computer. "
            "Latency here is an x86 laptop/dev measurement, not an Arm phone or Pi 5 figure."
            if pred.get("backend", "").startswith("onnx") else
            f"Vision backend: {pred['backend']}."
        ),
    })


def main():
    host = os.environ.get("BHARAT_HOST", "127.0.0.1")
    port = int(os.environ.get("BHARAT_PORT", "5000"))
    print(f"Bharat Field Assistant  http://{host}:{port}  (offline, no CDN)")
    get_engine()
    if _ENGINE:
        print(f"Loaded vision backend={_ENGINE.backend} classes={len(_ENGINE.labels)}")
    else:
        print("WARNING: vision model not loaded:", _ENGINE_ERROR)
        print("Train first:  python vision/train.py")
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
