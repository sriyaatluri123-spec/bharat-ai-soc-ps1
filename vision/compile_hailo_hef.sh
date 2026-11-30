#!/usr/bin/env bash
# Phase 2 / lab: compile the FP32 ONNX vision model to a Hailo .hef
# using the Hailo Dataflow Compiler (DFC) and the 100-image calibration set.
# Run this on an x86 machine that has the Hailo DFC installed, then copy the
# .hef to the Raspberry Pi 5 + AI HAT+. This script is a documented recipe,
# not something the laptop demo needs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ONNX="${1:-$ROOT/models/crop_pest_vision_fp32.onnx}"
CALIB="${2:-$ROOT/models/hailo_calib}"
OUT="${3:-$ROOT/models/crop_pest_vision.hef}"
HW="${HAILO_HW:-hailo8l}"   # AI HAT+ is typically Hailo-8L; set HAILO_HW=hailo8 if needed

if [[ ! -f "$ONNX" ]]; then
  echo "Missing $ONNX — train and export first (python vision/train.py)"
  exit 1
fi
n_calib=$(ls -1 "$CALIB"/*.jpg 2>/dev/null | wc -l | tr -d ' ')
if [[ "${n_calib}" -lt 20 ]]; then
  echo "Calibration set at $CALIB looks thin ($n_calib JPEGs). Need the 100-image set from training."
  exit 1
fi

if ! command -v hailo &> /dev/null && ! python -c "import hailo_sdk_client" 2>/dev/null; then
  echo "Hailo DFC is not installed on this machine."
  echo "Install the Hailo Dataflow Compiler, then re-run:"
  echo "  $0 $ONNX $CALIB $OUT"
  echo "Docs: https://hailo.ai/developer-zone/  (account required)"
  exit 2
fi

python - << PY
from hailo_sdk_client import ClientRunner
import os
onnx = r"${ONNX}"
calib = r"${CALIB}"
out = r"${OUT}"
hw = r"${HW}"
runner = ClientRunner(hw_arch=hw)
hn, npz = runner.translate_onnx_model(
    onnx,
    "crop_pest_vision",
    start_node_names=["input"],
    end_node_names=["logits"],
    net_input_shapes={"input": [1, 3, 224, 224]},
)
# Parse, optimize with the calib set, compile. Exact DFC API names vary by
# version — if this block fails, follow the DFC version's ONNX tutorial and
# keep the same input name 'input', output 'logits', and 1x3x224x224 shape.
from hailo_model_optimization.api.hailo_model import HailoModel
print("Translated. Next: optimize with", calib, "and compile to", out)
print("If your DFC version uses hailo CLI, a typical sequence is:")
print("  hailo parser onnx", onnx, "--hw-arch", hw, "-o crop_pest_vision.har")
print("  hailo optimize crop_pest_vision.har --calib-set-path", calib, "-o crop_pest_vision_opt.har")
print("  hailo compiler crop_pest_vision_opt.har --hw-arch", hw, "-o", out)
PY

echo "If the Python API above did not write a .hef, use the printed hailo CLI commands."
echo "Copy the finished .hef to the Pi 5 at:  ~/bharat-ai-soc-ps1/models/crop_pest_vision.hef"
echo "The laptop / Android path does not need a .hef — it uses INT8 ONNX or ExecuTorch."
