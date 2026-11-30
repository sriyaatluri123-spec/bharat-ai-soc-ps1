#!/usr/bin/env bash
# Phase 2 / lab: compile the FP32 ONNX vision model to a Hailo .hef
# using the Hailo Dataflow Compiler (DFC) and the 100-image calibration set.
# Run this on an x86 machine that has the Hailo DFC installed, then copy the
# .hef to the Raspberry Pi 5 + AI HAT+. The Phase 1 phone demo does not need it.
#
# Inputs already in this repository:
#   models/crop_pest_vision_fp32.onnx   (input "input" 1x3x224x224, output "logits")
#   models/hailo_calib/calib_*.jpg      (100 calibration images)
#
# Usage:
#   bash vision/compile_hailo_hef.sh                  # compile (needs Hailo DFC)
#   bash vision/compile_hailo_hef.sh --check          # only validate inputs and build the calib .npy
#   bash vision/compile_hailo_hef.sh [ONNX] [CALIB_DIR] [OUT_HEF]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then CHECK_ONLY=1; shift; fi
ONNX="${1:-$ROOT/models/crop_pest_vision_fp32.onnx}"
CALIB="${2:-$ROOT/models/hailo_calib}"
OUT="${3:-$ROOT/models/crop_pest_vision.hef}"
HW="${HAILO_HW:-hailo8l}"   # AI HAT+ is typically Hailo-8L; set HAILO_HW=hailo8 if needed
PY="${PYTHON:-python3}"
CALIB_NPY="${OUT%.hef}_calib.npy"

if [[ ! -f "$ONNX" ]]; then
  echo "Missing $ONNX. Re-create it with: python vision/train.py (writes models/crop_pest_vision_fp32.onnx)"
  exit 1
fi
n_calib=$(ls -1 "$CALIB"/*.jpg 2>/dev/null | wc -l | tr -d ' ')
if [[ "${n_calib}" -lt 20 ]]; then
  echo "Calibration set at $CALIB has only $n_calib JPEGs (need >= 20; the repo ships 100 in models/hailo_calib/)."
  exit 1
fi
echo "ONNX:  $ONNX"
echo "Calib: $CALIB ($n_calib images)"

# Build the calibration tensor the DFC expects: float32, NHWC, 224x224, same
# ImageNet mean/std normalisation as training (needs only numpy + Pillow).
"$PY" - "$CALIB" "$CALIB_NPY" << 'PY'
import sys, glob
import numpy as np
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
mean = np.array([0.485, 0.456, 0.406], np.float32)
std = np.array([0.229, 0.224, 0.225], np.float32)
arr = []
for p in sorted(glob.glob(src + "/*.jpg")):
    im = Image.open(p).convert("RGB").resize((224, 224))
    arr.append((np.asarray(im, np.float32) / 255.0 - mean) / std)
arr = np.stack(arr).astype(np.float32)
np.save(dst, arr)
print("calib tensor", arr.shape, "->", dst)
PY

if [[ "$CHECK_ONLY" == 1 ]]; then
  echo "Check passed. Inputs are ready for the Hailo DFC."
  exit 0
fi

if ! "$PY" -c "import hailo_sdk_client" 2>/dev/null; then
  echo "Hailo DFC (hailo_sdk_client) is not installed on this machine."
  echo "Install the Hailo Dataflow Compiler, then re-run:  $0 $ONNX $CALIB $OUT"
  echo "Docs: https://hailo.ai/developer-zone/  (account required)"
  exit 2
fi

"$PY" - "$ONNX" "$CALIB_NPY" "$OUT" "$HW" << 'PY'
import sys
import numpy as np
from hailo_sdk_client import ClientRunner
onnx, calib_npy, out, hw = sys.argv[1:5]
runner = ClientRunner(hw_arch=hw)
runner.translate_onnx_model(
    onnx, "crop_pest_vision",
    start_node_names=["input"], end_node_names=["logits"],
    net_input_shapes={"input": [1, 3, 224, 224]},
)
runner.optimize(np.load(calib_npy))
hef = runner.compile()
with open(out, "wb") as f:
    f.write(hef)
print("wrote", out)
PY

echo "Copy the .hef to the Pi 5 at:  ~/bharat-ai-soc-ps1/models/crop_pest_vision.hef"
