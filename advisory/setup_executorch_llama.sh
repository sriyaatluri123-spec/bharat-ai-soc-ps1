#!/usr/bin/env bash
# Download Meta Llama 3.2 1B Instruct and export an ExecuTorch .pte (INT8 / XNNPACK)
# for Arm Android or Raspberry Pi 5 CPU. NEVER commit the weights or the .pte
# (it is ~1.7 GB). Requires a Hugging Face account with access to the Llama 3.2
# gated repo:  https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${BHARAT_LLAMA_DIR:-$ROOT/models}"
mkdir -p "$OUT_DIR" "$ROOT/advisory/weights"
echo "== Bharat AI-SoC PS1: Llama 3.2 1B ExecuTorch export =="
echo "Output directory: $OUT_DIR"
echo
echo "1) Accept the licence and log in to Hugging Face:"
echo "     huggingface-cli login"
echo "   Model card: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct"
echo
echo "2) Recommended: follow the official ExecuTorch Llama guide (XNNPACK, INT8):"
echo "     https://pytorch.org/executorch/stable/llm/llama-demo-android.html"
echo "     https://github.com/pytorch/executorch/tree/main/examples/models/llama"
echo
echo "   Typical flow (versions change — prefer the official README):"
echo "     git clone https://github.com/pytorch/executorch.git"
echo "     cd executorch && git submodule update --init --recursive"
echo "     python -m examples.models.llama.export_llama \\"
echo "       --checkpoint /path/to/Llama-3.2-1B-Instruct \\"
echo "       --params examples/models/llama/params/llama3_2/1B_instruct.json \\"
echo "       --use_kv_cache --xnnpack --q8c0s \\"
echo "       --output_name $OUT_DIR/llama3_2_1b_instruct_q8.pte"
echo
echo "3) Copy the .pte to:"
echo "     $OUT_DIR/llama3_2_1b_instruct_q8.pte"
echo "   On Android, also copy it into the ExecuTorch Llama demo app's model folder,"
echo "   or into Termux at ~/bharat-ai-soc-ps1/models/ ."
echo
echo "4) Expected size (from mentoring materials): ~1.76 GB model, ~2.07 GB peak"
echo "   RAM on a Pi 5 16 GB. A 4/6/8 GB Android phone may need a smaller"
echo "   quantized build or should run the grounded KB-only path (always works offline)."
echo
echo "This script does not download gated weights. The laptop demo and the"
echo "airplane-mode phone demo both work without Llama: the Flask app and the"
echo "KB runner already return grounded English / Hindi / Telugu / Punjabi advice."
