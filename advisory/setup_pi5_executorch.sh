#!/usr/bin/env bash
# Phase 2: install ExecuTorch runtime deps on a Raspberry Pi 5 (Arm64 Linux)
# so Llama 3.2 1B .pte can run on the CPU. Vision on the Pi preferably uses
# the Hailo .hef (see vision/compile_hailo_hef.sh); this script is the
# advisory half of the two-pipeline split.
set -euo pipefail
echo "== Pi 5 ExecuTorch setup (advisory pipeline) =="
echo "1. Use a 64-bit Raspberry Pi OS on a Pi 5 (8 GB or 16 GB recommended)."
echo "2. sudo apt update && sudo apt install -y python3-venv python3-pip cmake g++ git"
echo "3. Follow https://pytorch.org/executorch/stable/getting-started-setup.html"
echo "   for aarch64, or install a prebuilt executorch wheel if one matches your OS."
echo "4. Copy llama3_2_1b_instruct_q8.pte (from advisory/setup_executorch_llama.sh)"
echo "   to models/ on the Pi. Peak RAM is about 2.07 GB for the 1.76 GB INT8 model."
echo "5. Export BHARAT_LLAMA_PTE to that path. The Flask app / runner will then"
echo "   try to phrase KB cards with Llama; without the .pte they still work offline."
echo "6. For Hailo vision: install HailoRT on the Pi, copy crop_pest_vision.hef,"
echo "   and the VisionEngine will prefer Hailo automatically."
echo
echo "Do not treat x86 laptop latency as a Pi 5 measurement. Use:"
echo "  python benchmarks/benchmark_pi5.py"
echo "on the Pi (or an Arm Android phone via Termux) and record [TO MEASURE ON ARM] fields."
