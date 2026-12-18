#!/usr/bin/env bash
# Fetch the NemoChonk Nano model and the Pixtral vision projector.
# Requires a Hugging Face CLI login if the model repository is gated:
#   hf auth login         (new CLI; older name: huggingface-cli login)
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-models/nemochonk-95b}"
ASSET_DIR="${ASSET_DIR:-models}"
HF="${HF:-hf}"
command -v "$HF" >/dev/null 2>&1 || HF=huggingface-cli

# 1) Main model (Mistral native format: params.json, tekken.json, 4 consolidated-*.safetensors)
"$HF" download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir "$MODEL_DIR"

# 2) Vision projector (Pixtral 30-layer encoder + patch merger + adapter, BF16 GGUF)
"$HF" download ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf \
  --local-dir "$ASSET_DIR"

echo
echo "Model:    $MODEL_DIR"
echo "mmproj:   $ASSET_DIR/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
