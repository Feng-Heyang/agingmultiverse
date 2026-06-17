#!/usr/bin/env bash
# Copy to source_env.sh and customize for your machine:
#   cp source_env.example.sh source_env.sh
#
# Then in a new terminal: source source_env.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"

# Optional: HuggingFace read token (https://huggingface.co/settings/tokens)
# export HF_TOKEN="hf_..."

# Optional: proxy for restricted networks
# export http_proxy="http://127.0.0.1:7890"
# export https_proxy="http://127.0.0.1:7890"

export FLUX_DEV="${FLUX_DEV:-$ROOT/models/FLUX.1-dev/flux1-dev.safetensors}"
export AE="${AE:-$ROOT/models/FLUX.1-dev/ae.safetensors}"
export T5_PATH="${T5_PATH:-$ROOT/models/t5-v1_1-xxl-encoder-bf16}"
export CLIP_PATH="${CLIP_PATH:-openai/clip-vit-large-patch14}"
export PYTHONPATH="${PYTHONPATH:-$ROOT/src}"

echo "Environment loaded: HF_HOME=$HF_HOME"
