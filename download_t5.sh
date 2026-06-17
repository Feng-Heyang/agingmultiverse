#!/usr/bin/env bash
# Fast multi-connection download for T5 encoder (~9.5GB). Supports resume (-c).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
DIR="$ROOT/models/t5-v1_1-xxl-encoder-bf16"
BASE="https://huggingface.co/city96/t5-v1_1-xxl-encoder-bf16/resolve/main"
PROXY="${https_proxy:-}"

if [[ -f "$ROOT/source_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/source_env.sh"
fi

mkdir -p "$DIR"
cd "$DIR"

AUTH=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  AUTH=(--header="Authorization: Bearer $HF_TOKEN")
fi

echo "==> Download small config files..."
for f in config.json tokenizer_config.json special_tokens_map.json spiece.model; do
  if [[ ! -f "$f" || ! -s "$f" ]]; then
    wget -q --proxy=on -e "https_proxy=$PROXY" -e "http_proxy=$PROXY" \
      "${AUTH[@]}" "$BASE/$f" -O "$f"
    echo "  got $f"
  fi
done

# Reuse partial HF cache download if present (~300MB head start)
PARTIAL="$ROOT/.cache/huggingface/hub/models--city96--t5-v1_1-xxl-encoder-bf16/blobs/"*.incomplete
if [[ ! -f model.safetensors && -n "$(ls $PARTIAL 2>/dev/null)" ]]; then
  PART=$(ls -S $PARTIAL 2>/dev/null | head -1)
  if [[ -s "$PART" ]]; then
    echo "==> Reusing partial download ($(du -h "$PART" | cut -f1))..."
    cp -n "$PART" model.safetensors 2>/dev/null || true
  fi
fi

echo "==> Download model.safetensors with aria2 (16 connections, resumable)..."
export https_proxy="$PROXY" http_proxy="$PROXY"
aria2c -c -x 16 -s 16 -k 1M --file-allocation=none \
  "${AUTH[@]}" \
  "$BASE/model.safetensors" \
  -d "$DIR" -o model.safetensors

echo "==> Done: $(ls -lh model.safetensors)"
echo "Run: bash run_edit.sh"
