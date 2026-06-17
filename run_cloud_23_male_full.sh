#!/usr/bin/env bash
# Full cloud inference for assets/23_male.png (4 lifestyles x 2 droplets = 8 runs)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/source_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/source_env.sh"
fi

# 本地 T5 未下完则走 HF 缓存（city96/t5-v1_1-xxl-encoder-bf16）
if [[ ! -f "${T5_PATH:-$ROOT/models/t5-v1_1-xxl-encoder-bf16}/model.safetensors" ]]; then
  unset T5_PATH
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 模型已在本地缓存时无需代理，避免 NSFW/T5 联网卡住
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy 2>/dev/null || true

RUN_INFER="${1:-full}"

if [[ "$RUN_INFER" == "quick" ]]; then
  LIFESTYLES="baseline_healthy smoking_heavy sun_exposure smoking_sun_combined"
  DROPLETS="0"
else
  LIFESTYLES="baseline_healthy exercise_regular smoking_heavy sun_exposure"
  DROPLETS="0 1"
fi

OUTPUT="$ROOT/output/cloud/23_male"
mkdir -p "$OUTPUT"
LOG="$OUTPUT/run.log"

echo "[$(date)] Cloud inference ($RUN_INFER): 23_male.png -> $OUTPUT" | tee "$LOG"

python -u src/batch_cloud_edit.py \
  --source_prompt "A photo of male at 23 years old." \
  --target_age 3 \
  --input_age 23 \
  --guidance 2 \
  --source_img_dir "$ROOT/assets/23_male.png" \
  --num_steps 15 \
  --name flux-dev \
  --output_dir "$OUTPUT" \
  --direction_path "$ROOT/direction" \
  --lifestyles $LIFESTYLES \
  --droplets $DROPLETS \
  --seed_base 42 \
  --offload \
  --no_skip_existing 2>&1 | tee -a "$LOG"

python scripts/visualize_cloud.py \
  --out_dir "$ROOT/figures/cloud/23_male" \
  --manifest "$OUTPUT/manifest.json" \
  --input_age 23

echo "[$(date)] Done. Output: $OUTPUT" | tee -a "$LOG"
