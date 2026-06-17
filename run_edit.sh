#!/usr/bin/env bash
# 单张输入照片 → 依次生成 1–20 岁共 20 张脸（模型只加载一次，省显存）。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [[ -f "$ROOT/source_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/source_env.sh"
fi

export FLUX_DEV="${FLUX_DEV:-$ROOT/models/FLUX.1-dev/flux1-dev.safetensors}"
export AE="${AE:-$ROOT/models/FLUX.1-dev/ae.safetensors}"
export CLIP_PATH="${CLIP_PATH:-openai/clip-vit-large-patch14}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"

if [[ ! -f "${T5_PATH:-$ROOT/models/t5-v1_1-xxl-encoder-bf16}/model.safetensors" ]]; then
  unset T5_PATH
fi

export PYTHONPATH="${PYTHONPATH:-$ROOT/src}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SOURCE_IMG="${SOURCE_IMG:-assets/23_male.png}"
INPUT_AGE="${INPUT_AGE:-23}"
GENDER="${GENDER:-male}"
OUTPUT="${OUTPUT:-$ROOT/output/ages_1_20}"
AGE_MIN="${AGE_MIN:-1}"
AGE_MAX="${AGE_MAX:-20}"

mkdir -p "$OUTPUT"
LOG="$OUTPUT/run.log"

TARGET_AGES=()
for ((age = AGE_MIN; age <= AGE_MAX; age++)); do
  TARGET_AGES+=("$age")
done

echo "[$(date)] Ages ${AGE_MIN}-${AGE_MAX}: ${SOURCE_IMG} (input_age=${INPUT_AGE}) -> ${OUTPUT}" | tee "$LOG"

python -u src/batch_age_edit.py \
  --source_prompt "A photo of ${GENDER} at ${INPUT_AGE} years old." \
  --input_age "$INPUT_AGE" \
  --gender "$GENDER" \
  --source_img_dir "$SOURCE_IMG" \
  --target_ages "${TARGET_AGES[@]}" \
  --guidance 2 \
  --num_steps 15 \
  --inject 3 \
  --name flux-dev \
  --output_dir "$OUTPUT" \
  --direction_path direction \
  --offload 2>&1 | tee -a "$LOG"

echo "[$(date)] Done. ${#TARGET_AGES[@]} images expected in: $OUTPUT/" | tee -a "$LOG"
