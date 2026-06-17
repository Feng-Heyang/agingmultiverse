#!/usr/bin/env bash
# 云模型驱动老化 Multiverse：可视化 + 批量推理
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
export PYTHONPATH="${PYTHONPATH:-$ROOT/src}"

echo "=== Step 1: Cloud model visualizations ==="
python scripts/visualize_cloud.py --out_dir "$ROOT/figures/cloud"

RUN_INFER="${1:-quick}"
OUTPUT="$ROOT/output/cloud"
mkdir -p "$OUTPUT"

if [[ "$RUN_INFER" == "viz-only" ]]; then
  echo "Visualization only. Figures in figures/cloud/"
  exit 0
fi

# quick: 4 conditions x 1 droplet; full: 4 x 2
if [[ "$RUN_INFER" == "full" ]]; then
  LIFESTYLES=(baseline_healthy exercise_regular smoking_heavy sun_exposure)
  DROPLETS=(0 1)
else
  LIFESTYLES=(baseline_healthy smoking_heavy sun_exposure smoking_sun_combined)
  DROPLETS=(0)
fi

echo "=== Step 2: Cloud-driven aging inference ($RUN_INFER) ==="
for ls in "${LIFESTYLES[@]}"; do
  for d in "${DROPLETS[@]}"; do
    echo "--- $ls droplet $d ---"
    python -u src/edit.py \
      --source_prompt "A photo of male at 24 years old." \
      --target_prompt "placeholder" \
      --target_age 60 \
      --input_age 24 \
      --guidance 2 \
      --source_img_dir "$ROOT/assets/24.0_male.png" \
      --num_steps 15 \
      --inject 3 \
      --name flux-dev \
      --output_dir "$OUTPUT" \
      --direction_path "$ROOT/direction" \
      --lifestyle "$ls" \
      --droplet_index "$d" \
      --seed $((42 + d))
  done
done

echo "=== Step 3: Regenerate aging tree with results ==="
python scripts/visualize_cloud.py \
  --out_dir "$ROOT/figures/cloud" \
  --manifest "$OUTPUT/manifest.json"

echo "Done."
echo "  Figures: $ROOT/figures/cloud/"
echo "  Images:  $OUTPUT/"
