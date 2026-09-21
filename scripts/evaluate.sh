#!/usr/bin/env bash
set -euo pipefail

# Invoke with bash scripts/evaluate.sh [additional CLI options].
: "${MODEL_PATH:?Set MODEL_PATH to your local LLaVA checkpoint}"
: "${VISION_TOWER:?Set VISION_TOWER to your local CLIP checkpoint}"
: "${DATA_ROOT:?Set DATA_ROOT to the benchmark image root}"
: "${QUESTION_FILE:?Set QUESTION_FILE to the annotation file}"
cira_script_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
"${PYTHON_BIN:-python}" "$cira_script_root/evaluate.py" \
  --config "$cira_script_root/configs/llava_visionzip.json" \
  --dataset "${DATASET:-pope}" \
  --model-path "$MODEL_PATH" --vision-tower "$VISION_TOWER" \
  --data-root "$DATA_ROOT" --question-file "$QUESTION_FILE" "$@"
