#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

CONFIG="${1:-paths.semifinal.env}"
set -a
source "$CONFIG"
set +a

: "${MODEL:?Set MODEL}" "${ADAPTER:?Set ADAPTER}" "${TEST_JSON:?Set TEST_JSON}" \
  "${TEST_ROOT:?Set TEST_ROOT}" "${OUT:?Set OUT}"
BATCH_SIZE_V5="${BATCH_SIZE_V5:-4}"
BATCH_SIZE_V17="${BATCH_SIZE_V17:-4}"
BATCH_SIZE_OFF="${BATCH_SIZE_OFF:-4}"
BATCH_SIZE_VOTE="${BATCH_SIZE_VOTE:-4}"
VOTE_LIMIT="${VOTE_LIMIT:-0}"
VOTE_MAX_HOURS="${VOTE_MAX_HOURS:-0}"
VOTE_MAX_GENERATIONS="${VOTE_MAX_GENERATIONS:-0}"
RESUME="${RESUME:-0}"
source ./resume.sh

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

QUERY_COUNT="$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1], encoding="utf-8-sig"))))' "$TEST_JSON")"
printf 'Input queries: %s\n' "$QUERY_COUNT"
printf 'Batch sizes: V5=%s V17=%s off=%s vote=%s\n' \
  "$BATCH_SIZE_V5" "$BATCH_SIZE_V17" "$BATCH_SIZE_OFF" "$BATCH_SIZE_VOTE"
printf 'Vote limits: candidates=%s hours=%s generations=%s (zero means unlimited)\n' \
  "$VOTE_LIMIT" "$VOTE_MAX_HOURS" "$VOTE_MAX_GENERATIONS"

if [[ "$RESUME" == "1" ]]; then
  if [[ ! -d "$OUT" ]]; then
    echo "RESUME=1 requires an existing OUT directory: $OUT" >&2
    exit 2
  fi
  echo "Resume mode: skipping fresh-output preflight; keep V5 inputs and settings unchanged."
else
  python3 preflight.py --model "$MODEL" --adapter "$ADAPTER" \
    --input "$TEST_JSON" --data-root "$TEST_ROOT" --output-dir "$OUT"
fi
mkdir -p "$OUT"
python3 -m pip freeze > "$OUT/environment-installed.txt"
nvidia-smi > "$OUT/nvidia-smi.txt"
exec > >(tee -a "$OUT/run.log") 2>&1

mkdir -p "$OUT/v5"
stage_args v5
python3 v14/infer_qwen38_27b.py \
  --model "$MODEL" --adapter "$ADAPTER" \
  --input "$TEST_JSON" --data-root "$TEST_ROOT" \
  --output "$OUT/v5/predictions.json" --audit "$OUT/v5/audit.jsonl" \
  --reasoning-mode auto --use-v5-refinement --batch-size "$BATCH_SIZE_V5" \
  --min-image-tokens 128 --max-image-tokens 1024 --refine-image-tokens 1024 \
  --low-max-new-tokens 128 --medium-max-new-tokens 256 --xhigh-max-new-tokens 768 \
  --refine-scales 4.5 --refine-area-threshold 0.02 --refine-max-side 0.20 \
  --refine-min-crop-side 0.32 --refine-max-crop-side 0.85 \
  --agreement-iou 0.10 --blend-weight 1.00 "${RESUME_ARGS[@]}"
python3 tools/export_submission.py --queries "$TEST_JSON" \
  --predictions "$OUT/v5/predictions.json" --output-dir "$OUT/v5"

stage_args v17
python3 v17/run_result_repair.py --mode run \
  --model "$MODEL" --adapter "$ADAPTER" \
  --input "$TEST_JSON" --data-root "$TEST_ROOT" \
  --baseline "$OUT/v5/submission.json" --baseline-audit "$OUT/v5/audit.jsonl" \
  --output-dir "$OUT/v17" --batch-size "$BATCH_SIZE_V17" \
  --baseline-image-tokens 1024 --image-tokens 2048 --confirm-image-tokens 1536 \
  --reasoning-mode low --max-new-tokens 512 --confirm-iou 1.00 --apply-confirmed "${RESUME_ARGS[@]}"
python3 check_stage.py v17 "$OUT/v17/summary.json"
python3 tools/export_submission.py --queries "$TEST_JSON" \
  --predictions "$OUT/v17/predictions.json" --output-dir "$OUT/v17"

stage_args off
python3 off_fullscene/infer.py --mode run \
  --model "$MODEL" --adapter "$ADAPTER" \
  --input "$TEST_JSON" --data-root "$TEST_ROOT" \
  --output-dir "$OUT/off" --reasoning-mode off --batch-size "$BATCH_SIZE_OFF" \
  --min-image-tokens 128 --max-image-tokens 2048 \
  --low-max-new-tokens 128 --max-hours 0 "${RESUME_ARGS[@]}"
python3 check_stage.py off "$OUT/off/summary.json"

stage_args fusion
python3 fusion_compare/runner.py run \
  --input "$TEST_JSON" --data-root "$TEST_ROOT" \
  --baseline "$OUT/v17/submission.json" \
  --alternate "$OUT/v5/submission.json" --alternate "$OUT/off/submission.json" \
  --model "$MODEL" --adapter "$ADAPTER" --output-dir "$OUT/fusion" \
  --expected-count "$QUERY_COUNT" --batch-size "$BATCH_SIZE_VOTE" --limit "$VOTE_LIMIT" \
  --max-hours "$VOTE_MAX_HOURS" --max-generations "$VOTE_MAX_GENERATIONS" --gpu 0 \
  --image-tokens 2048 --judge-mode low --judge-tokens 512 \
  --blind-mode medium --blind-tokens 768 \
  --disagreement 0.3 --dedup-iou 0.9 --blind-iou 0.7 --blind-margin 0.05 "${RESUME_ARGS[@]}"
python3 check_stage.py fusion "$OUT/fusion/summary.json"

printf 'Completed four-stage inference and voting.\nFinal archive: %s/fusion/submission.zip\n' "$OUT"
