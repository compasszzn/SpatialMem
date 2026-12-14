#!/usr/bin/env bash
# Non-scaling pipeline: pipeline_memory.py with --pipeline-evolve (single trial per question,
# induce_memory inside agentic).
# Auto-resume: on crash, recomputes --question-offset from completed item_*/meta.json and retries.

set -uo pipefail  # intentionally no -e: pipeline crashes are caught and retried

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="4,5"

# declare -A OPT_SCORE=(
#   [INDOOR_OS]=0.4
#   [INDOOR_OO]=0.4
#   [INDOOR_OC]=0.8
#   [OUTDOOR_OS]=0.8
#   [OUTDOOR_OO]=0.6
#   [OUTDOOR_OC]=0.7
# )

declare -A OPT_SCORE=(
  [INDOOR_OS]=0.8
  [INDOOR_OO]=0.8
  [INDOOR_OC]=0.8
  [OUTDOOR_OS]=0.8
  [OUTDOOR_OO]=0.8
  [OUTDOOR_OC]=0.8
  [Qspatial_scannet_OO]=0.8
  [Qspatial_scannet_OS]=0.8
  [Qspatialplus_OO]=0.8
)

DATASETS=(
  # INDOOR_OS
  # INDOOR_OO
  # INDOOR_OC
  # OUTDOOR_OS
  # OUTDOOR_OO
  # OUTDOOR_OC
  
  srgpt_height_data
  srgpt_width_data
  srgpt_distance_data
  srgpt_horizontal_distance_data
  srgpt_vertical_distance_data
  
  # Qspatial_scannet_OO
  # Qspatial_scannet_OS
  # Qspatialplus_OO
)

RUN_PREFIX="gpt-5.4-nano_pipeline_no_scaling_online"
EVAL_PRIMARY="a1"
DATA_BASE="../data/v3_test"           # INDOOR_*/OUTDOOR_* splits
DATA_BASE_OTHER="../data/other_test"  # every other benchmark split

RETRY_SLEEP=15   # seconds to wait between crash and retry
MAX_NO_PROGRESS=100  # abort a dataset after this many consecutive crashes with no new items

# Count how many questions at the START of the annotation list are already done.
compute_offset() {
  local result_dir="$1"
  local data_root="$2"
  python3 - "$result_dir" "$data_root" <<'PYEOF'
import json, sys
from pathlib import Path

result_dir = Path(sys.argv[1])
data_root  = Path(sys.argv[2])

ann = data_root / "baseline_annotations.json"
if not ann.is_file():
    ann = data_root / "annotations.json"

try:
    questions = json.loads(ann.read_text(encoding="utf-8"))["questions"]
except Exception:
    print(0)
    sys.exit()

offset = 0
for q in questions:
    qidx = q.get("question_index")
    if qidx is None:
        break
    meta = result_dir / f"item_{int(qidx)}" / "meta.json"
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
        if data.get("response"):
            offset += 1
            continue
    except Exception:
        pass
    break

print(offset)
PYEOF
}

# Return total number of questions in a dataset's annotation file.
total_questions() {
  local data_root="$1"
  python3 - "$data_root" <<'PYEOF'
import json, sys
from pathlib import Path
data_root = Path(sys.argv[1])
ann = data_root / "baseline_annotations.json"
if not ann.is_file():
    ann = data_root / "annotations.json"
try:
    print(len(json.loads(ann.read_text(encoding="utf-8"))["questions"]))
except Exception:
    print(0)
PYEOF
}

for DATASET_NAME in "${DATASETS[@]}"; do
  echo "========== ${DATASET_NAME} =========="
  RESULT_DIR="./result_infer_online/${RUN_PREFIX}_${DATASET_NAME}_results"
  # Splits live under two roots now; pick the base from the split name so a
  # commented-out INDOOR_*/OUTDOOR_* entry still resolves correctly.
  case "${DATASET_NAME}" in
    INDOOR_*|OUTDOOR_*) DATA_ROOT="${DATA_BASE}/${DATASET_NAME}" ;;
    *)                  DATA_ROOT="${DATA_BASE_OTHER}/${DATASET_NAME}" ;;
  esac

  TOTAL=$(total_questions "${DATA_ROOT}")
  PREV_OFFSET=-1
  NO_PROGRESS_COUNT=0

  while true; do
    OFFSET=$(compute_offset "${RESULT_DIR}" "${DATA_ROOT}")

    # All questions done — move on to next dataset.
    if [ "${OFFSET}" -ge "${TOTAL}" ]; then
      echo "[done] ${DATASET_NAME}: all ${TOTAL} questions completed."
      break
    fi

    # Detect stuck state: crashed again without completing any new item.
    if [ "${OFFSET}" -eq "${PREV_OFFSET}" ]; then
      NO_PROGRESS_COUNT=$((NO_PROGRESS_COUNT + 1))
      echo "[warn] ${DATASET_NAME}: no progress (${NO_PROGRESS_COUNT}/${MAX_NO_PROGRESS}), sleeping ${RETRY_SLEEP}s..."
      if [ "${NO_PROGRESS_COUNT}" -ge "${MAX_NO_PROGRESS}" ]; then
        echo "[abort] ${DATASET_NAME}: crashed ${MAX_NO_PROGRESS} times with no progress. Skipping dataset."
        break
      fi
    else
      NO_PROGRESS_COUNT=0
    fi
    PREV_OFFSET="${OFFSET}"

    echo "[resume] ${DATASET_NAME}: question-offset=${OFFSET}/${TOTAL}"

    if python pipeline_memory.py \
        --data-root "${DATA_ROOT}" \
        --output_dir "${RESULT_DIR}" \
        --config "../configs/vision_our_srgpt.json" \
        --question-offset "${OFFSET}" \
        --num -1 \
        --eval-primary "${EVAL_PRIMARY}" \
        --agent-model "gpt-5.4-nano-2026-03-17" \
        --induce-model "gpt-5.4-nano" \
        --criteria "gt" \
        --trial-runs 3 \
        --memory_mode "reasoningbank" \
        --optimized-trajectory-score "${OPT_SCORE[${DATASET_NAME}]}" \
        --api-key "${OPENAI_API_KEY:?set OPENAI_API_KEY}" \
        --base-url "${OPENAI_BASE_URL:-https://api.openai.com/v1}"; then
      echo "[done] ${DATASET_NAME}: pipeline exited cleanly."
      break
    else
      echo "[crash] ${DATASET_NAME}: pipeline crashed (exit $?), retrying in ${RETRY_SLEEP}s..."
      sleep "${RETRY_SLEEP}"
    fi
  done
done

echo "All datasets finished."
