#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# Non-scaling pipeline: pipeline_memory.py with --pipeline-evolve (single trial per question,
# induce_memory inside agentic).
# Single invocation: one stage3_vlm split (change DATASET_NAME to rerun another).
# Artifacts under ./result/.
# Edit --question-offset / --num as needed.

set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="1,2"

declare -A OPT_SCORE=(
  [INDOOR_OS]=0.4
  [INDOOR_OO]=0.4
  [INDOOR_OC]=0.8
  [OUTDOOR_OS]=0.8
  [OUTDOOR_OO]=0.6
  [OUTDOOR_OC]=0.7
)

DATASETS=(
  # INDOOR_OS
  # INDOOR_OO
  INDOOR_OC
  # OUTDOOR_OS
  # OUTDOOR_OO
  # OUTDOOR_OC
)

RUN_PREFIX="gpt-5.4-nano_pipeline_no_scaling"
EVAL_PRIMARY="a1"

for DATASET_NAME in "${DATASETS[@]}"; do
  echo "========== ${DATASET_NAME} =========="
  python pipeline_memory.py \
    --data-root "../data/v3_test/${DATASET_NAME}" \
    --output_dir "./result/${RUN_PREFIX}_${DATASET_NAME}_results" \
    --config "../configs/vision_our.json" \
    --question-offset 84 \
    --num -1 \
    --trial-runs 2 \
    --eval-primary "${EVAL_PRIMARY}" \
    --agent-model "gpt-5.4-nano-2026-03-17" \
    --induce-model "gpt-5.4-nano" \
    --criteria "gt" \
    --memory_mode "reasoningbank" \
    --optimized-trajectory-score "${OPT_SCORE[${DATASET_NAME}]}" \
    --api-key "${OPENAI_API_KEY:?set OPENAI_API_KEY}" \
    --base-url "https://35.aigcbest.top/v1"
done
