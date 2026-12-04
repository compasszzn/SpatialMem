#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# Pipeline scaling over stage3_vlm splits.
# Artifacts go under ./result/.
# Edit --question-offset / --num / --num_trials as needed.

set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="0,1,2"

# Basenames under ../data/stage3_vlm/<name>/
DATASETS=(
  # KITTI_OC nuScenes_OC SUNRGBD_OC Hypersim_OC
  # KITTI_OO nuScenes_OO SUNRGBD_OO Hypersim_OO
  SUNRGBD_OS
  # Hypersim_OC Hypersim_OO Hypersim_OS
  # KITTI_OC KITTI_OO KITTI_OS
  # nuScenes_OC nuScenes_OO nuScenes_OS
  # SUNRGBD_OS SUNRGBD_OC SUNRGBD_OO
)

RUN_PREFIX="gpt-5.4-nano_pipeline_scaling_7_a1"
# Forward to agentic --eval-primary: a1 / a2 / a3.
# OC/OS splits: a1; OO splits: a3.
EVAL_PRIMARY="a1"

for name in "${DATASETS[@]}"; do
  echo "========== ${name} =========="
  python pipeline_scaling.py \
    --data-root "../data/stage3_vlm/${name}" \
    --output_dir "./result/${RUN_PREFIX}_${name}_results" \
    --config "../configs/vision_our.json" \
    --question-offset 0 \
    --num -1 \
    --num_trials 1 \
    --eval-primary "${EVAL_PRIMARY}" \
    --agent-model "gpt-5.4-nano-2026-03-17" \
    --induce-model "gpt-4o" \
    --criteria "gt" \
    --memory_mode "reasoningbank" \
    --optimized-trajectory-score 0.6 \
    --api-key "${OPENAI_API_KEY:?set OPENAI_API_KEY}" \
    --base-url "https://35.aigcbest.top/v1"
done
