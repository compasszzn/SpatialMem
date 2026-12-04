#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# Edit --question-offset / --num below if needed (e.g. offset 33 + num -1 = from 34th sample to end).

set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="4,5,6,3"

python pipeline_scaling.py \
  --data-root "../data/qspatialplus" \
  --output_dir "./result/gpt-5.4-nano_new_scaling_update_qspatialplus_results" \
  --config "../configs/vision_our.json" \
  --question-offset 0 \
  --num -1 \
  --num_trials 2 \
  --agent-model "gpt-5.4-nano-2026-03-17" \
  --induce-model "gpt-4o" \
  --criteria "gt" \
  --memory_mode "reasoningbank" \
  --optimized-trajectory-score 0.6 \
  --api-key "${OPENAI_API_KEY:?set OPENAI_API_KEY}" \
  --base-url "https://35.aigcbest.top/v1"
