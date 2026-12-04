#!/usr/bin/env bash
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# Edit --question-offset / --num below if needed (e.g. offset 33 + num -1 = from 34th sample to end).
# Ablation: add --no-pipeline-evolve and point --output_dir/--memory-dir to separate dirs.

set -euo pipefail

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="0,1,6,7"

python pipeline_memory.py \
  --data-root "../data/qspatialplus" \
  --output_dir "./result/gpt-5.4-mini_evolve_qspatialplus_results" \
  --memory-dir "./result/gpt-5.4-mini_evolve_qspatialplus_memories_reasoningbank" \
  --memory-bank-name "gpt-5.4-mini_evolve_qspatialplus" \
  --config "../configs/vision_our.json" \
  --question-offset 0 \
  --num -1 \
  --agent-model "gpt-5.4-mini" \
  --induce-model "gpt-5-nano" \
  --criteria "gt" \
  --memory_mode "reasoningbank" \
  --memory-top-k "3" \
  --api-key "${OPENAI_API_KEY:?set OPENAI_API_KEY}" \
  --base-url "https://35.aigcbest.top/v1"
