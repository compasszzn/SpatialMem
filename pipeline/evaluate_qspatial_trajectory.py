# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Step 2 of the Toolshed pipeline (parallel to WebArena `autoeval.evaluate_trajectory`).

Reads `meta.json` produced by `agentic_qspatialplus_memory.py` in this directory (field `correct`),
writes ground-truth / judge signals for `induce_memory.py`:

  - `gt.json`              → `--criteria gt`
  - `pipeline/autoeval.json` → `--criteria autoeval` (same shape as WebArena: [{\"rm\": 0|1}])
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="QSpatial+ trajectory evaluation → gt / autoeval files.")
    parser.add_argument(
        "--run_dir",
        type=str,
        required=True,
        help="One item directory, e.g. results_qspatial/item_0",
    )
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    meta_path = run_dir / "meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"Missing {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rm = 1 if meta.get("correct") else 0

    gt_path = run_dir / "gt.json"
    gt_path.write_text(json.dumps({"correct": rm}, indent=2), encoding="utf-8")

    pipeline_dir = run_dir / "pipeline"
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    auto_path = pipeline_dir / "autoeval.json"
    auto_path.write_text(json.dumps([{"rm": rm}], indent=2), encoding="utf-8")

    print(f"Wrote {gt_path} and {auto_path} (rm={rm})")


if __name__ == "__main__":
    main()
