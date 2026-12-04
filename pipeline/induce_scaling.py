# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Step **2** of Toolshed **pipeline_scaling.py** (parallel to WebArena `induce_scaling.py`):

After `num_trials` runs under `{result_dir}/results_i/item_{question_index}/`, call `induce_memory.py`
once with multiple `--run_dir` so the LLM compares trajectories (PARALLEL prompt).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_THIS = Path(__file__).resolve().parent
_INDUCE = _THIS / "induce_memory.py"


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-trial Toolshed → one merged memory JSONL record.")
    parser.add_argument(
        "--result_dir",
        type=str,
        required=True,
        help="Directory that contains results_0, results_1, ... (each with item_{index}/).",
    )
    parser.add_argument(
        "--question-index",
        type=int,
        required=True,
        help="Annotations question_index (run folders are item_<index>).",
    )
    parser.add_argument(
        "--num_trials",
        type=int,
        required=True,
        help="Number of trial subdirs results_0 .. results_{n-1}.",
    )
    parser.add_argument("--output_path", type=str, default=None, help="Append one JSONL line. Optional when hierarchy path is set in induce_memory.")
    parser.add_argument(
        "--criteria",
        type=str,
        default="gt",
        choices=["gt", "autoeval", "llm_judge"],
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        help="Model key for induce_memory (must exist in Toolshed utils/clients CLIENT_DICT).",
    )
    parser.add_argument("--memory_mode", type=str, default="reasoningbank", choices=["reasoningbank", "synapse"])
    parser.add_argument("--judge_model", type=str, default=None)
    parser.add_argument("--rubric", type=str, default=None)
    parser.add_argument("--hierarchy-output-path", type=str, default=None,
                        help="Forwarded to induce_memory --hierarchy-output-path.")
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--question-type", type=str, default=None)
    parser.add_argument("--object-category", type=str, default=None)
    parser.add_argument("--available-tools", type=str, default=None,
                        help="Comma-separated tool names; forwarded to induce_memory.")
    parser.add_argument("--optimized-trajectory-score", type=float, default=0.6,
                        help="Forwarded to induce_memory --optimized-trajectory-score.")

    args = parser.parse_args()
    if not _INDUCE.is_file():
        raise SystemExit(f"Missing {_INDUCE}")

    result_root = Path(args.result_dir).resolve()
    item_name = f"item_{args.question_index}"
    cmd: list[str] = [sys.executable, str(_INDUCE)]
    for i in range(args.num_trials):
        rd = result_root / f"results_{i}" / item_name
        if not rd.is_dir():
            raise SystemExit(f"Missing trial directory: {rd}")
        cmd.extend(["--run_dir", str(rd)])

    cmd.extend(
        [
            "--criteria",
            args.criteria,
            "--model",
            args.model,
            "--memory_mode",
            args.memory_mode,
        ]
    )
    if args.output_path:
        cmd.extend(["--output_path", str(Path(args.output_path).resolve())])
    if args.judge_model:
        cmd.extend(["--judge_model", args.judge_model])
    if args.rubric:
        cmd.extend(["--rubric", args.rubric])
    if args.hierarchy_output_path:
        cmd.extend(["--hierarchy-output-path", str(Path(args.hierarchy_output_path).resolve())])
    if args.scene:
        cmd.extend(["--scene", args.scene])
    if args.question_type:
        cmd.extend(["--question-type", args.question_type])
    if args.object_category:
        cmd.extend(["--object-category", args.object_category])
    if args.available_tools:
        cmd.extend(["--available-tools", args.available_tools])
    cmd.extend(["--optimized-trajectory-score", str(args.optimized_trajectory_score)])

    print("induce_scaling:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(_THIS))


if __name__ == "__main__":
    main()
