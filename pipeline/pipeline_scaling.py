# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
QSpatial+ scaling pipeline — **same control flow** as ``WebArena/pipeline_scaling.py``:

  WebArena (``repo/reasoning-bank/WebArena/pipeline_scaling.py``)::

    for tid in task_ids[...]:
        # step 1: num_trials parallel ``run.py`` (one process per trial, different ports)
        procs = [Popen(["python", "run.py", ..., "--results_path", f"{output_dir}/results_{i}"]) ...]
        wait all
        # step 2: one ``induce_scaling.py`` for this task
        Popen(["python", "induce_scaling.py", "--result_dir", ..., "--task", webarena.{tid}, ...])

  Toolshed (this file)::

    # step 1+2 are executed *inside one child process* ``agentic_qspatialplus_memory.py`` so the
    # vision/toolkit is started **once** for the whole run. For each question (task analogue),
    # it runs ``num_trials`` inference passes (sequential, same GPU) under ``results_i/item_*``,
    # then eval + ``induce_scaling`` for that question only — same ordering as WebArena (step 2
    # after each task completes its trials, not after the full dataset).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from subprocess import Popen

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent

_AGENTIC = _THIS / "agentic_qspatialplus_memory.py"
_EVAL_SCRIPT = _THIS / "evaluate_qspatial_trajectory.py"
_INDUCE_SCALING = _THIS / "induce_scaling.py"


def _question_count(annotations_path: Path) -> int:
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    return len(data.get("questions", []))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="QSpatial+ scaling — WebArena pipeline_scaling layout; one toolkit via single agentic process."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(_PROJECT_ROOT / "data" / "qspatialplus"),
    )
    parser.add_argument(
        "--num",
        type=int,
        default=3,
        help="After --question-offset, take this many questions (-1 = all remaining).",
    )
    parser.add_argument(
        "--question-offset",
        type=int,
        default=0,
        help="Skip this many questions from the start of annotations list.",
    )
    parser.add_argument("--output_dir", type=str, default=str(_THIS / "results_qspatial_scaling"))
    parser.add_argument("--config", type=str, default=str(_PROJECT_ROOT / "configs" / "vision_our.json"))
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "anthropic", "bedrock"])
    parser.add_argument("--agent-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--induce-model", type=str, default="gemini-2.5-flash")
    parser.add_argument("--memory_mode", type=str, default="reasoningbank", choices=["reasoningbank", "synapse"])
    parser.add_argument(
        "--criteria",
        type=str,
        default="gt",
        choices=["gt", "autoeval", "llm_judge"],
    )
    parser.add_argument(
        "--eval-primary",
        type=str,
        default="a3",
        choices=["a1", "a2", "a3"],
        help="Forward to agentic: which δ threshold defines meta['correct'] and gt.json.",
    )
    parser.add_argument("--judge_model", type=str, default=None)
    parser.add_argument(
        "--num_trials",
        type=int,
        default=2,
        help="Trials per question (WebArena num_trials; here: in-process, one toolkit).",
    )
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument(
        "--optimized-trajectory-score",
        type=float,
        default=0.6,
        help="Accuracy for the LLM-proposed optimized trajectory when the best run failed. "
        "Forwarded to agentic --optimized-trajectory-score. Must be in [0, 1].",
    )
    args = parser.parse_args()


    if args.num_trials < 1:
        raise SystemExit("--num_trials must be >= 1")

    annot = Path(args.data_root) / "annotations.json"
    if not annot.is_file():
        raise SystemExit(f"Missing {annot}")
    for p in (_AGENTIC, _EVAL_SCRIPT, _INDUCE_SCALING):
        if not p.is_file():
            raise SystemExit(f"Missing {p}")

    n_total = _question_count(annot)
    if args.num == -1:
        num_pass = -1
    elif args.num < -1:
        raise SystemExit("--num must be >= -1.")
    elif args.num == 0:
        raise SystemExit("--num 0: nothing to run.")
    else:
        num_pass = min(args.num, n_total)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise SystemExit(f"Missing config {cfg_path}")

    # --- task slice (WebArena: task_ids[...]) — agentic receives --num / full list in one child ---
    data_root = Path(args.data_root).resolve()
    num_arg = "-1" if num_pass == -1 else str(num_pass)

    if args.num_trials > 1:
        out_for_agent = out_root.resolve()
        trial_args: list[str] = ["--inference-trials", str(args.num_trials)]
    else:
        out_for_agent = (out_root / "results_0").resolve()
        trial_args = []

    # -------------------------------------------------------------------------
    # WebArena per-task body (conceptual):
    #   for tid in task_ids:
    #       for i in range(num_trials): Popen(run.py -> results_i)  # parallel
    #       wait; Popen(induce_scaling)
    #
    # Toolshed: one Popen(agentic) runs the outer-for + inner-for with toolkit
    # started once; trials are sequential. Step 2 (eval + induce_scaling) runs
    # after each task inside the child (--scaling-evolve), matching WebArena.
    # -------------------------------------------------------------------------
    agentic_cmd: list[str] = [
        sys.executable,
        str(_AGENTIC),
        "--data-root",
        str(data_root),
        "--output-dir",
        str(out_for_agent),
        "--config",
        str(cfg_path.resolve()),
        "--save-pipeline",
        "--defer-eval",
        "--provider",
        args.provider,
        "--model",
        args.agent_model,
        "--eval-primary",
        args.eval_primary,
        "--question-offset",
        str(args.question_offset),
        "--num",
        num_arg,
        "--induce-model",
        args.induce_model,
        "--induce-criteria",
        args.criteria,
        "--induce-memory-mode",
        args.memory_mode,
    ]
    agentic_cmd.extend(trial_args)
    if args.judge_model:
        agentic_cmd.extend(["--induce-judge-model", args.judge_model])
    agentic_cmd.append("--scaling-evolve")
    agentic_cmd.extend(["--optimized-trajectory-score", str(args.optimized_trajectory_score)])
    if args.api_key:
        agentic_cmd.extend(["--api-key", args.api_key])
    if args.base_url:
        agentic_cmd.extend(["--base-url", args.base_url])

    env = os.environ.copy()
    print(
        "\n=== One agent process: per-task trials + induce (WebArena ordering) ===\n" + " ".join(agentic_cmd),
        flush=True,
    )
    rc = Popen(agentic_cmd, cwd=str(_PROJECT_ROOT), env=env).wait()
    if rc != 0:
        raise SystemExit(f"agentic_qspatialplus_memory.py failed with code {rc}")

    print(f"\nScaling pipeline finished. Artifacts under: {out_root.resolve()}")


if __name__ == "__main__":
    main()
