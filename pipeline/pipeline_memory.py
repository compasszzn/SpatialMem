# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Toolshed + QSpatial+ memory pipeline (single agent process per batch).

**One toolkit load:** this script invokes ``agentic_qspatialplus_memory.py`` in this directory **once** with
``--num`` (same slice as the first N entries in ``annotations.json``), so vision/tool models load
once and the inner loop processes every question. Avoids per-item ``--question-index`` subprocesses
that would reload weights each time.

**Evolving hierarchy memory (default)** — uses ``--pipeline-evolve``. The agent writes eval signals per
question, then runs ``induce_memory`` **inside** that script (no ``--defer-eval``), updating the
hierarchy bank in place.

**Ablation / no evolve** — pass **`--no-pipeline-evolve`**: agent uses ``--defer-eval`` and
``--no-memory``; this script runs **only** ``evaluate_qspatial_trajectory.py`` after each item
(no bank growth, no induce).

Question selection: skip ``--question-offset`` entries, then take ``--num`` from the remainder
(``--num=-1`` = rest of list). Example: ``--question-offset 33 --num -1`` starts at the 34th sample (1-based).
See **pipeline_scaling.py** for multi-trial runs.

Run from this directory (workspace root = three parents above ``Toolshed/``):

  python pipeline_memory.py \\
    --data-root ../data/qspatialplus \\
    --output_dir ./results_qspatial \\
    --hierarchy-memory-path ./memories/hierarchy.json \\
    --config ../configs/vision_our.json \\
    --num 3 \\
    --agent-model gpt-4o-mini --induce-model gemini-2.5-flash
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from subprocess import Popen

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent

_AGENTIC = _THIS / "agentic_qspatialplus_memory.py"
_EVAL_SCRIPT = _THIS / "evaluate_qspatial_trajectory.py"


def _question_count(annotations_path: Path) -> int:
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    return len(data.get("questions", []))


def _question_indices(annotations_path: Path, num_pass: int, offset: int) -> list[int]:
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    qs: list[dict] = data.get("questions", [])
    tail = qs[offset:]
    if num_pass == -1:
        sel = tail
    else:
        sel = tail[:num_pass]
    return [int(q["question_index"]) for q in sel]


def _wait(label: str, cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n=== {label} ===\n{' '.join(cmd)}", flush=True)
    rc = Popen(cmd, cwd=str(cwd) if cwd else None).wait()
    if rc != 0:
        raise SystemExit(f"{label} failed with code {rc}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="QSpatial+ pipeline: default uses agentic --pipeline-evolve (hierarchy memory); "
        "use --no-pipeline-evolve for ablation (external eval only)."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(_PROJECT_ROOT / "data" / "qspatialplus"),
        help="Directory with annotations.json and images/.",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=3,
        help="After --question-offset, take this many questions. Use -1 for all remaining.",
    )
    parser.add_argument(
        "--question-offset",
        type=int,
        default=0,
        help="Skip this many questions from the start of annotations list (0 = from beginning).",
    )
    parser.add_argument("--output_dir", type=str, default=str(_THIS / "results_qspatial"))
    parser.add_argument("--config", type=str, default=str(_PROJECT_ROOT / "configs" / "vision_our.json"))
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "anthropic", "bedrock"])
    parser.add_argument("--agent-model", type=str, default="gpt-4o-mini", help="Model for the tool agent.")
    parser.add_argument(
        "--induce-model",
        type=str,
        default="gemini-2.5-flash",
        help="Model key for induce_memory (WebArena CLIENT_DICT key).",
    )
    parser.add_argument("--memory_mode", type=str, default="reasoningbank", choices=["reasoningbank", "synapse"])
    parser.add_argument(
        "--criteria",
        type=str,
        default="gt",
        choices=["gt", "autoeval", "llm_judge"],
        help="Passed to induce_memory (via agentic --induce-criteria when using --pipeline-evolve).",
    )
    parser.add_argument("--judge_model", type=str, default=None, help="For criteria=llm_judge only.")
    parser.add_argument("--api-key", type=str, default=None, help="Forwarded to agentic (else env).")
    parser.add_argument("--base-url", type=str, default=None, help="Forwarded to agentic (else env).")
    parser.add_argument(
        "--eval-primary",
        type=str,
        default="a3",
        choices=["a1", "a2", "a3"],
        help="Forward to agentic: which δ threshold defines meta['correct'] and gt.json.",
    )
    parser.add_argument(
        "--no-pipeline-evolve",
        action="store_true",
        help="Ablation: omit agentic --pipeline-evolve; use --defer-eval + external eval only; --no-memory.",
    )
    parser.add_argument(
        "--freeze-memory",
        action="store_true",
        help="Inject existing hierarchy memories read-only: no score recording, "
        "no induction, no bank updates. Forwarded to agentic.",
    )
    parser.add_argument(
        "--hierarchy-memory-path",
        type=str,
        default=None,
        help="Path to hierarchy JSON (scene→qtype→object→entries). "
        "Forwarded to agentic for retrieval + induction writes.",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Override scene label (Indoor / Outdoor) for all questions. "
        "If omitted, agentic derives it from the data-root name and query text.",
    )
    parser.add_argument(
        "--optimized-trajectory-score",
        type=float,
        default=0.6,
        help="Accuracy for the LLM-proposed optimized trajectory when the best run failed. "
        "Forwarded to agentic --optimized-trajectory-score. Must be in [0, 1].",
    )
    parser.add_argument(
        "--trial-runs",
        type=int,
        default=5,
        help="Consecutive runs required before a newly induced trajectory joins the confirmed pool. "
        "Forwarded to agentic --trial-runs. Default 5.",
    )
    parser.add_argument(
        "--memory-top-k",
        type=int,
        default=1,
        help="Number of best confirmed hierarchy trajectories to retrieve/inject per question, "
        "ranked by mean score. Forwarded to agentic --memory-top-k. Default 1.",
    )
    args = parser.parse_args()

    annot = Path(args.data_root) / "annotations.json"
    if not annot.is_file():
        raise SystemExit(f"Missing {annot}")
    if not _AGENTIC.is_file():
        raise SystemExit(f"Missing agent script {_AGENTIC} (project root = {_PROJECT_ROOT})")
    if not _EVAL_SCRIPT.is_file():
        raise SystemExit(f"Missing {_EVAL_SCRIPT}")

    n_total = _question_count(annot)
    if args.question_offset < 0:
        raise SystemExit("--question-offset must be >= 0.")
    if args.question_offset >= n_total:
        raise SystemExit(f"--question-offset {args.question_offset} leaves no questions (total {n_total}).")
    remaining = n_total - args.question_offset
    if args.num == -1:
        num_pass = -1
    elif args.num < -1:
        raise SystemExit("--num must be >= -1 (-1 means all questions).")
    elif args.num == 0:
        raise SystemExit("--num 0: nothing to run.")
    else:
        num_pass = min(args.num, remaining)

    evolve_memory = not args.no_pipeline_evolve
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise SystemExit(f"Missing config {cfg_path}")

    indices = _question_indices(annot, num_pass, args.question_offset)
    data_root = Path(args.data_root).resolve()
    num_arg = "-1" if num_pass == -1 else str(num_pass)

    agentic_cmd = [
        sys.executable,
        str(_AGENTIC),
        "--data-root",
        str(data_root),
        "--question-offset",
        str(args.question_offset),
        "--num",
        num_arg,
        "--output-dir",
        str(out_root.resolve()),
        "--config",
        str(cfg_path.resolve()),
        "--save-pipeline",
        "--provider",
        args.provider,
        "--model",
        args.agent_model,
        "--eval-primary",
        args.eval_primary,
    ]
    if evolve_memory:
        agentic_cmd.extend(
            [
                "--pipeline-evolve",
                "--induce-model",
                args.induce_model,
                "--induce-criteria",
                args.criteria,
                "--induce-memory-mode",
                args.memory_mode,
            ]
        )
        if args.judge_model:
            agentic_cmd.extend(["--induce-judge-model", args.judge_model])
    else:
        agentic_cmd.extend(["--defer-eval", "--no-memory"])
    if args.hierarchy_memory_path:
        agentic_cmd.extend(["--hierarchy-memory-path", args.hierarchy_memory_path])
    if args.freeze_memory:
        agentic_cmd.append("--freeze-memory")
    if args.scene:
        agentic_cmd.extend(["--scene", args.scene])
    agentic_cmd.extend(["--optimized-trajectory-score", str(args.optimized_trajectory_score)])
    agentic_cmd.extend(["--trial-runs", str(args.trial_runs)])
    agentic_cmd.extend(["--memory-top-k", str(args.memory_top_k)])
    if args.api_key:
        agentic_cmd.extend(["--api-key", args.api_key])
    if args.base_url:
        agentic_cmd.extend(["--base-url", args.base_url])

    _wait("Step 1: agent inference (batch, one process / one toolkit load)", agentic_cmd, cwd=_PROJECT_ROOT)

    if not evolve_memory:
        for qidx in indices:
            run_dir = out_root / f"item_{qidx}"
            _wait(
                f"Step 2: evaluate trajectory (item_{qidx})",
                [
                    sys.executable,
                    str(_EVAL_SCRIPT),
                    "--run_dir",
                    str(run_dir.resolve()),
                ],
                cwd=_THIS,
            )

    if evolve_memory:
        print(f"\nPipeline finished. Hierarchy bank updated.")
    else:
        print(
            f"\nPipeline finished (--no-pipeline-evolve). Artifacts under: {out_root.resolve()}"
        )


if __name__ == "__main__":
    main()
