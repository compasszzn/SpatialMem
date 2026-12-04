#!/usr/bin/env python3

# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
Run the tool agent on QSpatial+ annotations with optional ReasoningBank-style memory.

Reads data/qspatialplus/annotations.json (image_filename, question, answer),
loads each image, retrieves top-k memory snippets from a JSONL (from Toolshed
induce_memory.py), injects them via system message, then runs the same agent loop as ``examples/agentic.py`` (repo root).

Correctness uses ratio thresholds (like depth δ1): with r = max(gt/pred, pred/gt),
a1 = (r < 1.25), a2 = (r < 1.25^2), a3 = (r < 1.25^3). For a scalar answer, r is a single value.
For a list answer (e.g. size W×H×L), compute r_j per dimension, then r_bar = mean(r_j); the same
three inequalities use r_bar. The label for meta['correct'] / gt.json follows --eval-primary (default a3).

Usage (from workspace root; this file lives under ``repo/reasoning-bank/Toolshed/``):
  python repo/reasoning-bank/Toolshed/agentic_qspatialplus_memory.py \\
    --config configs/vision_our.json \\
    --num 5 \\
    --memory-jsonl memories/toolshed.jsonl

  Ablate memory:
  python repo/reasoning-bank/Toolshed/agentic_qspatialplus_memory.py --num 3 --no-memory

  WebArena-style loop in one process (one toolkit load; use from pipeline_memory.py):
  python repo/reasoning-bank/Toolshed/agentic_qspatialplus_memory.py \\
    --num 3 --pipeline-evolve \\
    --memory-jsonl repo/reasoning-bank/Toolshed/memories_reasoningbank/qspatialplus.jsonl \\
    --induce-model gemini-2.5-flash --save-pipeline

  Multi-trial scaling with growing memory (use from pipeline_scaling.py; --scaling-evolve):
  defer eval/induce to Toolshed scripts after each question.

  All questions: --num -1

Environment (OpenAI-compatible): OPENAI_API_KEY, optional OPENAI_BASE_URL.
"""

from __future__ import annotations
import pdb
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# This file lives in repo/reasoning-bank/Toolshed/ next to induce_memory.py, evaluate_qspatial_trajectory.py, …
_TOOLSHE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TOOLSHE_DIR.parent  # …/repo/reasoning-bank/Toolshed → workspace root
sys.path.insert(0, str(_REPO_ROOT))
_INDUCE_SCRIPT = _TOOLSHE_DIR / "induce_memory.py"
_EVAL_TRAJ_SCRIPT = _TOOLSHE_DIR / "evaluate_qspatial_trajectory.py"
_INDUCE_SCALING_SCRIPT = _TOOLSHE_DIR / "induce_scaling.py"
_DEFAULT_MEMORY_DIR = _TOOLSHE_DIR / "memories_reasoningbank"
_DEFAULT_MEMORY_BANK_NAME = "qspatialplus"

from toolshed import get_toolkit, shutdown_toolkit, start_toolkit  # noqa: E402
from toolshed.agent import create_tool_agent  # noqa: E402
from toolshed.reasoning_bank.pipeline import save_agentic_run_artifacts  # noqa: E402
from memory_hierarchy import (  # noqa: E402
    HierarchicalMemoryBank,
    extract_object_from_query,
    extract_scene_from_query,
    normalize_question_type,
    scene_from_dataset_name,
)

_DEFAULT_DATA = _REPO_ROOT / "data" / "qspatialplus"
_ANNOTATIONS = "annotations.json"
# Saved under each run_dir for induce_memory multimodal (task image before any tools).
_QUERY_INPUT_FOR_INDUCT = "query_input.png"


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


_HIERARCHY_CLASSIFY_SYSTEM = (
    "You are a spatial-question classifier. "
    "Given an image and a spatial measurement question, output JSON only — no markdown, no explanation."
)
_HIERARCHY_CLASSIFY_PROMPT = (
    "Question: {question}\n\n"
    "Classify the following from the image and question:\n"
    "1. scene: Is the image indoors or outdoors? Reply \"Indoor\", \"Outdoor\", or \"Unknown\".\n"
    "2. question_type: What kind of spatial measurement is asked?\n"
    "   - \"OO\" = distance between two objects\n"
    "   - \"OC\" = distance from an object to the camera\n"
    "   - \"OS\" = size / dimension of an object (width, height, length, etc.)\n"
    "   Reply one of: \"OO\", \"OC\", \"OS\", \"Unknown\".\n"
    "3. objects: The object(s) being measured.\n"
    "   - If OO: reply a JSON list of exactly two short noun phrases, e.g. [\"chair\", \"table\"].\n"
    "   - Otherwise: reply a single short noun phrase string, e.g. \"chair\".\n\n"
    'Reply format (JSON only): {{"scene": "...", "question_type": "...", "objects": ...}}'
)


def classify_scene_object_with_llm(
    question: str,
    image_path: Path,
    *,
    model: str,
    api_key: str,
    base_url: str,
    fallback_qtype: str = "Unknown",
) -> Tuple[str, str, str]:
    """Call the agent LLM to classify (scene, question_type, object) from image + question.

    Returns (scene, qtype, obj). Falls back to heuristic for scene/obj and
    fallback_qtype for question_type on any error.
    """
    import base64
    try:
        from openai import OpenAI
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        client = OpenAI(api_key=api_key, base_url=base_url)
        prompt = _HIERARCHY_CLASSIFY_PROMPT.format(question=question)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _HIERARCHY_CLASSIFY_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                },
            ],
            max_tokens=80,
            temperature=0.0,
        )
        raw = (response.choices[0].message.content or "").strip()
        raw = re.sub(r"^```[a-z]*\n?", "", raw).rstrip("`").strip()
        m = re.search(r"\{[^}]+\}", raw, re.S)
        if m:
            obj_data = json.loads(m.group(0))
            scene = str(obj_data.get("scene", "Unknown")).strip().capitalize()
            if scene not in ("Indoor", "Outdoor", "Unknown"):
                scene = "Unknown"
            qtype = str(obj_data.get("question_type", "Unknown")).strip().upper()
            if qtype not in ("OO", "OC", "OS"):
                qtype = "Unknown"
            raw_objs = obj_data.get("objects", obj_data.get("object", "object"))
            if qtype == "OO" and isinstance(raw_objs, list) and len(raw_objs) >= 2:
                obj = "+".join(sorted(s.strip().lower() for s in raw_objs[:2]))
            else:
                obj = str(raw_objs if not isinstance(raw_objs, list) else raw_objs[0]).strip().lower() or "object"
            print(
                f"[hierarchy classify] scene={scene!r} qtype={qtype!r} object={obj!r}",
                flush=True,
            )
            return scene, qtype, obj
        raise ValueError(f"Could not parse JSON from response: {raw[:200]!r}")
    except Exception as e:
        print(f"[hierarchy classify] failed ({e}); falling back to heuristic.", flush=True)
        return extract_scene_from_query(question), fallback_qtype, extract_object_from_query(question)


def format_hierarchy_memory_block(
    task_memory: Optional[str],
    object_memory: Optional[str],
    scene: str,
    qtype: str,
    obj: str,
    rank: int = 1,
    top_k: int = 1,
) -> str:
    """Format task-level and object-level hierarchy memories for injection.

    rank/top_k: when more than one trajectory is injected (--memory-top-k > 1), label
    each block with its rank so the agent can tell them apart and knows #1 is the best.
    """
    parts: List[str] = []
    if task_memory:
        if top_k > 1:
            parts.append(f"## Task memory #{rank}/{top_k} ({scene} / {qtype})")
            parts.append(
                f"Rank {rank} of {top_k} highest-accuracy tool pipelines for this scene and "
                "question type, ranked best first (general strategy — adapt to the current image):"
            )
        else:
            parts.append(f"## Task memory ({scene} / {qtype})")
            parts.append(
                "Highest-accuracy tool pipeline across all objects for this scene and question type "
                "(general strategy — adapt to the current image):"
            )
        parts.append(task_memory)
        parts.append("")
    if object_memory:
        parts.append(f"## Object memory ({scene} / {qtype} / {obj})")
        parts.append(
            "Highest-accuracy tool pipeline for this specific object type "
            "(more targeted — still adapt to the current image):"
        )
        parts.append(object_memory)
    return "\n".join(parts).strip()


def extract_all_numbers(text: str) -> List[float]:
    """All numeric literals in order (commas stripped). Used for multi-value answers (e.g. size)."""
    if not text:
        return []
    pat = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    found = re.findall(pat, text.replace(",", ""))
    out: List[float] = []
    for s in found:
        try:
            out.append(float(s))
        except ValueError:
            continue
    return out


def extract_last_number(text: str) -> Optional[float]:
    nums = extract_all_numbers(text)
    return nums[-1] if nums else None


def compute_errors(gt: float, pred: Optional[float]) -> Dict[str, float]:
    """
    Ratio-based thresholds (same form as depth δ1 metrics): per-batch mean of
    max(gt/pred, pred/gt) < 1.25^i for i=1,2,3. Here batch is one scalar pair.
    """
    out: Dict[str, float] = {"thresh": float("nan"), "a1": 0.0, "a2": 0.0, "a3": 0.0}
    if pred is None or not np.isfinite(pred) or not np.isfinite(gt):
        return out
    if gt <= 0 or pred <= 0:
        return out
    g = np.asarray([gt], dtype=np.float64)
    p = np.asarray([pred], dtype=np.float64)
    thresh = np.maximum(g / p, p / g)
    out["thresh"] = float(thresh[0])
    out["a1"] = float((thresh < 1.25).mean())
    out["a2"] = float((thresh < 1.25**2).mean())
    out["a3"] = float((thresh < 1.25**3).mean())
    return out


def compute_errors_list(
    answer_in_meters: Sequence[float],
    response_in_meters: Optional[Sequence[float]],
) -> Dict[str, float]:
    """
    Per dimension j: r_j = max(gt_j/pred_j, pred_j/gt_j). Then r_bar = mean(r_j); this is the
    single summary ratio (``thresh``). Success flags match the scalar case: a1 = (r_bar < 1.25),
    a2 = (r_bar < 1.25²), a3 = (r_bar < 1.25³), as 0.0 or 1.0. ``mean_rel_error`` is the mean of
    |pred−gt| / (gt + 1e-4) over dimensions.
    """
    out: Dict[str, float] = {
        "thresh": float("nan"),
        "a1": 0.0,
        "a2": 0.0,
        "a3": 0.0,
        "mean_rel_error": float("nan"),
    }
    if response_in_meters is None:
        return out
    g = np.asarray([float(x) for x in answer_in_meters], dtype=np.float64)
    p = np.asarray([float(x) for x in response_in_meters], dtype=np.float64)
    if g.size != p.size or g.size == 0:
        return out
    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(p)):
        return out
    if np.any(g <= 0) or np.any(p <= 0):
        return out
    per_dim_ratio = np.maximum(g / p, p / g)
    rel_err = np.abs(p - g) / (g + 1e-4)
    r_bar = float(np.mean(per_dim_ratio))
    out["thresh"] = r_bar
    out["mean_rel_error"] = float(np.mean(rel_err))
    out["a1"] = 1.0 if r_bar < 1.25 else 0.0
    out["a2"] = 1.0 if r_bar < 1.25**2 else 0.0
    out["a3"] = 1.0 if r_bar < 1.25**3 else 0.0
    return out


def numeric_match(pred: Optional[float], gold: float, rtol: float, atol: float) -> bool:
    if pred is None:
        return False
    return abs(pred - gold) <= atol + rtol * abs(gold)


def numeric_match_list(
    pred: Optional[Sequence[float]],
    gold: Sequence[float],
    rtol: float,
    atol: float,
) -> bool:
    if pred is None or len(pred) != len(gold):
        return False
    return all(numeric_match(float(pj), float(gj), rtol, atol) for pj, gj in zip(pred, gold))


def write_eval_signals(run_dir: Path, correct: bool) -> None:
    """Same outputs as repo/reasoning-bank/Toolshed/evaluate_qspatial_trajectory.py."""
    rm = 1 if correct else 0
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "gt.json").write_text(
        json.dumps({"correct": rm}, indent=2),
        encoding="utf-8",
    )
    pdir = run_dir / "pipeline"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "autoeval.json").write_text(
        json.dumps([{"rm": rm}], indent=2),
        encoding="utf-8",
    )


def run_induce_memory_subprocess(
    *,
    run_dir: Path,
    induce_model: str,
    criteria: str,
    memory_mode: str,
    judge_model: Optional[str],
    hierarchy_output_path: Optional[Path] = None,
    scene: Optional[str] = None,
    question_type: Optional[str] = None,
    object_category: Optional[str] = None,
    available_tools: Optional[List[str]] = None,
    optimized_trajectory_score: float = 0.6,
    trial_runs: int = 5,
) -> None:
    if not _INDUCE_SCRIPT.is_file():
        raise FileNotFoundError(f"induce_memory.py not found at {_INDUCE_SCRIPT}")
    cmd = [
        sys.executable,
        str(_INDUCE_SCRIPT),
        "--run_dir",
        str(run_dir.resolve()),
        "--criteria",
        criteria,
        "--model",
        induce_model,
        "--memory_mode",
        memory_mode,
    ]
    if judge_model:
        cmd.extend(["--judge_model", judge_model])
    if hierarchy_output_path is not None:
        cmd.extend(["--hierarchy-output-path", str(hierarchy_output_path.resolve())])
    if scene:
        cmd.extend(["--scene", scene])
    if question_type:
        cmd.extend(["--question-type", question_type])
    if object_category:
        cmd.extend(["--object-category", object_category])
    if available_tools:
        cmd.extend(["--available-tools", ",".join(available_tools)])
    cmd.extend(["--optimized-trajectory-score", str(optimized_trajectory_score)])
    cmd.extend(["--trial-runs", str(trial_runs)])
    subprocess.run(cmd, check=True, cwd=str(_TOOLSHE_DIR))


def run_scaling_evolve_subprocesses(
    *,
    result_dir: Path,
    question_index: int,
    num_trials: int,
    criteria: str,
    induce_model: str,
    memory_mode: str,
    judge_model: Optional[str],
    hierarchy_output_path: Optional[Path] = None,
    scene: Optional[str] = None,
    question_type: Optional[str] = None,
    object_category: Optional[str] = None,
    available_tools: Optional[List[str]] = None,
    optimized_trajectory_score: float = 0.6,
) -> None:
    """Per-question Toolshed step-2: trajectory eval per trial, then induce_scaling → hierarchy bank."""
    if not _EVAL_TRAJ_SCRIPT.is_file():
        raise FileNotFoundError(f"evaluate_qspatial_trajectory.py not found at {_EVAL_TRAJ_SCRIPT}")
    if not _INDUCE_SCALING_SCRIPT.is_file():
        raise FileNotFoundError(f"induce_scaling.py not found at {_INDUCE_SCALING_SCRIPT}")
    for t in range(num_trials):
        rd = result_dir / f"results_{t}" / f"item_{question_index}"
        subprocess.run(
            [sys.executable, str(_EVAL_TRAJ_SCRIPT), "--run_dir", str(rd.resolve())],
            check=True,
            cwd=str(_TOOLSHE_DIR),
        )
    cmd = [
        sys.executable,
        str(_INDUCE_SCALING_SCRIPT),
        "--result_dir",
        str(result_dir.resolve()),
        "--question-index",
        str(question_index),
        "--num_trials",
        str(num_trials),
        "--criteria",
        criteria,
        "--model",
        induce_model,
        "--memory_mode",
        memory_mode,
    ]
    if judge_model:
        cmd.extend(["--judge_model", judge_model])
    if hierarchy_output_path is not None:
        cmd.extend(["--hierarchy-output-path", str(hierarchy_output_path.resolve())])
    if scene:
        cmd.extend(["--scene", scene])
    if question_type:
        cmd.extend(["--question-type", question_type])
    if object_category:
        cmd.extend(["--object-category", object_category])
    if available_tools:
        cmd.extend(["--available-tools", ",".join(available_tools)])
    cmd.extend(["--optimized-trajectory-score", str(optimized_trajectory_score)])
    subprocess.run(cmd, check=True, cwd=str(_TOOLSHE_DIR))


def print_step(step: Dict[str, Any]) -> None:
    step_type = step.get("type", "unknown")
    status = step.get("status", "")
    message = step.get("message", "")
    if step_type == "reasoning":
        print(f"\n💭 Agent message:\n{message}")
    elif step_type == "tool_decision":
        print(f"\n{status}")
        for tc in step.get("tool_calls", []):
            print(f"  - {tc['name']}")
    elif step_type in ("tool_executing", "tool_result"):
        print(f"  {status}")
    elif step_type == "synthesizing":
        print(f"\n{status}")
    elif step_type == "complete":
        print(f"\n💭 Final agent message:\n{message}")


def main() -> int:
    parser = argparse.ArgumentParser(description="QSpatial+ agentic eval with optional ReasoningBank memory.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=_DEFAULT_DATA,
        help="Directory containing annotations.json and images/",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=5,
        help="After --question-offset: take first N entries from the remainder. Use -1 for all. Ignored if --question-index is set.",
    )
    parser.add_argument(
        "--question-offset",
        type=int,
        default=0,
        help="Skip this many entries from the start of annotations `questions` (list order). "
        "E.g. 33 = start from the 34th sample (1-based). Ignored with --question-index.",
    )
    parser.add_argument(
        "--question-index",
        type=int,
        default=None,
        help="Run only the question with this annotations `question_index` (for WebArena-style per-item pipelines).",
    )
    parser.add_argument(
        "--pipeline-evolve",
        action="store_true",
        help="After each item: write gt/autoeval then run induce_memory subprocess (growing JSONL). "
        "Toolshed/pipeline_memory.py passes this by default; use that script with --no-pipeline-evolve for ablation.",
    )
    parser.add_argument(
        "--defer-eval",
        action="store_true",
        help="Do not write gt.json / pipeline/autoeval.json here; run Toolshed/evaluate_qspatial_trajectory.py as step 2.",
    )
    parser.add_argument(
        "--scaling-evolve",
        action="store_true",
        help="After each question (all inference trials): run evaluate_qspatial_trajectory per trial, "
        "then induce_scaling (updates hierarchy bank before the next question). "
        "Requires --defer-eval. Incompatible with --pipeline-evolve.",
    )
    parser.add_argument(
        "--induce-model",
        default="gpt-4o",
        help="Model key for induce_memory subprocess (see WebArena CLIENT_DICT).",
    )
    parser.add_argument(
        "--induce-criteria",
        default="gt",
        choices=["gt", "autoeval", "llm_judge"],
        help="Criteria passed to induce_memory.",
    )
    parser.add_argument(
        "--induce-memory-mode",
        default="reasoningbank",
        choices=["reasoningbank", "synapse"],
        help="memory_mode for induce_memory.",
    )
    parser.add_argument(
        "--induce-judge-model",
        default="gpt-4o",
        help="Optional --judge_model for induce_memory when criteria=llm_judge.",
    )
    parser.add_argument(
        "--optimized-trajectory-score",
        type=float,
        default=0.6,
        help="Accuracy assigned to the LLM-proposed optimized trajectory when the best run failed. "
        "Forwarded to induce_memory --optimized-trajectory-score. Must be in [0, 1].",
    )
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "vision_our.json")
    parser.add_argument("--provider", default="openai", choices=["openai", "anthropic", "bedrock"])
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument(
    "--temperature",
    type=float,
    default=None,
    help="LLM sampling temperature for agent calls (openai / anthropic / bedrock). "
    "Default: omit parameter and use the API's default.",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Skip injecting hierarchy memories (ablation).",
    )
    parser.add_argument(
        "--freeze-memory",
        action="store_true",
        help="Inject existing hierarchy memories read-only: no score recording, "
        "no induction, no bank updates. Use this to evaluate with a pre-built bank.",
    )
    parser.add_argument("--rtol", type=float, default=0.05, help="(Legacy) Relative tolerance for numeric_tol_match in meta.")
    parser.add_argument("--atol", type=float, default=0.5, help="(Legacy) Absolute tolerance for numeric_tol_match in meta.")
    parser.add_argument(
        "--eval-primary",
        type=str,
        default="a3",
        choices=["a1", "a2", "a3"],
        help="Which δ threshold defines meta['correct'] and gt.json (a1: <1.25, a2: <1.25^2, a3: <1.25^3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "outputs" / "qspatialplus_agentic",
        help="Run roots: with --inference-trials 1, {output_dir}/item_{question_index}/; "
        "with --inference-trials N>1, {output_dir}/results_{t}/item_{question_index}/ (t=0..N-1).",
    )
    parser.add_argument(
        "--inference-trials",
        type=int,
        default=1,
        help="Independent agent runs per question (same toolkit). 1: flat layout under output-dir. "
        "N>1: multi-trial layout under output-dir/results_{0..N-1}/ (for Toolshed pipeline_scaling). "
        "Incompatible with --pipeline-evolve (use 1).",
    )
    parser.add_argument("--save-pipeline", action="store_true", help="Write pipeline.json per item (slower, larger).")
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""), help="Or set OPENAI_API_KEY.")
    parser.add_argument("--base-url", default="https://35.aigcbest.top/v1", help="Optional OpenAI-compatible base URL.")
    parser.add_argument(
        "--results-jsonl",
        type=Path,
        default=None,
        help="Append one JSON result line per question (default: {output-dir}/results.jsonl).",
    )
    parser.add_argument(
        "--hierarchy-memory-path",
        type=Path,
        default=None,
        help="Path to hierarchy JSON (scene→object→entries). "
        "If set, retrieves scenario + object memories per question and writes after induction.",
    )
    parser.add_argument(
        "--trial-runs",
        type=int,
        default=5,
        help="Number of consecutive runs a newly induced trajectory must complete "
        "before joining the confirmed pool. Default 5.",
    )
    parser.add_argument(
        "--memory-top-k",
        type=int,
        default=1,
        help="Number of best confirmed hierarchy trajectories to retrieve/inject per question, "
        "ranked by mean real_score (highest first). Default 1. Only affects the non-trial "
        "best_memory(s) retrieval path.",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Override scene label for all questions (Indoor / Outdoor). "
        "If omitted, derived from dataset name then query text.",
    )
    args = parser.parse_args()
    print(f"==> --eval-primary (forward to agentic): {args.eval_primary}", flush=True)
    annot_path = args.data_root / _ANNOTATIONS
    if not annot_path.is_file():
        print(f"Missing annotations: {annot_path}")
        return 1
    if not args.config.is_file():
        print(f"Missing config: {args.config}")
        return 1
    if args.inference_trials < 1:
        print("--inference-trials must be >= 1.")
        return 1
    if args.inference_trials > 1 and args.pipeline_evolve:
        print("--pipeline-evolve does not support --inference-trials > 1; run one trial per item or disable evolve.")
        return 1
    if args.scaling_evolve and not args.defer_eval:
        print("--scaling-evolve requires --defer-eval.")
        return 1
    if args.scaling_evolve and args.pipeline_evolve:
        print("Use either --scaling-evolve or --pipeline-evolve, not both.")
        return 1
    if args.question_offset < 0:
        print("--question-offset must be >= 0.")
        return 1

    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with open(annot_path, encoding="utf-8") as f:
        data = json.load(f)
    questions: List[Dict[str, Any]] = data.get("questions", [])
    if args.question_index is not None:
        slice_q = [q for q in questions if q.get("question_index") == args.question_index]
        if not slice_q:
            print(f"No question with question_index={args.question_index}.")
            return 1
    else:
        if args.question_offset > len(questions):
            print(
                f"--question-offset {args.question_offset} is past end of list ({len(questions)} questions)."
            )
            return 1
        tail = questions[args.question_offset :]
        if args.num == -1:
            slice_q = list(tail)
        elif args.num < -1:
            print("--num must be >= -1 (-1 means all questions in the tail).")
            return 1
        elif args.num == 0:
            print("--num 0: nothing to run.")
            return 1
        else:
            slice_q = tail[: args.num]

    if not slice_q:
        print("No questions in annotations.")
        return 1

    if args.pipeline_evolve and not args.save_pipeline:
        print("Enabling --save-pipeline because --pipeline-evolve requires pipeline.json for induce_memory.")
        args.save_pipeline = True
    client_kw: Dict[str, Any] = {}
    if args.api_key:
        client_kw["api_key"] = args.api_key
    if args.base_url:
        client_kw["base_url"] = args.base_url

    with open(args.config, encoding="utf-8") as f:
        tool_configs = json.load(f)

    results_path = (
        args.results_jsonl.expanduser().resolve()
        if args.results_jsonl
        else (args.output_dir / "results.jsonl")
    )
    results_path.parent.mkdir(parents=True, exist_ok=True)

    base_system = """You are a vision-and-tools agent for spatial measurement tasks. You should use the tools to solve the measurement question.
**Units:** All geometric outputs from tools (depths, widths, distances, point clouds, 2D/3D bounding boxes tool, etc.) \
are in **meters (m)**. Treat tool readings as SI meters, and keep your reasoning and intermediate values in meters. \
When you give the final numeric answer, **align with the tools**: express it in meters unless the user explicitly \
requires another unit—in that case convert from meters correctly and state the unit clearly.

When the task asks for a numeric distance or size, end with a clear final line giving the number only \
(e.g. `Answer: 12.5` with unit in meters or as requested)."""

    # Derive a dataset-level scene hint from the data-root directory name (e.g. INDOOR_OO → Indoor).
    _dataset_scene_hint = scene_from_dataset_name(args.data_root.name) if args.data_root else "Unknown"
    _scene_override: Optional[str] = args.scene or (None if _dataset_scene_hint == "Unknown" else _dataset_scene_hint)
    _scene_override = None
    if args.hierarchy_memory_path is not None:
        hierarchy_bank_path: Optional[Path] = args.hierarchy_memory_path.expanduser().resolve()
    else:
        out_name = args.output_dir.name
        bank_dir_name = (out_name[: -len("_results")] if out_name.endswith("_results") else out_name) + "_memories_reasoningbank"
        hierarchy_bank_path = args.output_dir.parent / bank_dir_name / "hierarchy.json"

    def _load_hierarchy_bank() -> Optional[HierarchicalMemoryBank]:
        if hierarchy_bank_path is None:
            return None
        return HierarchicalMemoryBank.load_or_create(hierarchy_bank_path)

    n_trials = args.inference_trials
    print(
        f"Running {len(slice_q)} question(s) × {n_trials} inference trial(s) "
        f"(offset={args.question_offset}, --num={args.num})"
    )
    ok_count = 0
    completed = 0

    try:
        print(f"Starting toolkit with tools: {list(tool_configs.keys())}")
        handle = start_toolkit(tool_configs, detached=False, dashboard=False)
        toolkit = get_toolkit()
        agent = create_tool_agent(
            toolkit,
            provider=args.provider,
            model=args.model,
            **client_kw,
        )
        all_available_tools: List[str] = list(agent.get_all_available_tools())
        print("Available tools:", all_available_tools)
        # Outer loop: WebArena pipeline_scaling.py iterates task_ids; here each slice_q item is one task.
        for item in slice_q:
            qidx = item["question_index"]
            qtext = item["question"]
            gold = item["answer"]
            rel_image = item["image_filename"]
            img_path = args.data_root / rel_image
            if not img_path.is_file():
                print(f"[skip qidx={qidx}] missing image: {img_path}")
                continue

            # annotation qtype as fallback when LLM classification fails.
            _annot_qtype = normalize_question_type(item.get("question_type") or "")
            print(f"#### hierarchy_bank_path: {hierarchy_bank_path} ####")
            # LLM classifies scene, question_type, and object together from image + question.
            # Falls back to heuristic (scene/obj) + annotation label (qtype) on error.
            if hierarchy_bank_path is not None:
                q_scene, q_qtype, q_obj = classify_scene_object_with_llm(
                    qtext,
                    img_path,
                    model=args.model,
                    api_key=args.api_key or "",
                    base_url=args.base_url or "",
                    fallback_qtype=_annot_qtype,
                )
                if _scene_override:
                    q_scene = _scene_override
            else:
                q_scene = _scene_override or extract_scene_from_query(qtext)
                q_qtype = _annot_qtype
                q_obj = extract_object_from_query(qtext)

            # Hierarchy memory retrieval (reload each question so induction writes are visible).
            # _injected_traj: trajectory text to inject as memory (None → no injection).
            # _skip_induction: True when (scene, qtype) is in an active trial.
            _injected_traj: Optional[str] = None
            _injected_trajs: List[str] = []
            _skip_induction: bool = False
            # pdb.set_trace()
            if hierarchy_bank_path is not None and not args.no_memory:
                hbank = _load_hierarchy_bank()
                if hbank is not None:
                    if hbank.is_in_trial(q_scene, q_qtype) and not args.freeze_memory:
                        _injected_traj = hbank.get_trial_trajectory(q_scene, q_qtype)
                        _injected_trajs = [_injected_traj] if _injected_traj else []
                        _skip_induction = True
                        print(
                            f"[hierarchy] in_trial: injecting trial trajectory "
                            f"(runs_remaining={hbank.trial_runs_remaining(q_scene, q_qtype)})",
                            flush=True,
                        )
                    else:
                        _min_runs = 10 if args.freeze_memory else 0
                        _injected_trajs = hbank.best_memories(
                            q_scene, q_qtype, min_runs=_min_runs, top_k=args.memory_top_k
                        )
                        _injected_traj = _injected_trajs[0] if _injected_trajs else None

            extra_blocks: List[str] = []
            for _rank, _traj in enumerate(_injected_trajs, start=1):
                extra_blocks.append(
                    format_hierarchy_memory_block(
                        _traj, None, q_scene, q_qtype, q_obj, rank=_rank, top_k=len(_injected_trajs)
                    )
                )
            
            system_extra = "\n\n".join(extra_blocks) if extra_blocks else ""
            # system_extra = "Using pointcloud_to_bbox.detect_3d_bbox to get the width, height and length of the object in the image."
            # if system_extra:
            #     system_prompt = base_system + "\n\n" + system_extra
            # else:
            system_prompt = base_system

            image = Image.open(img_path)
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

            trial_ok = 0
            for trial in range(n_trials):
                if n_trials > 1:
                    run_dir = args.output_dir / f"results_{trial}" / f"item_{qidx}"
                else:
                    run_dir = args.output_dir / f"item_{qidx}"
                run_dir.mkdir(parents=True, exist_ok=True)

                session_id = f"qsp_{qidx}_t{trial}" if n_trials > 1 else f"qsp_{qidx}"
                session = agent.create_session(session_id, initial_images=[image])
                session.add_system_message(system_prompt)
                print("\n" + "=" * 80)
                print(
                    f"question_index={qidx} inference_trial={trial + 1}/{n_trials}"
                    if n_trials > 1
                    else f"question_index={qidx}"
                )
                print(f"image={rel_image}")
                print(f"Q: {qtext}")
                print(f"gold answer: {gold} ({item.get('answer_type')})")
                session.add_user_message(qtext, images=[image])
                session.add_user_message(system_extra)
                print(system_extra)
                print(system_extra)
                if args.data_root.name.startswith("blink_depth"):
                    task_prompt = "You are required to detect the point and use the tool to compare the depth."
                    print(task_prompt)
                    session.add_user_message(task_prompt)
                provider_kw: Dict[str, Any] = {}
                if args.temperature is not None:
                    provider_kw["temperature"] = args.temperature
                response = asyncio.run(
                    agent.get_response_async(
                        session_id,
                        step_callback=print_step,
                        track_steps=args.save_pipeline,
                        max_iterations=args.max_iterations,
                        **provider_kw,
                    )
                )
                text = response.get("response", "") or ""
                is_blink = args.data_root.name.startswith("blink")

                try:
                    image.save(run_dir / _QUERY_INPUT_FOR_INDUCT, format="PNG")
                except OSError as e:
                    print(f"[warn] could not save {run_dir / _QUERY_INPUT_FOR_INDUCT}: {e}", flush=True)
                task_id = f"qspatialplus.{qidx}.t{trial}" if n_trials > 1 else f"qspatialplus.{qidx}"
                if args.save_pipeline:
                    save_agentic_run_artifacts(
                        agent,
                        session_id,
                        response,
                        run_dir,
                        query=qtext,
                        save_pipeline=True,
                        task_id=task_id,
                    )

                if is_blink:
                    completed += 1
                    meta = {
                        "question_index": qidx,
                        "inference_trial": trial,
                        "question": qtext,
                        "image_filename": rel_image,
                        "answer": gold,
                        "answer_type": item.get("answer_type"),
                        "question_type": item.get("question_type"),
                        "response": text,
                    }
                    with open(run_dir / "meta.json", "w", encoding="utf-8") as mf:
                        json.dump(meta, mf, indent=2, ensure_ascii=False)
                    print(f"[blink] response saved (completed={completed})")
                else:
                    nums = extract_all_numbers(text)

                    if isinstance(gold, (list, tuple)):
                        gold_list = [float(x) for x in gold]
                        n_g = len(gold_list)
                        pred_list: Optional[List[float]] = (
                            [float(x) for x in nums[-n_g:]] if len(nums) >= n_g else None
                        )
                        err = compute_errors_list(gold_list, pred_list)
                        parsed_number: Any = pred_list
                        tol_match = numeric_match_list(pred_list, gold_list, args.rtol, args.atol)
                        if pred_list is not None and len(pred_list) == len(gold_list):
                            mae = float(np.mean(np.abs(np.asarray(pred_list) - np.asarray(gold_list))))
                        else:
                            mae = None
                    else:
                        parsed_number = extract_last_number(text)
                        err = compute_errors(float(gold), parsed_number)
                        tol_match = numeric_match(parsed_number, float(gold), args.rtol, args.atol)
                        gfv = float(gold)
                        if parsed_number is not None and np.isfinite(parsed_number) and np.isfinite(gfv):
                            mae = float(abs(parsed_number - gfv))
                        else:
                            mae = None
                    match = bool(err[args.eval_primary] >= 0.5)
                    completed += 1
                    if match:
                        ok_count += 1
                        trial_ok += 1

                    meta = {
                        "question_index": qidx,
                        "inference_trial": trial,
                        "question": qtext,
                        "image_filename": rel_image,
                        "answer": gold,
                        "answer_type": item.get("answer_type"),
                        "question_type": item.get("question_type"),
                        "response": text,
                        "parsed_number": parsed_number,
                        "ratio_thresh": err["thresh"],
                        "a1_delta125": err["a1"],
                        "a2_delta125_sq": err["a2"],
                        "a3_delta125_cube": err["a3"],
                        "mean_rel_error": err.get("mean_rel_error"),
                        "mae": mae,
                        "eval_primary": args.eval_primary,
                        "correct": match,
                        "numeric_tol_match": tol_match,
                    }
                    with open(run_dir / "meta.json", "w", encoding="utf-8") as mf:
                        json.dump(meta, mf, indent=2, ensure_ascii=False)

                    if not args.defer_eval:
                        write_eval_signals(run_dir, match)

                    # Record trial run scores directly (induce is skipped during trial,
                    # so induce_memory.py won't run; agentic must record here instead).
                    # Non-trial runs are recorded by induce_memory.py via record_run_and_create.
                    # Skipped entirely when --freeze-memory is set (read-only bank).
                    _hbank_rw = None
                    if (
                        hierarchy_bank_path is not None
                        and _skip_induction
                        and _injected_traj is not None
                        and not args.freeze_memory
                    ):
                        _hbank_rw = _load_hierarchy_bank()
                        if _hbank_rw is not None:
                            _hbank_rw.record_run(
                                q_scene, q_qtype, _injected_traj, 1.0 if match else 0.0
                            )
                            _hbank_rw.save(hierarchy_bank_path)
                            _still_in_trial = _hbank_rw.is_in_trial(q_scene, q_qtype)
                            _remaining = _hbank_rw.trial_runs_remaining(q_scene, q_qtype)
                            print(
                                f"[hierarchy] trial record_run scene={q_scene!r} qtype={q_qtype!r} "
                                f"score={1.0 if match else 0.0:.1f} "
                                f"still_in_trial={_still_in_trial} remaining={_remaining}",
                                flush=True,
                            )

                    if args.pipeline_evolve and not _skip_induction and not args.freeze_memory:
                        print(f"\n=== induce_memory item_{qidx} ===", flush=True)
                        run_induce_memory_subprocess(
                            run_dir=run_dir,
                            induce_model=args.induce_model,
                            criteria=args.induce_criteria,
                            memory_mode=args.induce_memory_mode,
                            judge_model=args.induce_judge_model,
                            hierarchy_output_path=hierarchy_bank_path,
                            scene=q_scene,
                            question_type=q_qtype,
                            object_category=q_obj,
                            available_tools=all_available_tools,
                            optimized_trajectory_score=args.optimized_trajectory_score,
                            trial_runs=args.trial_runs,
                        )
                    elif args.pipeline_evolve and not args.freeze_memory:
                        remaining = _hbank_rw.trial_runs_remaining(q_scene, q_qtype) if hierarchy_bank_path is not None else 0
                        print(
                            f"[hierarchy] skipping induction — in trial "
                            f"({remaining} runs remaining)",
                            flush=True,
                        )

                    print(f"parsed={parsed_number} correct={match} (running acc {ok_count}/{completed})")

                with open(results_path, "a", encoding="utf-8") as rf:
                    rf.write(json.dumps(meta, ensure_ascii=False) + "\n")

                agent.clear_session(session_id)

            if args.scaling_evolve:
                result_root = args.output_dir if n_trials > 1 else args.output_dir.parent
                judge = args.induce_judge_model if args.induce_criteria == "llm_judge" else None
                print(f"\n=== scaling-evolve: eval + induce_scaling (item_{qidx}) ===", flush=True)
                run_scaling_evolve_subprocesses(
                    result_dir=result_root,
                    question_index=qidx,
                    num_trials=n_trials,
                    criteria=args.induce_criteria,
                    induce_model=args.induce_model,
                    memory_mode=args.induce_memory_mode,
                    judge_model=judge,
                    hierarchy_output_path=hierarchy_bank_path,
                    scene=q_scene,
                    question_type=q_qtype,
                    object_category=q_obj,
                    available_tools=all_available_tools,
                    optimized_trajectory_score=args.optimized_trajectory_score,
                )

        print(f"\nDone. Accuracy on completed items: {ok_count}/{max(completed, 1)}")
    finally:
        shutdown_toolkit()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
