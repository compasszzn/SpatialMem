# Copyright (c) 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""
Induce ReasoningBank-style memory items from a Toolshed agentic run directory.

Expected layout (from ``agentic_qspatialplus_memory.py`` / ``toolshed.reasoning_bank.save_agentic_run_artifacts``):
  <run_dir>/
    query_input.png         # task image (same view as agent) — saved by agentic_qspatialplus_memory.py
    pipeline/pipeline.json
    pipeline/step_*_*.png   # optional per-tool_result screenshots
    gt.json                 # optional, for --criteria gt
    rubric.txt              # optional, for --criteria llm_judge

For ``memory_mode=reasoningbank``, tool-output PNGs (in pipeline step order) are attached to the
chat as images when ``--model`` maps to a vision client (e.g. ``gpt-4o``) or when
``--vision-model`` names one. Prompts require naming **exact tool registry strings** (``sam2`` vs
``sam3``, etc.), not vague “segmentation / point cloud” wording.

Parallel to WebArena/induce_memory.py: read trajectory → correctness signal → LLM extraction → append JSONL.

Each `run_dir` may include **meta.json** (`mae`, `ratio_thresh`, … from QSpatial+). The user prompt lists
trajectories (one or many) with **Trajectory quality ranking** and per-trajectory **success** / **fail** under
``--criteria``. ``--criteria llm_judge`` may still fill ``quality_score`` in [0,1] for diagnostics in headers.

With ``memory_mode=reasoningbank``, **single- and multi-``--run_dir``** use the same **PARALLEL_SI** prompt.
The output splits into a **current trajectory** block and an **optimized trajectory** block (after
``OPTIMIZED_TRAJECTORY_DELIMITER``). Both are written to the hierarchy bank when the best run failed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

_THIS = Path(__file__).resolve().parent
# Imports `prompts/` and `utils/` from this Toolshed tree only (no WebArena on sys.path).
if str(_THIS) not in sys.path:
    sys.path.insert(0, str(_THIS))

from prompts.memory_instruction import (  # noqa: E402
    LLM_JUDGE_SI,
    OPTIMIZED_TRAJECTORY_DELIMITER,
    PARALLEL_SI,
)
from utils.clients import CLIENT_DICT, GPT_Client, GPT4V_Client,GPT5V_Client,GPT5_4V_Client  # noqa: E402
from memory_hierarchy import (  # noqa: E402
    HierarchicalMemoryBank,
    extract_object_from_query,
    extract_scene_from_query,
    normalize_question_type,
)


def make_text_client(model_key: str):
    """
    GPT4V_Client is vision-only; use plain GPT chat for text-only induction/judging.
    """
    cls = CLIENT_DICT[model_key]
    if cls is GPT4V_Client:
        return GPT_Client(model_name=model_key)
    return cls(model_name=model_key)


def make_vision_client(model_key: str):
    cls = CLIENT_DICT.get(model_key)
    if cls is not GPT4V_Client and cls is not GPT5V_Client and cls is not GPT5_4V_Client:
        raise ValueError(f"Model {model_key!r} is not a vision client (use e.g. gpt-4o).")
    return cls(model_name=model_key)


def resolve_induction_client(
    *,
    model_key: str,
    vision_model: str | None,
    want_images: bool,
) -> Tuple[Any, bool]:
    """Returns (client, uses_vision)."""
    if not want_images:
        return make_text_client(model_key), False
    vkey = vision_model or model_key
    if CLIENT_DICT.get(vkey) is GPT4V_Client or CLIENT_DICT.get(vkey) is GPT5V_Client or CLIENT_DICT.get(vkey) is GPT5_4V_Client:
        return make_vision_client(vkey), True
    print(
        f"[induce_memory] Skipping image inputs: model {model_key!r} is text-only and "
        f"--vision-model was not set to a vision model (e.g. gpt-4o).",
        flush=True,
    )
    return make_text_client(model_key), False


QUERY_INPUT_BASENAME = "query_input.png"


def _iter_tool_result_pngs(
    pipeline: Dict[str, Any],
    run_dir: Path,
) -> Iterable[Tuple[str, int, int, Path]]:
    """Yield (tool_name, iteration, tool_call_index, absolute_path) in step order."""
    seen: set[str] = set()
    for step in pipeline.get("steps", []):
        if step.get("type") != "tool_result":
            continue
        rel = step.get("image_saved")
        if not rel or not isinstance(rel, str) or rel.startswith("("):
            continue
        p = (run_dir / rel).resolve()
        if not p.is_file():
            continue
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            continue
        k = str(p)
        if k in seen:
            continue
        seen.add(k)
        tn = str(step.get("tool_name") or "unknown_tool")
        it = int(step.get("iteration") or 0)
        tidx = int(step.get("tool_index") or 0)
        yield tn, it, tidx, p


def build_vision_slots_single(
    run_dir: Path,
    pipeline: Dict[str, Any],
    *,
    max_tool_images: int,
) -> List[Dict[str, Any]]:
    """
    Ordered slots for multimodal induction: task input first (if present), then each tool's saved PNG.
    Each slot: path, figure (1-based), summary (human-readable mapping for the model).
    """
    slots: List[Dict[str, Any]] = []
    fig = 1
    qi = run_dir / QUERY_INPUT_BASENAME
    if qi.is_file():
        slots.append(
            {
                "path": qi.resolve(),
                "figure": fig,
                "summary": (
                    f"Figure {fig} — **Task input image** (scene shown to the agent *before* any tool call; "
                    f"**not** produced by any tool). File: `{QUERY_INPUT_BASENAME}`."
                ),
            }
        )
        fig += 1

    if max_tool_images <= 0:
        return slots

    n_tools = 0
    for tn, it, tidx, p in _iter_tool_result_pngs(pipeline, run_dir):
        if n_tools >= max_tool_images:
            break
        try:
            rel = p.relative_to(run_dir)
        except ValueError:
            rel = Path(p.name)
        slots.append(
            {
                "path": p.resolve(),
                "figure": fig,
                "summary": (
                    f"Figure {fig} — **Image saved immediately after tool `{tn}` finished** "
                    f"(agent iteration={it}, tool_call_index={tidx}). "
                    f"Interpret this figure as the visual outcome of **`{tn}`**, not another tool. File: `{rel}`."
                ),
            }
        )
        fig += 1
        n_tools += 1
    return slots


def build_vision_slots_multirun(
    run_dirs: List[Path],
    pipelines: List[Dict[str, Any]],
    *,
    max_tool_images: int,
) -> List[Dict[str, Any]]:
    """Interleave per trajectory: task input (if any), then tool-output PNGs until budget exhausted."""
    slots: List[Dict[str, Any]] = []
    fig = 1
    tool_budget = max_tool_images if max_tool_images > 0 else 0

    for t_i, (rd, pl) in enumerate(zip(run_dirs, pipelines)):
        qi = rd / QUERY_INPUT_BASENAME
        if qi.is_file():
            slots.append(
                {
                    "path": qi.resolve(),
                    "figure": fig,
                    "summary": (
                        f"Figure {fig} — **Trajectory {t_i + 1} task input** (run directory `{rd.name}`): "
                        f"scene *before* any tool; **not** a tool output. File: `{QUERY_INPUT_BASENAME}`."
                    ),
                }
            )
            fig += 1

        for tn, it, tidx, p in _iter_tool_result_pngs(pl, rd):
            if tool_budget <= 0:
                return slots
            try:
                rel = p.relative_to(rd)
            except ValueError:
                rel = Path(p.name)
            slots.append(
                {
                    "path": p.resolve(),
                    "figure": fig,
                    "summary": (
                        f"Figure {fig} — **Trajectory {t_i + 1}** (`{rd.name}`): image saved **after** tool **`{tn}`** "
                        f"(iteration={it}, tool_call_index={tidx}). File: `{rel}`."
                    ),
                }
            )
            fig += 1
            tool_budget -= 1
    return slots


def format_induction_image_ledger(slots: List[Dict[str, Any]]) -> str:
    if not slots:
        return ""
    lines = [
        "## Image ↔ role mapping (mandatory)",
        "After this text, the API sends **one image per figure below**, in **strict figure order** (Figure 1, then 2, …).",
        "When you write memory items, name the **exact tool** (`sam2` vs `sam3`, etc.) and tie claims to the correct figure.",
        "",
    ]
    for s in slots:
        lines.append(s["summary"])
        lines.append("")
    return "\n".join(lines)


def run_induction_chat(
    client: Any,
    *,
    user_text: str,
    system_msg: str,
    image_paths: List[Path],
    use_vision: bool,
    temperature: float,
) -> str:
    if use_vision and image_paths and hasattr(client, "one_step_chat_images"):
        generated, _ = client.one_step_chat_images(
            user_text,
            [str(p) for p in image_paths],
            system_msg=system_msg,
            temperature=temperature,
        )
        return str(generated)
    generated, _ = client.one_step_chat(
        user_text, system_msg=system_msg, temperature=temperature
    )
    return str(generated)


def _truncate(s: str, max_len: int = 4000) -> str:
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def format_toolshed_trajectory(
    pipeline: Dict[str, Any],
    *,
    run_dir: Path,
    max_step_text: int = 4000,
) -> str:
    """Turn pipeline.json into a text trajectory for the inductor LLM."""
    lines: List[str] = []
    q = pipeline.get("query", "")
    lines.append(f"**Query:** {q}")
    # lines.append("")
    # if pipeline.get("reasoning"):
    #     lines.append("## Reasoning excerpts (integration log)")
    #     for i, block in enumerate(pipeline["reasoning"]):
    #         lines.append(f"### Reasoning {i + 1}")
    #         if isinstance(block, str):
    #             lines.append(_truncate(block, max_step_text))
    #         else:
    #             lines.append(_truncate(json.dumps(block, ensure_ascii=False), max_step_text))
    #     lines.append("")

    lines.append("## Steps")
    for step in pipeline.get("steps", []):
        st = step.get("type", "?")
        if st in ["reasoning", "tool_decision","complete"]:
            lines.append(f"### step type={st} iter={step.get('iteration')} ")
        else:
            pass
        if st == "reasoning":
            msg = step.get("message") or step.get("status") or ""
            lines.append(_truncate(str(msg), max_step_text))
        elif st == "tool_decision":
            lines.append(step.get("status", ""))
            for tc in step.get("tool_calls") or []:
                name = tc.get("name", "")
                args = tc.get("arguments", tc.get("args", ""))
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                lines.append(f"  - **`{name}`**({_truncate(args, max_step_text)})")
        # elif st == "tool_executing":
        #     lines.append(step.get("status", ""))
        # elif st == "tool_result":
        #     lines.append(f"tool: **`{step.get('tool_name', '')}`**")
        #     res = step.get("result") or step.get("message") or ""
        #     lines.append(_truncate(str(res), max_step_text))
            # if step.get("image_saved"):
            #     img_ref = step["image_saved"]
            #     lines.append(f"(png saved under run_dir: {img_ref})")
        # elif st == "synthesizing":
        #     lines.append(step.get("status", ""))
        elif st == "complete":
            msg = step.get("message") or ""
            lines.append(_truncate(str(msg), max_step_text))
        else:
            pass
            # lines.append(_truncate(json.dumps(step, ensure_ascii=False), max_step_text))
        # lines.append("")

    final = pipeline.get("response")
    if final:
        lines.append("## Final response (model)")
        lines.append(_truncate(str(final), max_step_text))

    return "\n".join(lines).strip()


def _reward_from_gt(run_dir: Path) -> float:
    path = run_dir / "gt.json"
    if not path.is_file():
        raise FileNotFoundError(f"gt.json not found under {run_dir}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "cum_reward" in data:
        return float(data["cum_reward"])
    if "correct" in data:
        v = data["correct"]
        return float(v if isinstance(v, (int, float)) else int(bool(v)))
    if "success" in data:
        return 1.0 if data["success"] else 0.0
    raise ValueError(f"gt.json must contain cum_reward, correct, or success: {path}")


def _reward_from_autoeval(run_dir: Path, model: str) -> float:
    candidates = [
        run_dir / "pipeline" / "autoeval.json",
        run_dir / "pipeline" / f"{model}_autoeval.json",
        run_dir / f"{model}_autoeval.json",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            "autoeval file not found: tried "
            + ", ".join(str(p) for p in candidates)
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list) and data:
        return float(data[0].get("rm", 0))
    if isinstance(data, dict) and "rm" in data:
        return float(data["rm"])
    raise ValueError(f"Unexpected autoeval JSON shape: {path}")


def _llm_judge_parse(
    client: Any,
    *,
    query: str,
    final_response: str,
    rubric: str,
) -> Dict[str, Any]:
    payload = {
        "query": query,
        "final_response": final_response,
        "rubric": rubric or "(none — use query alone)",
    }
    text = json.dumps(payload, ensure_ascii=False)
    use_json = isinstance(client, GPT_Client)
    raw, _ = client.one_step_chat(
        text,
        system_msg=LLM_JUDGE_SI,
        json_mode=use_json,
        temperature=0.0,
    )
    raw = raw.strip()
    ok = False
    qs: float | None = None
    short = ""
    try:
        obj = json.loads(raw)
        ok = bool(obj.get("correct"))
        if "quality_score" in obj and obj["quality_score"] is not None:
            qs = float(obj["quality_score"])
            qs = max(0.0, min(1.0, qs))
        short = str(obj.get("short_reason") or "")
    except json.JSONDecodeError:
        m = re.search(r'"correct"\s*:\s*(true|false)', raw, re.I)
        if m:
            ok = m.group(1).lower() == "true"
        m2 = re.search(r'"quality_score"\s*:\s*([0-9]*\.?[0-9]+)', raw)
        if m2:
            qs = max(0.0, min(1.0, float(m2.group(1))))
    if qs is None:
        qs = 1.0 if ok else 0.0
    if not short and raw:
        short = raw[:200]
    return {"correct": ok, "quality_score": qs, "short_reason": short}


def _merge_sidecar_meta(run_dir: Path, meta: Dict[str, Any]) -> None:
    """Attach optional numeric signals from meta.json (e.g. QSpatial+ agentic runs)."""
    path = run_dir / "meta.json"
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    for k in ("mae", "ratio_thresh", "parsed_number", "answer", "correct"):
        if k in data and data[k] is not None:
            meta[k] = data[k]


def resolve_status(
    criteria: str,
    run_dir: Path,
    *,
    model: str,
    rubric_path: Path | None,
    judge_model_key: str,
) -> Tuple[str, Dict[str, Any]]:
    meta: Dict[str, Any] = {"criteria": criteria}
    _merge_sidecar_meta(run_dir, meta)

    if criteria == "gt":
        reward = _reward_from_gt(run_dir)
    elif criteria == "autoeval":
        reward = _reward_from_autoeval(run_dir, model)
    elif criteria == "llm_judge":
        pipeline_path = run_dir / "pipeline" / "pipeline.json"
        pl = json.loads(pipeline_path.read_text(encoding="utf-8"))
        query = pl.get("query", "")
        final_response = str(pl.get("response", ""))
        rubric = ""
        if rubric_path and rubric_path.is_file():
            rubric = rubric_path.read_text(encoding="utf-8")
        client = make_text_client(judge_model_key)
        jp = _llm_judge_parse(
            client,
            query=query,
            final_response=final_response,
            rubric=rubric,
        )
        ok = bool(jp["correct"])
        reward = 1.0 if ok else 0.0
        meta["llm_judge_correct"] = ok
        meta["llm_judge_quality_score"] = float(jp["quality_score"])
        if jp.get("short_reason"):
            meta["llm_judge_short_reason"] = jp["short_reason"]
    else:
        raise ValueError(f"Unknown criteria: {criteria}")

    status = "success" if reward >= 1.0 else "fail"
    meta["reward"] = reward
    meta["status"] = status
    return status, meta


def _rubric_path_for_run(run_dir: Path, explicit: Path | None, criteria: str) -> Path | None:
    if criteria != "llm_judge":
        return None
    if explicit is not None and explicit.is_file():
        return explicit
    cand = run_dir / "rubric.txt"
    return cand if cand.is_file() else None


def _run_sort_key_for_ranking(status: str, cm: Dict[str, Any]) -> Tuple[Any, ...]:
    """
    Ascending sort order = best first.

    1. ``success`` (correct / true) before ``fail`` (false).
    2. Within each group: finite MAE lower first; if no MAE, then judge_quality, then reward/ratio_thresh.
    """
    success_bucket = 0 if status == "success" else 1
    mae = cm.get("mae")
    if mae is not None:
        try:
            m = float(mae)
            if math.isfinite(m):
                return (success_bucket, 0, m)
        except (TypeError, ValueError):
            pass
    qs = cm.get("llm_judge_quality_score")
    if qs is not None:
        try:
            return (success_bucket, 1, -float(qs))
        except (TypeError, ValueError):
            pass
    rew = float(cm.get("reward", 0))
    rt = cm.get("ratio_thresh")
    try:
        rtv = float(rt) if rt is not None and math.isfinite(float(rt)) else float("inf")
    except (TypeError, ValueError):
        rtv = float("inf")
    return (success_bucket, 2, -rew, rtv)


def _trajectory_header_summary(cm: Dict[str, Any], status: str) -> str:
    bits = [f"status={status}"]
    if cm.get("mae") is not None:
        bits.append(f"mae={cm['mae']}")
    if cm.get("ratio_thresh") is not None:
        bits.append(f"ratio_thresh={cm['ratio_thresh']}")
    if cm.get("llm_judge_quality_score") is not None:
        bits.append(f"judge_quality={cm['llm_judge_quality_score']}")
    bits.append(f"reward={cm.get('reward')}")
    return ", ".join(bits)


def _multi_run_bundle(
    run_dirs: List[Path],
    criteria: str,
    model: str,
    explicit_rubric: Path | None,
    judge_key: str,
):
    """Build prompt bundle and per-run metadata for multi-trial induction."""
    pipelines: List[Dict[str, Any]] = []
    statuses: List[str] = []
    crit_metas: List[Dict[str, Any]] = []
    trajectories: List[str] = []

    for rd in run_dirs:
        pipeline_path = rd / "pipeline" / "pipeline.json"
        if not pipeline_path.is_file():
            raise SystemExit(f"Missing {pipeline_path}")
        pl = json.loads(pipeline_path.read_text(encoding="utf-8"))
        pipelines.append(pl)
        rp = _rubric_path_for_run(rd, explicit_rubric, criteria)
        st, cm = resolve_status(criteria, rd, model=model, rubric_path=rp, judge_model_key=judge_key)
        statuses.append(st)
        crit_metas.append(cm)
        trajectories.append(format_toolshed_trajectory(pl, run_dir=rd))

    queries = {pl.get("query", "") for pl in pipelines}
    if len(queries) > 1:
        raise SystemExit(f"Multi-run_dir induce requires the same query; got {queries!r}")

    parts: List[str] = []
    q0 = next(iter(queries)) if queries else ""
    parts.append(f"**Query:** {q0}")
    parts.append("")

    n = len(run_dirs)
    order_best_first = sorted(
        range(n),
        key=lambda i: _run_sort_key_for_ranking(statuses[i], crit_metas[i]),
    )
    rank_of = [0] * n
    for r, i in enumerate(order_best_first):
        rank_of[i] = r + 1

    parts.append(
        "**Trajectory quality ranking (best → worst; primary: **success before fail** (gt/autoeval/judge); "
        "within each group: lower MAE when `meta.json` provides it; else `llm_judge` quality_score; "
        "else reward + ratio_thresh):** "
        + " → ".join(f"Traj {j + 1}" for j in order_best_first)
    )
    parts.append("")

    for i, rd in enumerate(run_dirs):
        summ = _trajectory_header_summary(crit_metas[i], statuses[i])
        parts.append(
            f"**Trajectory {i + 1}** (run_dir={rd.name}, quality_rank={rank_of[i]}/{n}, {summ})"
        )
        parts.append("")
        parts.append(trajectories[i])
        parts.append("")

    bundle = "\n".join(parts).strip()
    return bundle, statuses, crit_metas, pipelines, order_best_first


def _write_jsonl_record(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _parse_induction_output(text: str) -> Tuple[str, str]:
    """
    Split PARALLEL_SI output into (current_trajectory, optimized_trajectory).
    If the delimiter is missing, treat the whole reply as current-only.
    """
    if OPTIMIZED_TRAJECTORY_DELIMITER not in text:
        return text.strip(), ""
    current, optimized = text.split(OPTIMIZED_TRAJECTORY_DELIMITER, 1)
    return current.strip(), optimized.strip()


_PIPELINE_LINE_RE = re.compile(r"##\s*Pipeline\s+(.+)", re.IGNORECASE)
_TOOL_MARKER_RE = re.compile(r"<<([^<>]+)>>")


def _dedup_tools(tools: list) -> list:
    """Remove duplicate tool names while preserving first-occurrence order."""
    seen: set = set()
    out = []
    for t in tools:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _extract_pipeline_chain(text: str) -> str:
    """Extract the <<tool>> → <<tool>> chain from a trajectory block.

    Looks for a '## Pipeline' line first; falls back to collecting all <<tool>> markers.
    Duplicate tool names are removed (first occurrence kept).
    Returns empty string when no markers are found.
    """
    m = _PIPELINE_LINE_RE.search(text)
    if m:
        line = m.group(1).strip()
        tools = _TOOL_MARKER_RE.findall(line)
        if tools:
            return " → ".join(f"<<{t}>>" for t in _dedup_tools(tools))
    tools = _TOOL_MARKER_RE.findall(text)
    if tools:
        return " → ".join(f"<<{t}>>" for t in _dedup_tools(tools))
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Induce memory from a Toolshed run directory.")
    parser.add_argument(
        "--run_dir",
        action="append",
        dest="run_dirs",
        required=True,
        help="Run directory (contains pipeline/pipeline.json). Repeat for multi-trajectory induce.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Append one JSONL record per invocation. Optional when --hierarchy-output-path is set.",
    )
    parser.add_argument(
        "--criteria",
        type=str,
        default="gt",
        choices=["gt", "autoeval", "llm_judge"],
        help="How to label the trajectory (like WebArena gt vs autoeval).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        choices=list(CLIENT_DICT.keys()),
        help="Model for memory induction (and for autoeval filename if criteria=autoeval).",
    )
    parser.add_argument(
        "--judge_model",
        type=str,
        default=None,
        help="Model key for llm_judge (defaults to --model).",
    )
    parser.add_argument(
        "--rubric",
        type=str,
        default=None,
        help="Path to rubric text for llm_judge (optional).",
    )
    parser.add_argument(
        "--memory_mode",
        type=str,
        default="reasoningbank",
        choices=["reasoningbank", "synapse"],
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve criteria and format trajectory only; print a JSON summary; no LLM; does not write --output_path.",
    )
    parser.add_argument(
        "--no-tool-images",
        action="store_true",
        help="Do not attach tool-output PNGs for memory induction (text-only user message).",
    )
    parser.add_argument(
        "--max-tool-images",
        type=int,
        default=16,
        help="Max tool-output PNGs after the task input (Figure 1 is always query_input.png when present).",
    )
    parser.add_argument(
        "--vision-model",
        type=str,
        default=None,
        help="Optional CLIENT_DICT key for multimodal induction when PNGs exist "
        "(e.g. gpt-4o). Defaults to --model if that entry is vision-capable.",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=None,
        help="Scene label for hierarchy memory (e.g. Indoor, Outdoor). "
        "If omitted, inferred from query text.",
    )
    parser.add_argument(
        "--object-category",
        type=str,
        default=None,
        help="Object category for hierarchy memory (e.g. chair, car). "
        "If omitted, extracted from query text.",
    )
    parser.add_argument(
        "--question-type",
        type=str,
        default=None,
        help="Question type for hierarchy memory: OO / OC / OS. "
        "If omitted, normalized from query text.",
    )
    parser.add_argument(
        "--hierarchy-output-path",
        type=str,
        default=None,
        help="Path to hierarchy JSON file (scene→qtype→object→entries). "
        "If set, writes one entry per induction call.",
    )
    parser.add_argument(
        "--available-tools",
        type=str,
        default=None,
        help="Comma-separated list of exact tool names (e.g. sam2__segment_from_point,...). "
        "Injected into the induction prompt so the LLM uses correct names in <<tool>> markers.",
    )
    parser.add_argument(
        "--optimized-trajectory-score",
        type=float,
        default=0.6,
        help="Accuracy assigned to the optimized (LLM-proposed) trajectory when the best run failed. "
        "Must be in [0, 1]. Default 0.6.",
    )
    parser.add_argument(
        "--trial-runs",
        type=int,
        default=5,
        help="Number of consecutive runs a newly induced trajectory must complete before "
        "joining the confirmed pool. Default 5.",
    )
    args = parser.parse_args()
    if not args.dry_run and not args.output_path and not args.hierarchy_output_path:
        parser.error("--output_path or --hierarchy-output-path is required unless --dry-run")

    run_dirs = [Path(p).resolve() for p in args.run_dirs]
    judge_key = args.judge_model or args.model
    explicit_rubric = Path(args.rubric).resolve() if args.rubric else None

    bundle, statuses, crit_metas, pipelines, order_best_first = _multi_run_bundle(
        run_dirs, args.criteria, args.model, explicit_rubric, judge_key
    )
    rank_1based = [i + 1 for i in order_best_first]
    task_id = pipelines[0].get("task_id") or run_dirs[0].name
    pipeline_paths = [str(rd / "pipeline" / "pipeline.json") for rd in run_dirs]

    want_try_images = args.memory_mode == "reasoningbank" and not args.no_tool_images
    vision_slots = (
        build_vision_slots_multirun(
            run_dirs, pipelines, max_tool_images=args.max_tool_images
        )
        if want_try_images
        else []
    )

    tool_preamble = ""
    if args.available_tools:
        tools = [t.strip() for t in args.available_tools.split(",") if t.strip()]
        if tools:
            tool_preamble = (
                "## Available tools (use EXACT names inside <<…>> markers)\n"
                + "\n".join(f"  - {t}" for t in tools)
                + "\n\n"
            )
    user_text = tool_preamble + bundle + "\n" + format_induction_image_ledger(vision_slots)
    image_paths = [s["path"] for s in vision_slots]

    if args.dry_run:
        print(
            json.dumps(
                {
                    "task_id": task_id,
                    "n_runs": len(run_dirs),
                    "quality_rank_trajectory_1based_best_first": rank_1based,
                    "statuses": statuses,
                    "criteria_meta": crit_metas,
                    "pipeline_paths": pipeline_paths,
                    "bundle_chars": len(bundle),
                    "induction_image_count": len(image_paths),
                    "induction_image_preview": [str(p) for p in image_paths[:8]],
                    "bundle_preview": _truncate(bundle, 1200),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    use_vision = False
    if args.memory_mode == "reasoningbank":
        llm_client, use_vision = resolve_induction_client(
            model_key=args.model,
            vision_model=args.vision_model,
            want_images=bool(image_paths),
        )
        generated = run_induction_chat(
            llm_client,
            user_text=user_text,
            system_msg=PARALLEL_SI,
            image_paths=image_paths,
            use_vision=use_vision,
            temperature=0.7,
        )
    elif args.memory_mode == "synapse":
        blocks = [
            format_toolshed_trajectory(pl, run_dir=rd)
            for rd, pl, st in zip(run_dirs, pipelines, statuses)
            if st == "success"
        ]
        generated = "\n\n---\n\n".join(blocks) if blocks else ""
    else:
        raise SystemExit(f"Unsupported memory_mode {args.memory_mode}")

    combo_status = "mixed" if len(set(statuses)) > 1 else statuses[0]
    current_traj, optimized_traj = _parse_induction_output(generated)
    out_record: Dict[str, Any] = {
        "task_id": task_id,
        "query": pipelines[0].get("query", ""),
        "status": combo_status,
        "per_run_status": statuses,
        "quality_rank_trajectory_1based_best_first": rank_1based,
        "current_trajectory": current_traj,
        "optimized_trajectory": optimized_traj,
        "criteria_meta": {"per_run": crit_metas},
        "pipeline_paths": pipeline_paths,
        "source": "toolshed",
        "induction_multimodal": bool(use_vision and image_paths),
        "induction_image_count": len(image_paths),
    }
    if args.output_path:
        _write_jsonl_record(Path(args.output_path), out_record)

    if args.hierarchy_output_path:
        from memory_hierarchy import extract_tool_key
        query_text = pipelines[0].get("query", "")
        scene = (args.scene or extract_scene_from_query(query_text)).strip() or "Unknown"
        qtype = (args.question_type or normalize_question_type(query_text)).strip() or "Unknown"
        best_status = statuses[order_best_first[0]] if order_best_first else combo_status
        current_accuracy = 1.0 if best_status == "success" else 0.0

        hbank = HierarchicalMemoryBank.load_or_create(Path(args.hierarchy_output_path))

        # Always record the actual trajectory the agent ran with its real score.
        # This handles cold-start runs (no injection) and confirmed-injection runs alike.
        current_chain = _extract_pipeline_chain(current_traj)
        if current_chain:
            hbank.record_run_and_create(
                scene=scene,
                qtype=qtype,
                trajectory=current_chain,
                score=current_accuracy,
                query=query_text,
                task_id=str(task_id),
            )
            tkey = extract_tool_key(current_chain)
            print(
                f"[induce_memory] record_run scene={scene!r} qtype={qtype!r} "
                f"tool_key={tkey!r} score={current_accuracy} → {args.hierarchy_output_path}",
                flush=True,
            )

        if best_status == "fail" and optimized_traj:
            optimized_chain = _extract_pipeline_chain(optimized_traj)
            if optimized_chain:
                tkey_opt = extract_tool_key(optimized_chain)
                started = hbank.add_induction_result(
                    scene=scene,
                    qtype=qtype,
                    trajectory=optimized_chain,
                    query=query_text,
                    task_id=str(task_id) + "_optimized",
                    n_trial_runs=args.trial_runs,
                )
                if started:
                    print(
                        f"[induce_memory] trial started (optimized): scene={scene!r} qtype={qtype!r} "
                        f"tool_key={tkey_opt!r} → {args.hierarchy_output_path}",
                        flush=True,
                    )
                else:
                    print(
                        f"[induce_memory] skip optimized entry (already confirmed or trial active): "
                        f"scene={scene!r} qtype={qtype!r} tool_key={tkey_opt!r}",
                        flush=True,
                    )
        else:
            print(
                f"[induce_memory] best_status={best_status!r}; no new trajectory to induce.",
                flush=True,
            )

        hbank.save(Path(args.hierarchy_output_path))


if __name__ == "__main__":
    main()
