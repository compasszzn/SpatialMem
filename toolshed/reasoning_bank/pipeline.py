# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.

"""Serialize Toolshed agentic runs for ReasoningBank-style memory induction."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def save_agentic_run_artifacts(
    agent: Any,
    session_id: str,
    response: Dict[str, Any],
    output_dir: Path | str,
    *,
    query: str,
    save_pipeline: bool = True,
    task_id: Optional[str] = None,
    task_query_image: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Save tool-generated images and optional pipeline/ (steps, reasoning, per-step images).

    Mirrors examples/agentic.py post-run export so runs can be consumed by
    repo/reasoning-bank/Toolshed/induce_memory.py.

    Returns a dict of paths and counts for logging.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Any] = {
        "output_dir": str(output_dir.resolve()),
        "tool_image_paths": [],
        "pipeline_dir": None,
        "pipeline_json": None,
        "variable_names_json": None,
        "query_input_png": None,
    }

    if task_query_image is not None:
        qin = output_dir / "query_input.png"
        try:
            task_query_image.save(qin, format="PNG")
            out["query_input_png"] = str(qin.resolve())
        except Exception as e:  # noqa: BLE001
            out["query_input_png"] = f"(save failed: {e})"

    tool_images = agent.get_tool_generated_images(session_id)
    if tool_images:
        for i, item in enumerate(tool_images):
            img = item.get("image")
            tool_name = item.get("tool_name", "unknown")
            if img is not None:
                tpath = output_dir / f"tool_{i}_{tool_name}.png"
                img.save(tpath)
                out["tool_image_paths"].append(str(tpath.resolve()))

    if save_pipeline and "steps" in response:
        pipeline_dir = output_dir / "pipeline"
        pipeline_dir.mkdir(parents=True, exist_ok=True)

        steps_for_json: List[Dict[str, Any]] = []
        variable_names_log: List[Dict[str, Any]] = []
        for step in response.get("steps", []):
            step_copy = dict(step)
            if step_copy.get("type") == "tool_result":
                if step_copy.get("has_image") and "image_data" in step_copy:
                    b64 = step_copy.pop("image_data")
                    fn = (
                        f"step_{step.get('iteration', 0)}_"
                        f"{step.get('tool_index', 0)}_"
                        f"{step.get('tool_name', 'tool')}.png"
                    )
                    img_path = pipeline_dir / fn
                    try:
                        img_bytes = base64.b64decode(b64)
                        with open(img_path, "wb") as f:
                            f.write(img_bytes)
                        step_copy["image_saved"] = str(img_path.relative_to(output_dir))
                    except Exception as e:  # noqa: BLE001
                        step_copy["image_saved"] = f"(decode failed: {e})"
                if step_copy.get("stored_variables"):
                    variable_names_log.append(
                        {
                            "tool_name": step_copy.get("tool_name"),
                            "iteration": step_copy.get("iteration"),
                            "tool_index": step_copy.get("tool_index"),
                            "variable_names": step_copy["stored_variables"],
                        }
                    )
            steps_for_json.append(step_copy)

        pipeline_data = {
            "task_id": task_id,
            "query": query,
            "response": response.get("response"),
            "iterations": response.get("iterations"),
            "tool_calls_made": response.get("tool_calls_made"),
            "variable_names_log": variable_names_log,
            "steps": steps_for_json,
            "reasoning": response.get("reasoning", []),
        }
        pipeline_path = pipeline_dir / "pipeline.json"
        with open(pipeline_path, "w", encoding="utf-8") as f:
            json.dump(pipeline_data, f, indent=2, ensure_ascii=False)

        variables_path = pipeline_dir / "variable_names.json"
        with open(variables_path, "w", encoding="utf-8") as f:
            json.dump({"variable_names_log": variable_names_log}, f, indent=2, ensure_ascii=False)

        out["pipeline_dir"] = str(pipeline_dir.resolve())
        out["pipeline_json"] = str(pipeline_path.resolve())
        out["variable_names_json"] = str(variables_path.resolve())
        out["num_steps"] = len(steps_for_json)
        out["num_reasoning"] = len(pipeline_data.get("reasoning", []))

    return out
