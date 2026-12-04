#!/usr/bin/env python3

# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
Example of using the unified LLM integration with step-by-step callbacks.

This copy lives under ``repo/reasoning-bank/Toolshed/``; it adds the project root
(``SpaceTools-Toolshed/``) to ``sys.path`` so ``import toolshed`` works when you run
from this folder.

Usage (from anywhere):
    python repo/reasoning-bank/Toolshed/agentic.py --config configs/vision_our.json --image <path> "<query>"

Environment (optional; overrides built-in defaults for the OpenAI-compatible client):
    OPENAI_BASE_URL, OPENAI_API_KEY
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

import sys
import argparse
import asyncio
import json
from pathlib import Path

from PIL import Image

# SpaceTools-Toolshed root: .../Toolshed -> reasoning-bank -> repo -> project root
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from toolshed import start_toolkit, get_toolkit, shutdown_toolkit
from toolshed.agent import create_tool_agent
from toolshed.reasoning_bank.pipeline import save_agentic_run_artifacts


def print_step(step):
    """Callback function to print step information to console."""
    step_type = step.get("type", "unknown")
    status = step.get("status", "")
    message = step.get("message", "")

    if step_type == "reasoning":
        print(f"\n💭 Agent message:\n{message}")
    elif step_type == "tool_decision":
        print(f"\n{status}")
        tool_calls = step.get("tool_calls", [])
        for tc in tool_calls:
            print(f"  - {tc['name']}")
    elif step_type == "tool_executing":
        print(f"  {status}")
    elif step_type == "tool_result":
        print(f"  {status}")
    elif step_type == "synthesizing":
        print(f"\n{status}")
    elif step_type == "complete":
        print(f"\n💭 Final agent message:\n{message}")


def main():
    parser = argparse.ArgumentParser(
        description="Run LLM integration example with step-by-step output (ReasoningBank Toolshed copy)"
    )
    parser.add_argument(
        "--provider",
        default="openai",
        choices=["openai", "anthropic", "bedrock"],
        help="LLM provider",
    )
    parser.add_argument("--model", default="gpt-5-nano", help="Model id")
    parser.add_argument(
        "--config",
        default="configs/vision_test.json",
        help="Tool JSON config (relative paths resolve from project root)",
    )
    parser.add_argument(
        "--image",
        default="/hpc2hdd/home/mpeng885/zzn/project/SpaceTools-Toolshed/data/stage3_vlm/SUNRGBD_OS/images/SUNRGBD/kv2/kinect2data/000199_2014-06-02_15-35-11_260595134347_rgbf000034-resize/image/0000034.jpg",
        help="Path to image (optional)",
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=(
            "What is the width, height, length of the bathtub, measured in meters? Use wilddet3d to get the size with the name of the bathtub."
        ),
        help="Query string",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/agentic/run001",
        help="Artifact output directory (relative to CWD unless absolute)",
    )
    parser.add_argument(
        "--save-pipeline",
        action="store_false",
        default=True,
        help="Save pipeline JSON for ReasoningBank",
    )
    parser.add_argument("--task-id", default="run001", help="Task id in pipeline.json")

    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = _PROJECT_ROOT / config_path
    if not config_path.exists():
        print(f"Error: Config file not found at {config_path}")
        return 1

    print(f"Loading tool config from {config_path}")
    with open(config_path, "r") as f:
        tool_configs = json.load(f)

    image = None
    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = _PROJECT_ROOT / image_path
    if args.image:
        if not image_path.exists():
            print(f"Error: Image not found at {image_path}")
            return 1
        print(f"Loading image from {image_path}")
        image = Image.open(image_path)
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

    print(f"Starting toolkit with tools: {list(tool_configs.keys())}")

    system_prompt = """You are a vision-and-tools agent for spatial measurement tasks.

**Tools (examples):**
- **wilddet3d**: monocular 3D detection from the image alone—e.g. ``detect_3d_bbox_from_text(image, obj_name)`` returns ``boxes``, ``boxes3d`` (N×10, metres), scores, and ``$wilddet3d_{obj_name}_obb_*`` style variables for extents.
- **qwenvl**: 2D boxes or VLM 3D estimates; **sam3**: segment from a box; **moge**: depth / point cloud; **bounding_box** ``compute_bbox(point_cloud, mask, focal_length_px, object_name)`` needs a non-empty **object_name** for variable disambiguation; **metric_ops** for distances when applicable.

**Units:** Treat geometric tool outputs as **metres** unless a tool doc says otherwise. For a numeric final answer, end with a clear line (e.g. ``Answer: … m``).

Prefer the smallest tool chain that answers the question; use wilddet3d when the user only needs 3D size from a single RGB view and a category (or box/point) prompt."""

    base_url = os.environ.get("OPENAI_BASE_URL", "https://35.aigcbest.top/v1")
    api_key = os.environ.get(
        "OPENAI_API_KEY",
        os.environ.get("OPENAI_API_KEY", ""),
    )

    try:
        handle =start_toolkit(tool_configs, detached=False, dashboard=False)
        toolkit = get_toolkit()

        print(f"Initializing {args.provider} with model {args.model}")
        agent = create_tool_agent(
            toolkit,
            provider=args.provider,
            model=args.model,
            base_url=base_url,
            api_key=api_key,
        )

        llm_tools = agent.get_available_tools()
        print(f"Tools exposed to the LLM: {len(llm_tools)} — {llm_tools}")

        session_id = "example_session"
        images = [image] if image else None
        session = agent.create_session(session_id, initial_images=images)
        session.add_system_message(system_prompt)

        print(f"\nQuery: {args.query}")
        if image:
            print(f"Image: {image_path} ({image.width}x{image.height})")
        print("=" * 80)
        session.add_user_message(args.query, images=images)

        response = asyncio.run(
            agent.get_response_async(
                session_id,
                step_callback=print_step,
                track_steps=args.save_pipeline,
                max_iterations=10,
            )
        )

        print("\n" + "=" * 80)
        print("\nFINAL RESPONSE:")
        print("-" * 80)
        print(response["response"])
        print("-" * 80)
        print(f"\nTotal iterations: {response['iterations']}")
        print(f"Total tool calls: {response['tool_calls_made']}")

        saved = save_agentic_run_artifacts(
            agent,
            session_id,
            response,
            args.output_dir,
            query=args.query,
            save_pipeline=args.save_pipeline,
            task_id=args.task_id,
            task_query_image=image,
        )
        for p in saved.get("tool_image_paths", []):
            print(f"\nSaved image to: {p}")
        if saved.get("pipeline_json"):
            print(f"\nSaved pipeline to: {saved['pipeline_json']}")
            print(f"  - {saved.get('num_steps', 0)} steps")
            print(f"  - {saved.get('num_reasoning', 0)} reasoning entries")
            if saved.get("variable_names_json"):
                print(f"  - Variable names: {saved['variable_names_json']}")

        agent.clear_session(session_id)

    finally:
        print("\nShutting down toolkit...")
        shutdown_toolkit()

    return 0


if __name__ == "__main__":
    exit(main())
