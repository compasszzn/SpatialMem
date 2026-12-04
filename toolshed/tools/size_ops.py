# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
Extract physical size triples from QwenVL ``detect_all_3dbbox`` parsed output.

``bbox_3d`` layout: ``[x_c, y_c, z_c, x_s, y_s, z_s, roll, pitch, yaw]``.
Entries ``x_s, y_s, z_s`` (indices 3–5) are exported as width, height, length
(in the same units as the VLM / upstream pipeline).
"""

from __future__ import annotations

import ast
import json
import logging
from typing import Any, Dict, List

from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult

logger = logging.getLogger(__name__)


class SizeOpsTool(BaseTool):
    """Utilities for exporting size information from 3D bbox JSON."""

    def __init__(
        self,
        no_output_image: bool = False,
        no_output_vars: bool = False,
        exclude_methods: list[str] | None = None,
        exclude_behavior: str = "warn",
    ) -> None:
        super().__init__(
            no_output_image=no_output_image,
            no_output_vars=no_output_vars,
            exclude_methods=exclude_methods,
            exclude_behavior=exclude_behavior,
        )

    def get_name(self) -> str:
        return "size_ops"

    @staticmethod
    def _resolve_bbox_3d_results(bbox_3d_results: Any) -> list:
        try:
            import ray  # type: ignore

            if isinstance(bbox_3d_results, ray.ObjectRef):
                bbox_3d_results = ray.get(bbox_3d_results)
        except ImportError:
            pass

        if isinstance(bbox_3d_results, str):
            s = bbox_3d_results.strip()
            try:
                bbox_3d_results = json.loads(s)
            except json.JSONDecodeError:
                bbox_3d_results = ast.literal_eval(s)

        if not isinstance(bbox_3d_results, list):
            raise ValueError(
                "bbox_3d_results must be a list of dicts (e.g. qwenvl parsed output), "
                f"got {type(bbox_3d_results).__name__}"
            )
        return bbox_3d_results

    @staticmethod
    def _sizes_one(item: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(item, dict) or "bbox_3d" not in item:
            raise ValueError(f"Each entry must be a dict with 'bbox_3d', got {item!r}")
        b = item["bbox_3d"]
        if not isinstance(b, (list, tuple)) or len(b) < 6:
            raise ValueError(f"bbox_3d must have at least 6 numbers, got {b!r}")
        w, h, L = float(b[3]), float(b[4]), float(b[5])
        label = item.get("label", "")
        return {
            "label": label,
            "width": w,
            "height": h,
            "length": L,
            "sizes_xyz": [w, h, L],
        }

    @tool_method
    def export_3dbbox_sizes(self, bbox_3d_results: Any) -> ToolResult[List[Dict[str, Any]]]:
        """Export width, height, length from each ``bbox_3d`` (QwenVL list format).

        Expects the parsed list from qwenvl (e.g. ``value['bbox_3d_results']`` or
        ``$qwenvl_{obj}_3d_bboxes``). For each object, ``bbox_3d[3:6]`` are taken as
        width, height, length (``x_s, y_s, z_s`` after center xyz).

        [[if:text]]Text output: Tabular summary of label and W×H×L per object.[[/if:text]]
        [[if:vars]]Stored variables: $object_sizes — list of dicts with label, width, height, length, sizes_xyz.[[/if:vars]]

        Args:
            bbox_3d_results: List like ``[{\"bbox_3d\": [xc,yc,zc,w,h,L,...], \"label\": \"car\"}, ...]``.

        Returns:
            List of dicts: ``label``, ``width``, ``height``, ``length``, ``sizes_xyz``.
        """
        try:
            raw = self._resolve_bbox_3d_results(bbox_3d_results)
            out: List[Dict[str, Any]] = []
            for i, entry in enumerate(raw):
                try:
                    out.append(self._sizes_one(entry))
                except ValueError as exc:
                    raise ValueError(f"Entry {i}: {exc}") from exc

            lines = [
                f"  - {row['label']!r}: width={row['width']:.4f}, height={row['height']:.4f}, length={row['length']:.4f}"
                for row in out
            ]
            text = f"Exported {len(out)} size record(s) (W×H×L from bbox_3d[3:6]):\n" + "\n".join(lines)
            variables = {} if self.no_output_vars else {"object_sizes": out}
            if not self.no_output_vars:
                text += "\nUse $object_sizes for the structured list."

            return ToolResult(out, text=text, variables=variables)
        except Exception as exc:
            logger.error("export_3dbbox_sizes failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)
