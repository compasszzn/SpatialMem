# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software without an express license agreement
# from NVIDIA CORPORATION is strictly prohibited.

"""
QwenVL tool backed by Qwen2-VL / Qwen3-VL for object detection.

Main APIs:
1. detect_points(image, obj_name, num_points): Task-specific *obj_name*; agent chooses *num_points*; JSON on 0–1000 grid.
2. detect_2d_bbox(image, obj_name): All 2D boxes [x1,y1,x2,y2].
3. detect_3d_bbox(image, obj_name): All-instance 3D OBB; per-instance ``obb_size`` from ``bbox_3d`` (no intrinsics; no overlay image).
4. general_query(image, query): Free-form VQA.

For detection APIs (points and 2D/3D bboxes), *obj_name* should match the *concrete* wording from the
task—e.g. ``right chair`` or ``orange bottle``—not a bare category like ``chair`` or ``bottle`` when the
question disambiguates which instance to localize.

Point detection: model should return JSON ``[{"point": [x, y], ...}, ...]`` with **0–1000**
integer coordinates (normalized to [0,1] by dividing by 1000).

3D format: each item is ``{"bbox_3d": [x_c, y_c, z_c, x_s, y_s, z_s, roll, pitch, yaw], "label": "..."}``.
``obb_size`` (per box) is ``[width, height, length]`` from indices 3–5:
``width=min(b[3],b[5])``, ``height=b[4]``, ``length=max(b[3],b[5])`` (same rule as ``bounding_box`` on ``extent``).
Stored variables match ``bounding_box`` keys (no raw parsed dict): per instance ``i``,
``$qwenvl_{obj}_obb_width_m_i``, ``_obb_height_m_i``, ``_obb_length_m_i``, ``_obb_size_i``.
Responses are parsed with ``parse_bbox_3d_from_text``.

The image argument can be a PIL.Image.Image or numpy array.

NOTE: Requires the transformers package and GPU when configured via tool_configs.
"""

from __future__ import annotations
import ast
import cv2
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult
from PIL import Image, ImageDraw
import math
from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore
import torch  # type: ignore
logger = logging.getLogger(__name__)
import random
BoundingBox = Tuple[int, int, int, int]
Point = Tuple[float, float]


def reorder_bbox_3d_for_convert(bbox_3d: List[float]) -> List[float]:
    """Map VLM JSON ``[..., roll, pitch, yaw]`` to ``convert_3dbbox`` ``[..., pitch, yaw, roll]``."""
    if len(bbox_3d) != 9:
        return list(bbox_3d)
    xc, yc, zc, sx, sy, sz, roll, pitch, yaw = (float(x) for x in bbox_3d)
    return [xc, yc, zc, sx, sy, sz, pitch, yaw, roll]


def intrinsics_to_cam_params(intrinsics: Any, width: int, height: int) -> Dict[str, float]:
    """Build ``cam_params`` ``fx, fy, cx, cy`` from 3×3 K (e.g. MoGe ``intrinsics``).

    If ``fx, fy`` look normalized (magnitude ``< 10``), scale to pixel units like ``estimate_depth``.
    """
    K = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    fx *= width
    fy *= height
    cx *= width
    cy *= height
    return {"fx": fx, "fy": fy, "cx": cx, "cy": cy}

def convert_3dbbox(point, cam_params):
    """Convert 3D bounding box to 2D image coordinates"""
    x, y, z, x_size, y_size, z_size, pitch, yaw, roll = point
    hx, hy, hz = x_size / 2, y_size / 2, z_size / 2
    local_corners = [
        [ hx,  hy,  hz],
        [ hx,  hy, -hz],
        [ hx, -hy,  hz],
        [ hx, -hy, -hz],
        [-hx,  hy,  hz],
        [-hx,  hy, -hz],
        [-hx, -hy,  hz],
        [-hx, -hy, -hz]
    ]

    def rotate_xyz(_point, _pitch, _yaw, _roll):
        x0, y0, z0 = _point
        x1 = x0
        y1 = y0 * math.cos(_pitch) - z0 * math.sin(_pitch)
        z1 = y0 * math.sin(_pitch) + z0 * math.cos(_pitch)

        x2 = x1 * math.cos(_yaw) + z1 * math.sin(_yaw)
        y2 = y1
        z2 = -x1 * math.sin(_yaw) + z1 * math.cos(_yaw)

        x3 = x2 * math.cos(_roll) - y2 * math.sin(_roll)
        y3 = x2 * math.sin(_roll) + y2 * math.cos(_roll)
        z3 = z2

        return [x3, y3, z3]
    
    img_corners = []
    for corner in local_corners:
        rotated = rotate_xyz(corner, np.deg2rad(pitch), np.deg2rad(yaw), np.deg2rad(roll))
        X, Y, Z = rotated[0] + x, rotated[1] + y, rotated[2] + z
        if Z > 0:
            x_2d = cam_params['fx'] * (X / Z) + cam_params['cx']
            y_2d = cam_params['fy'] * (Y / Z) + cam_params['cy']
            img_corners.append([x_2d, y_2d])

    return img_corners

def draw_3dbboxes(image, cam_params, bbox_3d_list, color=None):
    """Draw multiple 3D bounding boxes on the same image; returns RGB ``PIL.Image.Image``."""
    # Read image
    if isinstance(image, Image.Image):
        annotated_image = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    # annotated_image = cv2.imread(image_path)
    # if annotated_image is None:
    #     print(f"Error reading image: {image_path}")
    #     return None

    edges = [
        [0,1], [2,3], [4,5], [6,7],
        [0,2], [1,3], [4,6], [5,7],
        [0,4], [1,5], [2,6], [3,7]
    ]
    
    # Draw 3D box for each bbox
    for bbox_data in bbox_3d_list:
        # Extract bbox_3d from the dictionary
        if isinstance(bbox_data, dict) and 'bbox_3d' in bbox_data:
            bbox_3d = bbox_data['bbox_3d']
        else:
            bbox_3d = bbox_data
        
        # Convert angles multiplied by 180 to degrees
        bbox_3d = list(bbox_3d)  # Convert to list for modification
        bbox_3d[-3:] = [_x * 180 for _x in bbox_3d[-3:]]
        bbox_2d = convert_3dbbox(bbox_3d, cam_params)

        if len(bbox_2d) >= 8:
            # Generate random color for each box
            box_color = [random.randint(0, 255) for _ in range(3)]
            for start, end in edges:
                try:
                    pt1 = tuple([int(_pt) for _pt in bbox_2d[start]])
                    pt2 = tuple([int(_pt) for _pt in bbox_2d[end]])
                    cv2.line(annotated_image, pt1, pt2, box_color, 2)
                except:
                    continue

    annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(annotated_image_rgb)

def _bbox_centers(bboxes: List[List[int]]) -> List[Tuple[int, int]]:
    """Get center (x, y) for each bbox [x1, y1, x2, y2]."""
    return [((b[0] + b[2]) // 2, (b[1] + b[3]) // 2) for b in bboxes]

def parse_bbox_3d_from_text(text: str) -> list:
    """
    Parse 3D bounding box information from assistant response.
    
    Args:
        text: Assistant response text containing JSON with bbox_3d information
        
    Returns:
        List of dictionaries containing bbox_3d data
    """
    try:
        # Find JSON content
        if "```json" in text:
            start_idx = text.find("```json")
            end_idx = text.find("```", start_idx + 7)
            if end_idx != -1:
                json_str = text[start_idx + 7:end_idx].strip()
            else:
                json_str = text[start_idx + 7:].strip()
        else:
            # Find first [ and last ]
            start_idx = text.find('[')
            end_idx = text.rfind(']')
            if start_idx != -1 and end_idx != -1:
                json_str = text[start_idx:end_idx + 1]
            else:
                return []
        
        # Parse JSON
        bbox_data = json.loads(json_str)
        
        # Normalize to list format
        if isinstance(bbox_data, list):
            return bbox_data
        elif isinstance(bbox_data, dict):
            return [bbox_data]
        else:
            return []
            
    except (json.JSONDecodeError, IndexError, KeyError):
        return []


class QwenVLTool(BaseTool):
    """Vision-Language tool using Qwen2-VL / Qwen3-VL for pointing and bounding box detection."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
        max_new_tokens: int = 512,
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
        self._model_name = model_name
        self._max_new_tokens = max_new_tokens
        logger.info("Loading Qwen-VL model %s …", model_name)
        self._processor = AutoProcessor.from_pretrained(model_name)
        self._model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
        )
        logger.info("Qwen-VL model loaded successfully")

    def get_name(self) -> str:
        return "qwenvl"

    @staticmethod
    def _safe_obj_var_suffix(obj_name: str) -> str:
        """Sanitize *obj_name* for use inside tool-prefixed variable names."""
        s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(obj_name).strip())
        s = re.sub(r"_+", "_", s).strip("_")
        return s or "object"

    def _variables_multi(
        self,
        *,
        safe_var_name: str,
        items: list,
    ) -> Dict[str, Any]:
        """Only indexed keys: ``{safe_var_name}_1``, ``{safe_var_name}_2``, … (no aggregate list key)."""
        if self.no_output_vars or not items:
            return {}
        return {f"{safe_var_name}_{i}": it for i, it in enumerate(items, start=1)}

    # ------------------------------------------------------------------
    # Point detection (model infers points directly, like vlm.py)
    # ------------------------------------------------------------------

    def _detection_point_result(
        self,
        img: Image.Image,
        points: List[Point],
        obj_name: str,
    ) -> ToolResult[List[Point]]:
        points_str = str(points)
        num_detected = len(points)
        overlay_image = None
        if points and not self.no_output_image:
            w, h = img.size
            pixel_points = [(int(x * w), int(y * h)) for x, y in points]
            overlay_image = self._create_point_overlay(img, pixel_points, obj_name)
        suffix = self._safe_obj_var_suffix(obj_name)
        safe_var_name = f"{self.get_name()}_{suffix}_detections"
        variables = self._variables_multi(safe_var_name=safe_var_name, items=list(points))
        text = f"Detected {num_detected} instance(s) of '{obj_name}': {points_str}"
        if points and not self.no_output_vars:
            names = ", ".join(f"${safe_var_name}_{i}" for i in range(1, num_detected + 1))
            text += f" Variables: {names}."
        return ToolResult(points, text=text, image=overlay_image, variables=variables)

    @tool_method
    def detect_points(
        self,
        image: Any,
        obj_name: str,
        num_points: Optional[int] = None,
    ) -> ToolResult[List[Point]]:
        """Locate *obj_name*; vision model returns a JSON point array (0–1000 grid → normalized).

        **obj_name** should match the *concrete* object wording from the task (modifiers included): if the
        question refers to “the right chair” or “the orange bottle”, pass ``right chair`` or
        ``orange bottle``—not a generic noun like ``chair`` or ``bottle`` alone, which can pick the wrong
        instance.

        ``num_points`` should be chosen by the **tool-calling LLM / agent** from the task (e.g. how many
        objects to locate). It is passed into the VLM prompt and caps the list **after** parsing:
        ``None`` means no cap (all returned points kept); a positive integer means “at most this many”.

        [[if:text]]Text output: (x, y) pairs in normalized [0, 1], up to *num_points* if set.[[/if:text]]
        [[if:image]]Visual output: Overlay with each returned point marked.[[/if:image]]
        [[if:vars]]Stored variables: $qwenvl_{obj_name}_detections_1, $..._2, … (one per kept point).[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            obj_name: Phrase for the *specific* target as in the prompt (e.g. ``right chair``, ``orange bottle``), not a broad category if the text disambiguates.
            num_points: Agent-selected maximum number of points, or ``None`` for no limit.

        Returns:
            list: Normalized ``(x, y)`` pairs (value payload); ``ToolResult`` also carries summary text, optional overlay image, and per-point variables.
        """
        img = self._resolve_image(image)
        response_text = self._run_qwen_point(img, obj_name, num_points=num_points)
        points = self._parse_qwen_points(response_text)
        print("points", points)
        print("num_points", num_points)
        if num_points is not None and num_points > 0:
            points = points[:num_points]
        return self._detection_point_result(img, points, obj_name)

    # @tool_method
    # def detect_all(self, image: Any, obj_name: str) -> ToolResult[List[Point]]:
    #     """Same as ``detect_points(..., num_points=None)``: no cap on how many points.

    #     [[if:text]]Text output: (x, y) list in normalized [0, 1] (all instances the VLM lists).[[/if:text]]
    #     [[if:image]]Visual output: Overlay with each returned point marked.[[/if:image]]
    #     [[if:vars]]Stored variables: $qwenvl_{obj_name}_detections_1, $..._2, … (one per returned point).[[/if:vars]]
    #     """
    #     return self.detect_points(image, obj_name, num_points=None)

    # ------------------------------------------------------------------
    # Bounding box detection
    # ------------------------------------------------------------------

    def _detection_bbox_result(
        self,
        img: Image.Image,
        bboxes: List[BoundingBox],
        obj_name: str,
    ) -> ToolResult[List[BoundingBox]]:
        bboxes_list = [[int(x) for x in b] for b in bboxes]
        num_detected = len(bboxes)
        overlay_image = None
        if bboxes and not self.no_output_image:
            overlay_image = self._create_bbox_overlay(img, bboxes_list, obj_name)
        suffix = self._safe_obj_var_suffix(obj_name)
        safe_var_name = f"{self.get_name()}_{suffix}_bboxes"
        variables = self._variables_multi(safe_var_name=safe_var_name, items=bboxes_list)
        text = f"Detected {num_detected} bounding box(es) for '{obj_name}': {bboxes_list}"
        if bboxes and not self.no_output_vars:
            names = ", ".join(f"${safe_var_name}_{i}" for i in range(1, num_detected + 1))
            text += f" Variables: {names}."
        return ToolResult(bboxes_list, text=text, image=overlay_image, variables=variables)

    @staticmethod
    def _bbox3d_obb_sizes(parsed: list) -> List[List[float]]:
        """Per detection: ``obb_size`` as ``[width, height, length]`` from ``bbox_3d[3:6]``.

        - ``height`` = ``bbox_3d[4]``
        - ``length`` = ``max(bbox_3d[3], bbox_3d[5])``
        - ``width`` = ``min(bbox_3d[3], bbox_3d[5])``
        """
        out: List[List[float]] = []
        for item in parsed:
            if isinstance(item, dict) and "bbox_3d" in item:
                b = item["bbox_3d"]
            else:
                b = item
            b = list(b) if b is not None else []
            if len(b) >= 6:
                s3, s4, s5 = float(b[3]), float(b[4]), float(b[5])
                w = min(s3, s5)
                h = s4
                l_ = max(s3, s5)
                out.append([w, h, l_])
            else:
                out.append([])
        return out

    @staticmethod
    def _bbox3d_centers(parsed: list) -> List[List[float]]:
        """Per detection: ``obb_center_3d`` as ``[x, y, z]`` from ``bbox_3d[0:3]``."""
        out: List[List[float]] = []
        for item in parsed:
            if isinstance(item, dict) and "bbox_3d" in item:
                b = item["bbox_3d"]
            else:
                b = item
            b = list(b) if b is not None else []
            if len(b) >= 3:
                out.append([float(b[0]), float(b[1]), float(b[2])])
            else:
                out.append([])
        return out

    def _variables_3dbbox_obb_aligned(
        self,
        var_base: str,
        obb_sizes: List[List[float]],
        centers: List[List[float]],
    ) -> Dict[str, Any]:
        """Same keys as ``bounding_box.compute_bbox`` (``obb_*``), plus instance index and ``qwenvl_{obj}_`` prefix."""
        if self.no_output_vars:
            return {}
        out: Dict[str, Any] = {}
        for i, (sz, ctr) in enumerate(zip(obb_sizes, centers), start=1):
            if len(sz) >= 3:
                w, h, l_ = float(sz[0]), float(sz[1]), float(sz[2])
                out[f"{var_base}_obb_width_m_{i}"] = w
                out[f"{var_base}_obb_height_m_{i}"] = h
                out[f"{var_base}_obb_length_m_{i}"] = l_
                out[f"{var_base}_obb_size_{i}"] = [w, h, l_]
            if len(ctr) >= 3:
                out[f"{var_base}_obb_center_3d_{i}"] = ctr
        return out

    def _detection_3dbbox_result(
        self,
        img: Image.Image,
        raw_text: str,
        parsed: list,
        obj_name: str,
    ) -> ToolResult[Dict[str, Any]]:
        """Build ToolResult for 3D bbox JSON (parse via ``parse_bbox_3d_from_text``). No overlay image."""
        suffix = self._safe_obj_var_suffix(obj_name)
        var_base = f"{self.get_name()}_{suffix}"
        obb_sizes = self._bbox3d_obb_sizes(parsed)
        centers = self._bbox3d_centers(parsed)
        value: Dict[str, Any] = {
            "bbox_3d_results": parsed,
            "raw_response": raw_text,
            "obb_size": obb_sizes,
            "obb_center_3d": centers,
        }
        n = len(parsed)
        text = (
            f"{n} 3D bbox entr(y/ies) for '{obj_name}' (VLM-estimated; units/frame are model-dependent). "
            f"Parsed: {parsed}"
        )
        if n > 0:
            text += (
                " obb_size per box [width, height, length] from bbox_3d[3:6]: "
                "width=min([3],[5]), height=[4], length=max([3],[5]). "
                f"{obb_sizes}. "
                f"obb_center_3d per box [x, y, z] from bbox_3d[0:3]: {centers}."
            )
        if len(raw_text) > 800:
            text += f"\nRaw response (truncated): {raw_text[:800]}..."
        else:
            text += f"\nRaw response: {raw_text}"

        variables = self._variables_3dbbox_obb_aligned(var_base, obb_sizes, centers)
        if not self.no_output_vars and n > 0:
            parts: List[str] = []
            for i in range(1, n + 1):
                if len(obb_sizes[i - 1]) < 3:
                    continue
                parts.append(
                    f"${var_base}_obb_width_m_{i}, ${var_base}_obb_height_m_{i}, "
                    f"${var_base}_obb_length_m_{i}, ${var_base}_obb_size_{i}, "
                    f"${var_base}_obb_center_3d_{i}"
                )
            if parts:
                text += " Variables (same schema as bounding_box.compute_bbox, per instance): " + "; ".join(parts) + "."
        return ToolResult(value, text=text, image=None, variables=variables)

    # @tool_method
    # def detect_one_2d_bbox(self, image: Any, obj_name: str) -> ToolResult[List[BoundingBox]]:
    #     """Detect *one* instance of *obj_name*, return one 2D bounding box [x1, y1, x2, y2].

    #     **obj_name** should match the *concrete* object wording from the task (modifiers included): if the
    #     question refers to “the right chair” or “the orange bottle”, pass ``right chair`` or
    #     ``orange bottle``—not a generic noun like ``chair`` or ``bottle`` alone, which can pick the wrong
    #     instance.

    #     [[if:text]]Text output: Single bbox in pixel coordinates.[[/if:text]]
    #     [[if:image]]Visual output: Overlay with bounding box drawn.[[/if:image]]
    #     [[if:vars]]Stored variables: $qwenvl_{obj_name}_bboxes_1.[[/if:vars]]
    #     """
    #     img = self._resolve_image(image)
    #     bboxes = self._run_qwen_bbox(img, obj_name, one_only=True)
    #     return self._detection_bbox_result(img, bboxes, obj_name)

    @tool_method
    def detect_2d_bbox(self, image: Any, obj_name: str) -> ToolResult[List[BoundingBox]]:
        """Detect *all* instances of *obj_name*, return 2D bounding boxes [x1, y1, x2, y2].

        **obj_name** should match the *concrete* object wording from the task (modifiers included): if the
        question refers to “the right chair” or “the orange bottle”, pass ``right chair`` or
        ``orange bottle``—not a generic noun like ``chair`` or ``bottle`` alone, which can pick the wrong
        instance.

        [[if:text]]Text output: List of bboxes in pixel coordinates.[[/if:text]]
        [[if:image]]Visual output: Overlay with all bounding boxes drawn.[[/if:image]]
        [[if:vars]]Stored variables: $qwenvl_{obj_name}_bboxes_1, $..._2, … (one variable per box).[[/if:vars]]
        """
        img = self._resolve_image(image)
        bboxes = self._run_qwen_bbox(img, obj_name, one_only=False)
        return self._detection_bbox_result(img, bboxes, obj_name)

    # @tool_method
    # def detect_one_3d_bbox(
    #     self,
    #     image: Any,
    #     obj_name: str,
    #     intrinsics: Any,
    # ) -> ToolResult[Dict[str, Any]]:
    #     """Detect *one* instance of *obj_name*; return 3D bbox as JSON (VLM-estimated).

    #     **obj_name** should match the *concrete* object wording from the task (modifiers included): if the
    #     question refers to “the right chair” or “the orange bottle”, pass ``right chair`` or
    #     ``orange bottle``—not a generic noun like ``chair`` or ``bottle`` alone, which can pick the wrong
    #     instance.

    #     Expected JSON object: ``[{"bbox_3d":[x_c,y_c,z_c,x_s,y_s,z_s,roll,pitch,yaw],"label":"..."}]``.
    #     Results are parsed with ``parse_bbox_3d_from_text``.
    #     If the model returns multiple entries, only the first is kept.

    #     ``intrinsics`` (3×3, e.g. from MoGe) is required to project boxes onto the image via ``draw_3dbboxes``
    #     (same convention as ``intrinsics_to_cam_params`` / OpenCV ``K``).

    #     [[if:text]]Text output: Parsed 3D bbox list and raw model JSON.[[/if:text]]
    #     [[if:image]]Visual output: Image with projected 3D wireframes (uses ``intrinsics``).[[/if:image]]
    #     [[if:vars]]Stored variables: $qwenvl_{obj_name}_3d_bboxes_1.[[/if:vars]]
    #     """
    #     img = self._resolve_image(image)
    #     raw_text, parsed = self._run_qwen_bbox_3d(img, obj_name, one_only=True)
    #     if len(parsed) > 1:
    #         parsed = parsed[:1]
    #     return self._detection_3dbbox_result(img, raw_text, parsed, obj_name)

    @tool_method
    def detect_3d_bbox(
        self,
        image: Any,
        obj_name: str,
    ) -> ToolResult[Dict[str, Any]]:
        """Detect *all* instances of *obj_name*; **primary output is per-instance object size** (OBB dimensions).

        **obj_name** should match the *concrete* object wording from the task (modifiers included): if the
        question refers to “the right chair” or “the orange bottle”, pass ``right chair`` or
        ``orange bottle``—not a generic noun like ``chair`` or ``bottle`` alone, which can pick the wrong
        instance.

        [[if:text]]Text output: Per-instance ``obb_size`` and variable names; may also echo parsed boxes and raw model text for debugging.[[/if:text]]
        [[if:vars]]Stored variables:
            - $qwenvl_{obj_name}_obb_width_m_i, $qwenvl_{obj_name}_obb_height_m_i, $qwenvl_{obj_name}_obb_length_m_i (meters, instance index ``i``; same semantics as ``bounding_box``)
            - $qwenvl_{obj_name}_obb_size_i: ``[width, height, length]`` in meters (from VLM ``bbox_3d[3:6]``, see module doc)
            - $qwenvl_{obj_name}_obb_center_3d_i: ``[x, y, z]`` OBB center in meters (from VLM ``bbox_3d[0:3]``)
            - No $obb_corners_3d, $extent, $edges, or raw parsed dict.[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            obj_name: Phrase for the *specific* target as in the prompt (modifiers included when the task disambiguates).

        Returns:
            dict: ``obb_size`` (list of ``[width, height, length]`` per instance), optional ``bbox_3d_results`` and ``raw_response`` for debugging; ``ToolResult`` carries summary text and ``*_obb_*`` variables (no overlay image).
        """
        img = self._resolve_image(image)
        raw_text, parsed = self._run_qwen_bbox_3d(img, obj_name, one_only=False)
        return self._detection_3dbbox_result(img, raw_text, parsed, obj_name)

    @tool_method
    def general_query(self, image: Any, query: str) -> ToolResult[str]:
        """Free-form question answering on *image*.

        [[if:text]]Text output: The answer to the natural-language question about the image.[[/if:text]]

        Args:
            image: RGB image (PIL or numpy).
            query: Natural-language question about the image.

        Returns:
            str: Answer string (value payload); ``ToolResult`` text mirrors the same string.
        """
        img = self._resolve_image(image)
        answer_text = self._run_qwen_general(img, query)
        return ToolResult(
            answer_text,
            text=answer_text,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_image(image: Any) -> Image.Image:
        if not isinstance(image, Image.Image):
            try:
                image = Image.fromarray(image)  # type: ignore[arg-type]
            except Exception:
                raise TypeError(
                    "Unsupported image type for QwenVLTool; expected PIL.Image or numpy array."
                )
        return image

    @staticmethod
    def _extract_bboxes(text: str) -> List[List[float]]:
        """Extract bbox lists from Qwen model output."""
        bboxes: List[List[float]] = []
        s = text.strip()

        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and "bbox_2d" in obj:
                vals = obj["bbox_2d"]
                if isinstance(vals, list) and len(vals) == 4:
                    bboxes.append([float(v) for v in vals])
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict) and "bbox_2d" in item:
                        vals = item["bbox_2d"]
                        if isinstance(vals, list) and len(vals) == 4:
                            bboxes.append([float(v) for v in vals])
                    elif isinstance(item, list) and len(item) == 4:
                        bboxes.append([float(v) for v in item])
        except Exception:
            pass

        if not bboxes:
            for m in re.findall(r"bbox_2d\"?\s*:\s*\[([^\]]+)\]", s):
                nums = re.findall(r"-?\d+\.?\d*", m)
                if len(nums) >= 4:
                    bboxes.append(
                        [float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3])]
                    )

        if not bboxes:
            for m in re.findall(
                r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]",
                s,
            ):
                bboxes.append([float(m[0]), float(m[1]), float(m[2]), float(m[3])])

        return bboxes

    @staticmethod
    def _normalize_bbox_to_pixels(bbox: List[float], width: int, height: int) -> List[int]:
        """Convert Qwen [0,1000] normalized coords to pixel coords."""
        x1, y1, x2, y2 = bbox
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1000:
            x1 = x1 / 1000.0 * width
            x2 = x2 / 1000.0 * width
            y1 = y1 / 1000.0 * height
            y2 = y2 / 1000.0 * height
        return [int(x1), int(y1), int(x2), int(y2)]

    def _run_qwen_bbox(
        self,
        image: Image.Image,
        object_prompt: str,
        one_only: bool = False,
    ) -> List[BoundingBox]:
        """Run Qwen-VL to get bounding boxes for object_prompt."""
        image = image.convert("RGB")
        width, height = image.size

        prompt = (
            f"Locate every instance of '{object_prompt}' in the image. "
            "For each instance, return the bounding box in JSON format: "
            '{"bbox_2d": [x1, y1, x2, y2]}. '
            "Use coordinates in [0, 1000] range (normalized). "
        )
        if one_only:
            prompt += "Return only ONE bounding box for the first instance. "
        else:
            prompt += (
                "If there are multiple instances, return a JSON array of objects, "
                'e.g. [{"bbox_2d": [x1,y1,x2,y2]}, {"bbox_2d": [x1,y1,x2,y2]}].'
            )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        pred_text = output_text[0] if output_text else ""

        raw_bboxes = self._extract_bboxes(pred_text)
        bboxes = [
            tuple(self._normalize_bbox_to_pixels(b, width, height))  # type: ignore[arg-type]
            for b in raw_bboxes
        ]

        if one_only and bboxes:
            bboxes = [bboxes[0]]
        return bboxes

    def _run_qwen_bbox_3d(
        self,
        image: Image.Image,
        object_prompt: str,
        one_only: bool = False,
    ) -> tuple[str, list]:
        """Run Qwen-VL with 3D bbox JSON prompt; return (raw_text, parse_bbox_3d_from_text(...))."""
        image = image.convert("RGB")
        json_obj_fmt = (
            '[{"bbox_3d":[x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw],'
            '"label":"category"}]'
        )
        json_array_fmt = (
            '[{"bbox_3d":[x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw],'
            '"label":"instance_1"},'
            '{"bbox_3d":[x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw],'
            '"label":"instance_2"}]'
        )
        if one_only:
            prompt = (
                f'Find the "{object_prompt}" in this image. Provide its 3D bounding box. '
                f"The output format required is JSON: {json_obj_fmt}. "
                "Return only valid JSON with no markdown fences or extra text."
            )
        else:
            prompt = (
                f'Find all instances of "{object_prompt}" in this image. For each, provide its 3D bounding box. '
                f"The output format required is JSON: {json_array_fmt}. "
                "Return only valid JSON with no markdown fences or extra text."
            )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        pred_text = output_text[0] if output_text else ""
        parsed = parse_bbox_3d_from_text(pred_text)
        return pred_text, parsed

    def _run_qwen_point(
        self,
        image: Image.Image,
        object_prompt: str,
        num_points: Optional[int] = None,
    ) -> str:
        """Ask Qwen-VL for point(s). JSON array, 0–1000 int coords; *num_points* guides max instances."""
        image = image.convert("RGB")

        if num_points is not None and num_points > 0:
            limit = (
                f"Find **at most {num_points}** instance(s) of \"{object_prompt}\" in this image "
                f"(if fewer exist, return only those; if none, use []). "
            )
        else:
            limit = (
                f"Find every instance of \"{object_prompt}\" in this image. "
            )
        prompt = (
            limit
            + f"For each instance output one object with \"point\": [x, y] where x and y are integers from "
            f"0 to 1000 (image normalized grid). Return **only** a JSON array, e.g. "
            f"[{{\"point\": [412, 382], \"label\": \"{object_prompt}\"}}, ...]. "
            f"If there is a single instance, still use a one-element array. If none, use []."
        )


        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text[0] if output_text else ""

    def _run_qwen_general(self, image: Image.Image, query: str) -> str:
        """Run Qwen-VL with arbitrary question. Returns raw text answer."""
        image = image.convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": query},
                ],
            }
        ]

        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text[0].strip() if output_text else ""

    @staticmethod
    def _parse_qwen_points(text: str) -> List[Point]:
        """Parse Qwen point output: JSON only. Coordinates are **0–1000** integers → divide by 1000.

        Expected shapes (after ``json.loads``):

        - ``[{"point": [x, y], ...}, ...]``
        - or a single ``{"point": [x, y], ...}``.

        A fenced `` ```json ... ``` `` block or a ``[...]`` substring is tried if the full
        string is not valid JSON.
        """
        text = text.strip()
        candidates: list[str] = []
        seen: set[str] = set()

        def _add(s: str) -> None:
            s = (s or "").strip()
            if s and s not in seen:
                seen.add(s)
                candidates.append(s)

        fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if fence:
            _add(fence.group(1))
        lb, rb = text.find("["), text.rfind("]")
        if lb != -1 and rb != -1 and rb > lb:
            _add(text[lb : rb + 1])
        _add(text)

        def _xy_to_norm(x: Any, y: Any) -> Point:
            return (
                max(0.0, min(1.0, float(x) / 1000.0)),
                max(0.0, min(1.0, float(y) / 1000.0)),
            )

        for s in candidates:
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            out: List[Point] = []
            if isinstance(obj, list):
                for item in obj:
                    if not isinstance(item, dict) or "point" not in item:
                        continue
                    p = item["point"]
                    if isinstance(p, (list, tuple)) and len(p) >= 2:
                        out.append(_xy_to_norm(p[0], p[1]))
            elif isinstance(obj, dict) and "point" in obj:
                p = obj["point"]
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    out.append(_xy_to_norm(p[0], p[1]))
            if out:
                return out
        return []

    @staticmethod
    def _create_point_overlay(
        image: Image.Image,
        points: List[Tuple[int, int]],
        label: str = "",
        point_color: Tuple[int, int, int] = (255, 0, 0),
        point_radius_pct: float = 0.01,
    ) -> Image.Image:
        """Create overlay with point markers."""
        point_radius = max(3, int(image.width * point_radius_pct))
        overlay = image.convert("RGBA")
        draw = ImageDraw.Draw(overlay)
        point_outline_width = max(1, int(point_radius * 0.33))
        for x, y in points:
            draw.ellipse(
                [x - point_radius, y - point_radius, x + point_radius, y + point_radius],
                fill=point_color,
                outline=(255, 255, 255),
                width=point_outline_width,
            )
        return overlay.convert("RGB")

    @staticmethod
    def _create_bbox_overlay(
        image: Image.Image,
        bboxes: List[List[int]],
        label: str = "",
        bbox_color: Tuple[int, int, int] = (255, 0, 0),
        line_width: int = 3,
    ) -> Image.Image:
        """Create overlay with bounding box rectangles drawn."""
        overlay = image.convert("RGBA")
        draw = ImageDraw.Draw(overlay)
        for bbox in bboxes:
            if len(bbox) >= 4:
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                draw.rectangle(
                    [x1, y1, x2, y2],
                    outline=bbox_color,
                    width=line_width,
                )
        return overlay.convert("RGB")
