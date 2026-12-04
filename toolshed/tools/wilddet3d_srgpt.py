# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software without an express license agreement
# from NVIDIA CORPORATION is strictly prohibited.

"""
WildDet3D (``repo/WildDet3D/docs/INFERENCE.md``). ``preprocess(image, intrinsics=None)`` then ``model(...)``.

Model outputs (per batch item; ``value`` is image 0, tensors → nested Python lists):

- ``boxes``: ``list[Tensor[N, 4]]`` → ``N×4`` pixel **xyxy** in original image space
- ``boxes3d``: ``list[Tensor[N, 10]]`` → ``(c_x,c_y,c_z,W,L,H,q_w,q_x,q_y,q_z)``, metres, camera frame
  (index 0–2=center [cx,cy,cz]; index 3=W, 4=L are two horizontal dims; index 5=H is vertical height per coder_3d.py)
  obb_size rule: ``width=min(W,L)``, ``height=H``, ``length=max(W,L)``; obb_center_3d=[cx,cy,cz]
- ``scores``: ``list[Tensor[N]]`` combined confidence
- ``scores_2d`` / ``scores_3d``: ``list[Tensor[N]]``
- ``class_ids``: ``list[Tensor[N]]`` (indices into ``input_texts``, or prompt order for box/point)
- ``depth_maps``: ``list[Tensor[1,H,W]]`` or ``None`` → metric depth (m), or omitted in ``value`` if missing
"""

from __future__ import annotations

import ast
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WILDET_REPO = _REPO_ROOT / "third_party" / "WildDet3D"


def _parse_json_like(s: str) -> Any:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return ast.literal_eval(s)


def _pack_batch0(
    boxes: List[Any],
    boxes3d: List[Any],
    scores: List[Any],
    scores_2d: Optional[List[Any]],
    scores_3d: Optional[List[Any]],
    class_ids: List[Any],
    depth_maps: Any,
) -> Dict[str, Any]:
    def m(t: Any) -> List:
        return [] if t is None or t.numel() == 0 else t.detach().cpu().tolist()

    def v(t: Any) -> List[float]:
        return [] if t is None or t.numel() == 0 else t.detach().cpu().flatten().tolist()

    s2 = scores_2d[0] if scores_2d else None
    s3 = scores_3d[0] if scores_3d else None
    dm = None
    if depth_maps and depth_maps[0] is not None:
        dm = depth_maps[0].detach().cpu().tolist()

    return {
        "boxes": m(boxes[0]),
        "boxes3d": m(boxes3d[0]),
        "scores": v(scores[0]),
        "scores_2d": v(s2),
        "scores_3d": v(s3),
        "class_ids": [int(x) for x in v(class_ids[0])],
        "depth_maps": dm,
    }


class WildDet3DTool(BaseTool):
    """WildDet3D monocular 3D detection (text / geometric box / geometric point); see module doc for ``value`` keys."""

    def __init__(
        self,
        checkpoint: str,
        lingbot_depth_model: str = "robbyant/lingbot-depth-postrain-dc-vitl14",
        score_threshold: float = 0.2,
        device: Optional[str] = None,
        skip_pretrained: bool = True,
        no_output_image: bool = False,
        no_output_vars: bool = False,
        exclude_methods: Optional[List[str]] = None,
        exclude_behavior: str = "warn",
    ) -> None:
        super().__init__(
            no_output_image=no_output_image,
            no_output_vars=no_output_vars,
            exclude_methods=exclude_methods,
            exclude_behavior=exclude_behavior,
        )
        self._checkpoint = checkpoint
        self._score_threshold = score_threshold
        self._skip_pretrained = skip_pretrained
        self._device = device
        if _WILDET_REPO.is_dir() and str(_WILDET_REPO) not in sys.path:
            sys.path.insert(0, str(_WILDET_REPO))
        import torch
        from wilddet3d import build_model, preprocess

        self._torch = torch
        d = self._device_s()
        logger.info("Loading WildDet3D from %s", self._checkpoint)
        self._model = build_model(
            checkpoint=self._checkpoint,
            lingbot_depth_model=lingbot_depth_model,
            score_threshold=self._score_threshold,
            device=d,
            skip_pretrained=self._skip_pretrained,
        )
        self._preprocess = preprocess

    def get_name(self) -> str:
        return "wilddet3d"

    def _device_s(self) -> str:
        if self._device:
            return self._device
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _f32_rgb(image: Any) -> np.ndarray:
        image = np.array(image).astype(np.float32)
        return image

    @staticmethod
    def _resolve_image(image: Any) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.fromarray(image).convert("RGB")  # type: ignore[arg-type]

    @staticmethod
    def _create_bbox_overlay(
        image: Image.Image,
        bboxes: List[List[int]],
        label: str = "",
        bbox_color: Tuple[int, int, int] = (255, 0, 0),
        line_width: int = 3,
    ) -> Image.Image:
        """Same pattern as :meth:`toolshed.tools.qwenvl.QwenVLTool._create_bbox_overlay`."""
        overlay = image.convert("RGBA")
        draw = ImageDraw.Draw(overlay)
        for bbox in bboxes:
            if len(bbox) >= 4:
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                draw.rectangle(
                    [x1, y1, x2, y2], outline=bbox_color, width=line_width
                )
        return overlay.convert("RGB")

    @staticmethod
    def _normalize_xyxy(seq: Sequence[float]) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = float(seq[0]), float(seq[1]), float(seq[2]), float(seq[3])
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        return x1, y1, x2, y2

    @staticmethod
    def _corner_dist_sq_xyxy(ref: Sequence[float], pred: Sequence[float]) -> float:
        """Sum of squared distances between four axis-aligned corners (TL, TR, BR, BL)."""
        r = WildDet3DTool._normalize_xyxy(ref)
        p = WildDet3DTool._normalize_xyxy(pred)
        cr = ((r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3]))
        cp = ((p[0], p[1]), (p[2], p[1]), (p[2], p[3]), (p[0], p[3]))
        return sum(
            (cr[i][0] - cp[i][0]) ** 2 + (cr[i][1] - cp[i][1]) ** 2 for i in range(4)
        )

    @staticmethod
    def _best_box_index_by_corners(
        ref_xyxy: Sequence[float], boxes: List[Any]
    ) -> int:
        if not boxes:
            return 0
        best_i, best_d = 0, float("inf")
        for i, b in enumerate(boxes):
            if b is None or len(b) < 4:
                continue
            d = WildDet3DTool._corner_dist_sq_xyxy(ref_xyxy, b)
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    @staticmethod
    def _xyxy_area(box: Sequence[float]) -> float:
        x1, y1, x2, y2 = WildDet3DTool._normalize_xyxy(box)
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @staticmethod
    def _point_in_xyxy(px: float, py: float, box: Sequence[float]) -> bool:
        x1, y1, x2, y2 = WildDet3DTool._normalize_xyxy(box)
        return x1 <= px <= x2 and y1 <= py <= y2

    @staticmethod
    def _point_to_corners_dist_sq(px: float, py: float, box: Sequence[float]) -> float:
        x1, y1, x2, y2 = WildDet3DTool._normalize_xyxy(box)
        corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        return sum((px - cx) ** 2 + (py - cy) ** 2 for cx, cy in corners)

    @staticmethod
    def _best_box_index_for_point(
        px: float,
        py: float,
        boxes: List[Any],
        scores: Optional[List[float]] = None,
    ) -> int:
        """Prefer a box that contains (px,py); else min Σ dist² to the four corners."""
        if not boxes:
            return 0
        inside: List[int] = []
        for i, b in enumerate(boxes):
            if b is None or len(b) < 4:
                continue
            if WildDet3DTool._point_in_xyxy(px, py, b):
                inside.append(i)
        if inside:
            if scores and len(scores) >= len(boxes):
                return max(inside, key=lambda i: float(scores[i]))
            return min(inside, key=lambda i: WildDet3DTool._xyxy_area(boxes[i]))
        best_i, best_d = 0, float("inf")
        for i, b in enumerate(boxes):
            if b is None or len(b) < 4:
                continue
            d = WildDet3DTool._point_to_corners_dist_sq(px, py, b)
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    @staticmethod
    def _ref_point_xy_from_prompt(prompt_kw: Dict[str, Any]) -> Optional[Tuple[float, float]]:
        """Parse first positive-label point from ``input_points`` (pixel x, y)."""
        ip = prompt_kw.get("input_points")
        if not ip:
            return None
        for grp in ip:
            if not grp:
                continue
            for item in grp:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                px, py = float(item[0]), float(item[1])
                lab = int(item[2]) if len(item) > 2 else 1
                if lab == 1:
                    return px, py
        return None

    @staticmethod
    def _parse_bboxes_arg(arg: Any) -> List[List[float]]:
        """Parse bbox/bboxes like :meth:`toolshed.tools.sam2.Sam2SegmentationTool._parse_bboxes_arg`."""
        if isinstance(arg, dict):
            lk = {str(k).lower(): float(v) for k, v in arg.items()}
            if all(k in lk for k in ("x1", "y1", "x2", "y2")):
                return [[lk["x1"], lk["y1"], lk["x2"], lk["y2"]]]
            if all(k in lk for k in ("xmin", "ymin", "xmax", "ymax")):
                return [[lk["xmin"], lk["ymin"], lk["xmax"], lk["ymax"]]]
            raise ValueError(
                "bbox dict needs x1,y1,x2,y2 or xmin,ymin,xmax,ymax keys."
            )

        if isinstance(arg, str):
            arg = _parse_json_like(arg)
        elif isinstance(arg, (list, tuple)) and len(arg) > 0:

            def _parse_item(x: Any) -> Any:
                if isinstance(x, str):
                    return _parse_json_like(x)
                return x

            parsed = [_parse_item(x) for x in arg]
            if len(parsed) == 1 and isinstance(parsed[0], (list, tuple)):
                inner = parsed[0]
                if len(inner) >= 4 and isinstance(inner[0], (int, float)):
                    arg = [inner]
                elif inner and isinstance(inner[0], (list, tuple)):
                    arg = list(inner)
                else:
                    arg = parsed
            else:
                arg = parsed

        arr = np.asarray(arg, dtype=object)
        if arr.ndim == 2 and arr.shape[1] >= 4:
            try:
                return np.asarray(arg, dtype=np.float32)[:, :4].tolist()
            except (ValueError, TypeError):
                pass
        if arr.ndim == 1:
            if arr.shape[0] >= 4:
                try:
                    return [np.asarray(arg, dtype=np.float32)[:4].tolist()]
                except (ValueError, TypeError):
                    pass
            if arr.shape[0] == 1 and isinstance(arg[0], (list, tuple, str)):
                parsed = _parse_json_like(arg[0]) if isinstance(arg[0], str) else arg[0]
                return WildDet3DTool._parse_bboxes_arg(parsed)
        if isinstance(arg, (list, tuple)) and len(arg) > 0:
            first = arg[0]
            if isinstance(first, (list, tuple)) and len(first) >= 4:
                return [[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in arg]
            if isinstance(first, (int, float)):
                return [[float(arg[0]), float(arg[1]), float(arg[2]), float(arg[3])]]
        raise ValueError(
            "bbox must be [x1,y1,x2,y2] or [[x1,y1,x2,y2], ...]. Pass via $var (e.g. $obj_bboxes)."
        )

    def _forward_with_data(self, img: np.ndarray, **kw: Any):
        """Like _forward but also returns the preprocess data dict (for original_intrinsics)."""
        d = self._device_s()
        data = self._preprocess(img, intrinsics=None)
        tup = self._model(
            images=data["images"].to(d),
            intrinsics=data["intrinsics"].to(d)[None],
            input_hw=[data["input_hw"]],
            original_hw=[data["original_hw"]],
            padding=[data["padding"]],
            **kw,
        )
        return tup, data

    def _tool_result(
        self, image: Any, obj_name: str, note: str, **prompt_kw: Any
    ) -> ToolResult[Dict[str, Any]]:
        tup, preprocess_data = self._forward_with_data(self._f32_rgb(image), **prompt_kw)
        value = _pack_batch0(*tup)
        rows = value["boxes3d"]
        n = len(rows)
        boxes_2d = value.get("boxes") or []
        scores_list = value.get("scores") or []
        idx = int(np.argmax(scores_list)) if scores_list else 0
        row_sel = rows[idx] if n else None
        sel_obb: Optional[Tuple[float, float, float]] = None
        sel_center: Optional[List[float]] = None
        if row_sel is not None and len(row_sel) >= 6:
            # boxes3d layout (coder_3d.py): [cx,cy,cz, W,L,H, qw,qx,qy,qz]
            # index 3=W, index 4=L, index 5=H (vertical)
            W_, L_, H_ = float(row_sel[3]), float(row_sel[4]), float(row_sel[5])
            sel_obb = (min(W_, L_), H_, max(W_, L_))
            sel_center = [float(row_sel[0]), float(row_sel[1]), float(row_sel[2])]

        variables: Dict[str, Any] = {}
        if not self.no_output_vars and sel_obb is not None:
            b = f"{self.get_name()}_{re.sub(r'_+', '_', re.sub(r'[^a-zA-Z0-9_]+', '_', str(obj_name).strip()).strip('_')) or 'object'}"
            w, h, l_ = sel_obb
            variables[f"{b}_obb_width_m_1"] = [w, l_]
            variables[f"{b}_obb_height_m_1"] = h
            variables[f"{b}_obb_size_1"] = [w, h, l_]
            if sel_center is not None:
                variables[f"{b}_obb_center_3d_1"] = sel_center

        sc_i = float(scores_list[idx]) if scores_list and idx < len(scores_list) else None
        sc_part = f" best_score={sc_i:.4f}." if sc_i is not None else ""
        if n and sel_obb is not None:
            w, h, l_ = sel_obb
            text = (
                f"{note} N={n} detection(s).{sc_part} "
                f"width(m)=[{w:.4f}, {l_:.4f}] height(m)={h:.4f} "
                f"obb_center_3d(m)={sel_center} "
                "(width is a list [shorter, longer] of the two horizontal dims; height is the vertical dim). "
                f"boxes3d_row_{idx}={row_sel}. "
                f"Full arrays: value dict keys boxes, boxes3d, scores, class_ids, ... "
                f"IMPORTANT: for a width-estimation question your final answer line MUST be "
                f"`Answer: [{w:.4f}, {l_:.4f}]` — a list of both horizontal values, not a single number."
            )
        elif n:
            text = (
                f"{note} N={n} detection(s).{sc_part} boxes3d_row_{idx}={row_sel}. "
                "Full arrays: value dict keys boxes, boxes3d, scores, class_ids, ..."
            )
        else:
            text = f"{note} N=0. No 3D boxes."

        overlay_image = None
        if not self.no_output_image:
            boxes_out, boxes3d_out, scores_out, scores_2d_out, scores_3d_out, class_ids_out, _ = tup
            boxes3d_t   = boxes3d_out[0]   if boxes3d_out   else None
            scores_2d_t = scores_2d_out[0] if scores_2d_out else None
            scores_3d_t = scores_3d_out[0] if scores_3d_out else None
            class_ids_t = class_ids_out[0] if class_ids_out else None
            if boxes3d_t is not None and len(boxes3d_t) > 0:
                from wilddet3d.vis.visualize import draw_3d_boxes
                img_u8   = np.asarray(self._resolve_image(image), dtype=np.uint8)
                orig_K   = preprocess_data["original_intrinsics"].numpy()
                overlay_image = draw_3d_boxes(
                    image=img_u8,
                    boxes3d=boxes3d_t,
                    intrinsics=orig_K,
                    scores_2d=scores_2d_t,
                    scores_3d=scores_3d_t,
                    class_ids=class_ids_t,
                    class_names=[str(obj_name)],
                )

        return ToolResult(
            value,
            text=text,
            image=overlay_image,
            variables=variables if variables else None,
        )

    @tool_method
    def detect_3d_bbox_from_text(self, image: Any, obj_name: str) -> ToolResult[Dict[str, Any]]:
        """Detect all instances of an open-vocabulary category via WildDet3D **text** prompt (``input_texts``).

        **obj_name** is passed as the only ``input_texts`` entry (e.g. ``chair``, ``red car``). It should match
        the *concrete* wording from the task when the text disambiguates which category to find—same spirit as
        :meth:`toolshed.tools.qwenvl.QwenVLTool.detect_3d_bbox`.

        [[if:text]]Text output: Detection count and summary; echoes WildDet3D output keys (see module doc).[[/if:text]]
        [[if:vars]]Stored variables from the **highest-score** ``boxes3d`` row only (same extent rule as QwenVL / ``bounding_box`` on indices 3–5):
            - $wilddet3d_{obj_name}_obb_width_m_1, $wilddet3d_{obj_name}_obb_height_m_1, $wilddet3d_{obj_name}_obb_length_m_1
            - $wilddet3d_{obj_name}_obb_size_1: ``[width, height, length]`` in metres
            - $wilddet3d_{obj_name}_obb_center_3d_1: ``[cx, cy, cz]`` OBB center in metres (OpenCV camera frame, from boxes3d[0:3])[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            obj_name: Category string sent to the model as ``input_texts=[obj_name]``; also used to build context variable names (sanitized).

        Returns:
            dict: ``boxes``, ``boxes3d`` (``N×10``), ``scores``, ``scores_2d``, ``scores_3d``, ``class_ids``, ``depth_maps`` (see module doc); ``ToolResult`` adds summary text and optional ``*_obb_*`` variables (no image).
        """
        cat = str(obj_name).strip()
        if not cat:
            raise ValueError("obj_name must be non-empty.")
        return self._tool_result(
            image, obj_name, f"input_texts=[{cat!r}].", input_texts=[cat]
        )

    @tool_method
    def detect_3d_bbox_from_bbox(self, image: Any, obj_name: str, bbox: Any) -> ToolResult[Dict[str, Any]]:
        """Lift one 2D box to 3D with **geometric** box prompt (``input_boxes`` + ``prompt_text="geometric"``).

        **obj_name** is **not** sent to the model; it only suffixes context variables (disambiguate multiple calls).

        [[if:text]]Text output: Detection count and summary; WildDet3D ``value`` keys per module doc.[[/if:text]]
        [[if:vars]]``$wilddet3d_{obj_name}_obb_*_1`` from the detection with the **highest score** (``scores.argmax()``)[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            obj_name: Custom variable name to store the ``$wilddet3d_{obj_name}_*`` variables only.
            bbox: Pixel ``xyxy`` — ``[x1,y1,x2,y2]``, ``[[x1,y1,x2,y2]]``, JSON string, or dict with ``x1``…``y2`` / ``xmin``…``ymax``.
                Parsed like :meth:`toolshed.tools.sam2.Sam2SegmentationTool._parse_bboxes_arg`; **first parsed box** is the geometric prompt.
                :meth:`toolshed.tools.qwenvl.QwenVLTool.detect_2d_bbox` outputs pixels; pass as-is.
        Returns:
            dict: Same ``value`` layout as :meth:`detect_3d_bbox_from_text`; ``ToolResult`` adds optional overlay (matched 2D box), text, variables.
        """
        boxes = self._parse_bboxes_arg(bbox)
        box = [float(x) for x in boxes[0]]
        return self._tool_result(
            image,
            obj_name,
            f"input_boxes={box!r} prompt_text=geometric.",
            input_boxes=[box],
            prompt_text="geometric",
        )

    # @tool_method
    def detect_3d_bbox_from_point(
        self,
        image: Any,
        obj_name: str,
        x: float,
        y: float,
    ) -> ToolResult[Dict[str, Any]]:
        """3D detection from one positive point (same coordinate convention as :meth:`toolshed.tools.sam2.Sam2SegmentationTool.segment_from_point`).

        **obj_name** is **not** sent to the model; it only suffixes context variables.

        [[if:text]]Text output: Detection count and summary; selected by highest score (``scores.argmax()``)[[/if:text]]
        [[if:vars]]``$wilddet3d_{obj_name}_obb_*_1`` from the detection with the **highest score** (``scores.argmax()``)[[/if:vars]]

        Args:
            image (Image): RGB image (PIL or numpy) to run on.
            obj_name (str): Label for ``$wilddet3d_{obj_name}_*`` variables only.
            x (float): X-coordinate in normalized range ``[0, 1]`` (maps to pixel column).
            y (float): Y-coordinate in normalized range ``[0, 1]`` (maps to pixel row).

        Returns:
            dict: Same ``value`` layout as :meth:`detect_3d_bbox_from_text`; ``ToolResult`` adds optional overlay, text, variables.
        """
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(f"Coordinates ({x}, {y}) must be in range [0, 1]")
        img = self._resolve_image(image)
        width, height = img.size
        px = int(x * width)
        py = int(y * height)
        return self._tool_result(
            image,
            obj_name,
            f"input_points=[[({px},{py},1)]] normalized=({x:.6f},{y:.6f}) prompt_text=geometric.",
            input_points=[[(px, py, 1)]],
            prompt_text="geometric",
        )
