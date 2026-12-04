# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
SAM3 segmentation tool.

This tool provides bbox-prompted instance segmentation powered by Meta's **SAM-3** model.

Available methods:
1. segment_from_point(image, x, y): Segment at normalized [0,1] coords (converted to pixels for SAM3).
2. segment_from_bbox(image, bbox): Segment using a single bounding box [x1, y1, x2, y2].

NOTE: Requires the ``sam3`` package. Install via
``pip install git+https://github.com/facebookresearch/sam3.git``.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

_VAR_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

import cv2
import numpy as np
from PIL import Image, ImageDraw

import torch  # type: ignore
from sam3.model_builder import build_sam3_image_model  # type: ignore
from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore


from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult

logger = logging.getLogger(__name__)


class Sam3SegmentationTool(BaseTool):
    """Bounding-box-prompted instance segmentation using Facebook SAM-3."""

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
        no_output_image: bool = False,
        no_output_vars: bool = False,
        exclude_methods: list[str] = None,
        exclude_behavior: str = "warn",
    ):
        """Create a ``Sam3SegmentationTool`` instance.

        Args:
            device: Torch device for inference (``"cuda"`` or ``"cpu"``). If
                *None*, CUDA is used when available.
            no_output_image: If True, suppress image outputs in ToolResults.
            no_output_vars: If True, suppress variable outputs in ToolResults.
            exclude_methods: List of method names to exclude from schema and optionally block at runtime.
            exclude_behavior: How to handle calls to excluded methods ("warn", "error", or "silent").
        """
        super().__init__(
            no_output_image=no_output_image,
            no_output_vars=no_output_vars,
            exclude_methods=exclude_methods,
            exclude_behavior=exclude_behavior,
        )

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = device

        logger.info("Loading SAM3 model on %s …", self._device)
        self._model = build_sam3_image_model(checkpoint_path=checkpoint_path, enable_inst_interactivity=True)
        self._model = self._model.to(self._device)
        self._processor = Sam3Processor(self._model, confidence_threshold=0.7)
        logger.info("SAM3 model loaded successfully")

    # ------------------------------------------------------------------
    # BaseTool interface
    # ------------------------------------------------------------------
    def get_name(self) -> str:
        return "sam3"

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------
    @tool_method
    def segment_from_point(
        self,
        image,
        x: float,
        y: float,
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """Segment the object at normalized coordinates (single foreground click).

        Uses SAM3 ``predict_inst`` with pixel ``point_coords`` / ``point_labels`` and
        ``multimask_output=True``; the mask with the highest score is kept.

        [[if:text]]Text output: Summary including pixel click, score, and mask shape.[[/if:text]]
        [[if:image]]Visual output: Overlay with segmentation and click marker.[[/if:image]]
        [[if:vars]]Stored variables: $output_var or $sam3_segmentation_mask (H, W boolean)[[/if:vars]]

        Args:
            image: Image to segment.
            x: X in normalized range [0, 1].
            y: Y in normalized range [0, 1].
            output_var: Optional variable name suffix for the mask (tool-prefixed).
        """
        var_name = self._resolve_output_var(output_var)
        try:
            img = self._resolve_image(image)
            width, height = img.size
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"Coordinates ({x}, {y}) must be in range [0, 1]")
            pixel_x = int(x * width)
            pixel_y = int(y * height)

            logger.info(
                "sam3 segment_from_point normalized=(%.4f, %.4f) -> pixel=(%d, %d) image=%dx%d",
                x,
                y,
                pixel_x,
                pixel_y,
                width,
                height,
            )

            mask, best_score = self._predict_from_points(img, (pixel_x, pixel_y))
            if mask is None or mask.size == 0:
                return ToolResult(
                    None,
                    text=f"No mask from point prompt at pixel ({pixel_x}, {pixel_y}). Try another location.",
                    is_error=True,
                )

            overlay_image = (
                None
                if self.no_output_image
                else self._create_overlay_image(
                    img, mask, points=[(pixel_x, pixel_y)]
                )
            )
            result_dict: Dict[str, Any] = {
                "mask": mask,
                "iou_score": best_score,
            }
            variables = {} if self.no_output_vars else {var_name: mask}
            text = (
                f"Segmented at normalized ({x:.3f}, {y:.3f}) -> pixel ({pixel_x}, {pixel_y}) "
                f"with score {best_score:.3f}."
            )
            if not self.no_output_vars:
                text += f" Use ${var_name} (boolean array, {mask.shape[0]}x{mask.shape[1]}) to reference it."

            return ToolResult(result_dict, text=text, image=overlay_image, variables=variables)
        except Exception as exc:  # pragma: no cover
            logger.error("segment_from_point failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @tool_method
    def segment_from_bbox(
        self,
        image,
        bbox: Sequence[float],
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """Segment the object within a bounding box.

        [[if:text]]Text output: Summary of segmentation including mask dimensions and score.[[/if:text]]
        [[if:image]]Visual output: An overlay visualization showing the segmented object.[[/if:image]]
        [[if:vars]]Stored variables: $output_var or $sam3_segmentation_mask (H, W boolean array)[[/if:vars]]

        Args:
            image (Image): Image to segment.
            bbox: Bounding box as list [x1, y1, x2, y2] in pixel coordinates.
                Pass via $var (e.g. $obj_bboxes).
                Do NOT pass a JSON string like "[100,80,300,250]".
            output_var (str, optional): Custom variable name to store the mask. Use different names when
                segmenting multiple objects (e.g. output_var="coffee_grinder_mask", output_var="kettle_mask").

        Returns:
            dict: Dictionary containing mask (boolean array), boxes, and scores.
        """
        return self._segment_from_bbox_impl(image, [bbox], output_var=output_var)

    def _segment_from_bbox_impl(
        self,
        image,
        bboxes: Sequence[Sequence[float]],
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """Internal implementation for segment_from_bbox."""
        var_name = self._resolve_output_var(output_var)

        img = self._resolve_image(image)
        width, height = img.size

        box_list = self._parse_bbox_arg(bboxes)
        if not box_list:
            raise ValueError("At least one bounding box must be provided")

        logger.info("sam3 segment bboxes input (parsed xyxy, %d box(es)): %s", len(box_list), box_list)
        masks, boxes, scores = self._predict_from_bbox(img, box_list, width, height)
        if masks is None or len(masks) == 0:
            return ToolResult(
                None,
                text=f"No objects detected from bbox prompt {box_list} (xyxy pixels). Try adjusting the box.",
                is_error=True,
            )
        print("scores")
        best_idx = int(np.argmax(scores))
        best_iou = float(scores[best_idx])
        mask_bool = masks[best_idx].astype(bool)
        merged_mask = cv2.erode(
            mask_bool.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1
        ).astype(bool)
        all_ious = [best_iou]

        overlay_image = (
            None
            if self.no_output_image
            else self._create_overlay_image(img, merged_mask)
        )

        result_dict: Dict[str, Any] = {
            "mask": merged_mask,
            "boxes": boxes,
            "scores": scores,
        }
        best_score = best_iou

        variables = {} if self.no_output_vars else {var_name: merged_mask}
        text = (
            f"Bbox prompt (xyxy pixels): {box_list}. "
            f"Segmented from {len(box_list)} box(es) with best score: {best_score:.3f}."
        )
        if not self.no_output_vars:
            text += f" Use ${var_name} (boolean array, {merged_mask.shape[0]}x{merged_mask.shape[1]}) to reference it."

        return ToolResult(
            result_dict,
            text=text,
            image=overlay_image,
            variables=variables,
        )


    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_bbox_arg(arg: Any) -> List[List[float]]:
        """Parse bbox/bboxes from list, numpy array, or JSON string. Returns [[x1,y1,x2,y2], ...].
        Handles qwenvl output: [[x1,y1,x2,y2]] or [[x1,y1,x2,y2], [x1,y1,x2,y2], ...].
        """
        def _parse_json_like(s: str):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                import ast
                return ast.literal_eval(s)

        if isinstance(arg, str):
            arg = _parse_json_like(arg)
        elif isinstance(arg, (list, tuple)) and len(arg) > 0:
            def _parse_item(x):
                if isinstance(x, str):
                    return _parse_json_like(x)
                return x
            parsed = [_parse_item(x) for x in arg]
            # Flatten when single element is list of boxes (e.g. from qwenvl [[x1,y1,x2,y2]])
            if len(parsed) == 1 and isinstance(parsed[0], (list, tuple)):
                inner = parsed[0]
                if len(inner) >= 4 and isinstance(inner[0], (int, float)):
                    arg = [inner]  # single box [x1,y1,x2,y2]
                elif inner and isinstance(inner[0], (list, tuple)):
                    arg = list(inner)  # list of boxes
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
                return Sam3SegmentationTool._parse_bbox_arg(parsed)
        if isinstance(arg, (list, tuple)) and len(arg) > 0:
            first = arg[0]
            if isinstance(first, (list, tuple)) and len(first) >= 4:
                return [[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in arg]
            if isinstance(first, (int, float)):
                return [[float(arg[0]), float(arg[1]), float(arg[2]), float(arg[3])]]
        raise ValueError(
            "bbox must be [x1,y1,x2,y2] or [[x1,y1,x2,y2], ...]. Pass via $var (e.g. $qwenvl_obj_bboxes)."
        )

    def _predict_from_bbox(
        self, image: Image.Image, box_list: List[List[float]], width: int, height: int
    ) -> Tuple[List[np.ndarray], List[List[float]], List[float]]:
        """Run SAM3 bbox-prompted segmentation.

        Box format: [x1, y1, x2, y2]. SAM3 expects (x,y,w,h) -> cxcywh -> normalized.
        """
        def to_numpy(x):
            if hasattr(x, "cpu") and hasattr(x, "numpy"):
                return x.cpu().numpy()
            return np.asarray(x)

        inference_state = self._processor.set_image(image)
        masks_list: List[np.ndarray] = []
        scores_list: List[float] = []

        for box in box_list:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            input_box = np.array([x1, y1, x2, y2])
            masks, scores, _ = self._model.predict_inst(
                inference_state,
                point_coords=None,
                point_labels=None,
                box=input_box[None, :],
                multimask_output=False,
            )
            if masks is not None:
                masks_list.extend([np.squeeze(to_numpy(m)) for m in masks])
            if scores is not None:
                scores_list.extend([float(s) for s in scores])

        return masks_list, [], scores_list

    def _predict_from_points(
        self,
        image: Image.Image,
        pixel_xy: Tuple[int, int],
    ) -> Tuple[Optional[np.ndarray], float]:
        """Run SAM3 point-prompted segmentation; returns (H,W) boolean mask and best score."""
        inference_state = self._processor.set_image(image)
        px, py = int(pixel_xy[0]), int(pixel_xy[1])
        input_point = np.array([[float(px), float(py)]], dtype=np.float64)
        input_label = np.array([1], dtype=np.int64)

        masks, scores, _ = self._model.predict_inst(
            inference_state,
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )

        def to_numpy(x: Any) -> np.ndarray:
            if hasattr(x, "cpu") and hasattr(x, "numpy"):
                return x.cpu().numpy()
            return np.asarray(x)

        if masks is None or scores is None:
            return None, 0.0
        m = to_numpy(masks)
        s = to_numpy(scores).reshape(-1)
        if m.size == 0 or s.size == 0:
            return None, 0.0
        if m.ndim == 3:
            best_idx = int(np.argmax(s))
            mask_hw = m[best_idx]
            best_score = float(s[best_idx])
        else:
            mask_hw = np.squeeze(m)
            best_score = float(s[0]) if s.size else 0.0

        mask_bool = mask_hw.astype(bool)
        mask_bool = cv2.erode(
            mask_bool.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1
        ).astype(bool)
        return mask_bool, best_score

    def _resolve_output_var(self, output_var: Optional[str]) -> str:
        """Return variable name: always prefixed with tool name."""
        suffix = "segmentation_mask"
        if output_var and str(output_var).strip():
            name = str(output_var).strip()
            if not _VAR_NAME_RE.match(name):
                raise ValueError(
                    f"output_var must be a valid identifier (letters, digits, underscore). Got: {output_var!r}"
                )
            suffix = name
        return f"{self.get_name()}_{suffix}"

    @staticmethod
    def _resolve_image(image):
        """Convert numpy arrays → PIL.Image."""
        if not isinstance(image, Image.Image):
            try:
                image = Image.fromarray(image)  # type: ignore[arg-type]
            except Exception as exc:
                raise TypeError(
                    "Unsupported image type for Sam3SegmentationTool; expected PIL.Image "
                    "or numpy array."
                ) from exc
        return image

    @staticmethod
    def _create_overlay_image(
        image: Image.Image,
        mask: np.ndarray,
        mask_color: Tuple[int, int, int] = (0, 255, 0),
        mask_alpha: float = 0.5,
        outline_width_pct: float = 0.005,
        points: Optional[Sequence[Tuple[int, int]]] = None,
        point_color: Tuple[int, int, int] = (255, 0, 0),
        point_radius_pct: float = 0.005,
    ) -> Image.Image:
        """Create an overlay image with the segmentation mask (align with SAM2 API)."""
        mask = np.squeeze(mask).astype(bool)  # ensure 2D (H,W) boolean like SAM2
        if mask.ndim != 2:
            raise ValueError(f"mask must be 2D (H, W), got shape {mask.shape}")
        outline_width = max(2, int(image.width * outline_width_pct))

        overlay = image.convert("RGBA")
        mask_layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))

        mask_rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
        mask_rgba[mask] = (*mask_color, int(255 * mask_alpha))
        mask_img = Image.fromarray(mask_rgba, mode="RGBA")
        mask_layer.paste(mask_img, (0, 0))
        result = Image.alpha_composite(overlay, mask_layer)

        # Add white outline
        from scipy import ndimage

        radius = outline_width
        y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        struct = x * x + y * y <= radius * radius
        dilated = ndimage.binary_dilation(mask, structure=struct)
        outline = dilated & ~mask
        outline_rgba_array = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
        outline_rgba_array[outline] = (255, 255, 255, 255)
        outline_rgba = Image.fromarray(outline_rgba_array, mode="RGBA")
        result = Image.alpha_composite(result, outline_rgba)

        if points:
            point_radius = max(3, int(image.width * point_radius_pct))
            draw = ImageDraw.Draw(result)
            point_outline_width = max(1, int(point_radius * 0.2))
            for px, py in points:
                draw.ellipse(
                    [
                        px - point_radius,
                        py - point_radius,
                        px + point_radius,
                        py + point_radius,
                    ],
                    fill=point_color,
                    outline=(255, 255, 255),
                    width=point_outline_width,
                )

        return result.convert("RGB")
