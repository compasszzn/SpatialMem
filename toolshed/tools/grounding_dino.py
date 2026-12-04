# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
Open-vocabulary 2D bounding boxes via Grounding DINO (``groundingdino``).

Requires the GroundingDINO package (e.g. ``pip install -e repo/GroundingDINO``) and a checkpoint.
The model is loaded in ``__init__`` (not on first inference call).

Pass ``text_encoder_type`` as an **absolute path** to a local ``bert-base-uncased`` folder (with
``config.json``, tokenizer files, and ``pytorch_model.bin`` or ``model.safetensors``) to avoid
downloading from Hugging Face Hub inside restricted networks.
Methods mirror :class:`toolshed.tools.qwenvl.QwenVLTool` bbox APIs: pixel ``[x1, y1, x2, y2]``,
overlay image, and per-box variables ``$grounding_dino_{obj}_bboxes_1``, …
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw
from torchvision.ops import box_convert

import groundingdino.datasets.transforms as GDinoT
from groundingdino.util.inference import load_model, predict

from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult

logger = logging.getLogger(__name__)

BoundingBox = Tuple[int, int, int, int]


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class GroundingDinoTool(BaseTool):
    """Grounding DINO zero-shot detection with ``detect_one_bbox`` / ``detect_all_bbox``."""

    def __init__(
        self,
        model_config_path: Optional[str] = None,
        model_checkpoint_path: Optional[str] = None,
        text_encoder_type: Optional[str] = None,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        device: Optional[str] = None,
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
        self._model_config_path = model_config_path
        self._model_checkpoint_path = model_checkpoint_path
        self._text_encoder_type = text_encoder_type
        self._box_threshold = box_threshold
        self._text_threshold = text_threshold
        self._device = device
        self._transform = GDinoT.Compose(
            [
                GDinoT.RandomResize([800], max_size=1333),
                GDinoT.ToTensor(),
                GDinoT.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

        self._device_resolved = self._resolve_device()
        logger.info("Loading GroundingDINO from %s", model_checkpoint_path)
        self._model = load_model(
            self._model_config_path,
            self._model_checkpoint_path,
            device=self._device_resolved,
            text_encoder_type=self._text_encoder_type,
        )
        logger.info("GroundingDINO loaded on %s", self._device_resolved)

    def get_name(self) -> str:
        return "grounding_dino"

    def _resolve_device(self) -> str:
        if self._device:
            return self._device
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _safe_obj_var_suffix(obj_name: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(obj_name).strip())
        s = re.sub(r"_+", "_", s).strip("_")
        return s or "object"

    def _variables_multi(
        self,
        *,
        safe_var_name: str,
        items: list,
    ) -> Dict[str, Any]:
        if self.no_output_vars or not items:
            return {}
        return {f"{safe_var_name}_{i}": it for i, it in enumerate(items, start=1)}

    @staticmethod
    def _resolve_image(image: Any) -> Image.Image:
        if not isinstance(image, Image.Image):
            try:
                image = Image.fromarray(image)  # type: ignore[arg-type]
            except Exception as exc:  # pragma: no cover
                raise TypeError(
                    "Expected PIL.Image.Image or numpy array for image."
                ) from exc
        return image

    @staticmethod
    def _caption_from_obj_name(obj_name: str) -> str:
        """Same cue as reference ``Get2DBoundingBoxTool``: hyphenate words, trailing `` .``."""
        return f"{str(obj_name).strip().replace(' ', '-')} ."

    @staticmethod
    def _boxes_to_xyxy_int(
        boxes: torch.Tensor,
        logits: torch.Tensor,
        width: int,
        height: int,
    ) -> Tuple[List[List[int]], List[float]]:
        """Convert model cxcywh boxes (0–1) to pixel xyxy; sort by score descending."""
        if boxes.numel() == 0:
            return [], []
        w, h = float(width), float(height)
        scale = torch.tensor([w, h, w, h], dtype=boxes.dtype, device=boxes.device)
        scaled = boxes * scale
        xyxy = box_convert(scaled, in_fmt="cxcywh", out_fmt="xyxy")
        scores = logits.detach().float().cpu().tolist()
        pairs = list(zip(xyxy.cpu().tolist(), scores))
        pairs.sort(key=lambda x: x[1], reverse=True)
        out: List[List[int]] = []
        sc: List[float] = []
        for (x1, y1, x2, y2), s in pairs:
            xi1 = int(max(0, min(width - 1, round(x1))))
            yi1 = int(max(0, min(height - 1, round(y1))))
            xi2 = int(max(0, min(width - 1, round(x2))))
            yi2 = int(max(0, min(height - 1, round(y2))))
            if xi2 < xi1:
                xi1, xi2 = xi2, xi1
            if yi2 < yi1:
                yi1, yi2 = yi2, yi1
            out.append([xi1, yi1, xi2, yi2])
            sc.append(float(s))
        return out, sc

    def _run_grounding(
        self,
        img: Image.Image,
        obj_name: str,
        *,
        one_only: bool,
    ) -> Tuple[List[List[int]], List[float]]:
        rgb = img.convert("RGB")
        w, h = rgb.size
        image_tensor, _ = self._transform(rgb, None)
        caption = self._caption_from_obj_name(obj_name)
        boxes, logits, _phrases = predict(
            model=self._model,
            image=image_tensor,
            caption=caption,
            box_threshold=self._box_threshold,
            text_threshold=self._text_threshold,
            device=self._device_resolved,
        )
        bboxes, scores = self._boxes_to_xyxy_int(boxes, logits, w, h)
        if one_only and bboxes:
            bboxes = bboxes[:1]
            scores = scores[:1]
        return bboxes, scores

    def _detection_bbox_result(
        self,
        img: Image.Image,
        bboxes: List[List[int]],
        obj_name: str,
        scores: Optional[List[float]] = None,
    ) -> ToolResult[List[BoundingBox]]:
        bboxes_list = [[int(x) for x in b] for b in bboxes]
        num_detected = len(bboxes_list)
        overlay_image = None
        if bboxes_list and not self.no_output_image:
            overlay_image = self._create_bbox_overlay(img, bboxes_list, obj_name)
        suffix = self._safe_obj_var_suffix(obj_name)
        safe_var_name = f"{self.get_name()}_{suffix}_bboxes"
        variables = self._variables_multi(safe_var_name=safe_var_name, items=bboxes_list)
        text = f"Detected {num_detected} bounding box(es) for '{obj_name}': {bboxes_list}"
        if scores is not None and len(scores) == num_detected and num_detected:
            text += f" (GroundingDINO scores: {[round(s, 3) for s in scores]})"
        if bboxes_list and not self.no_output_vars:
            names = ", ".join(f"${safe_var_name}_{i}" for i in range(1, num_detected + 1))
            text += f" Variables: {names}."
        return ToolResult(bboxes_list, text=text, image=overlay_image, variables=variables)

    @staticmethod
    def _create_bbox_overlay(
        image: Image.Image,
        bboxes: List[List[int]],
        label: str = "",
        bbox_color: Tuple[int, int, int] = (255, 0, 0),
        line_width: int = 3,
    ) -> Image.Image:
        overlay = image.convert("RGBA")
        draw = ImageDraw.Draw(overlay)
        for bbox in bboxes:
            if len(bbox) >= 4:
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
                draw.rectangle([x1, y1, x2, y2], outline=bbox_color, width=line_width)
        return overlay.convert("RGB")

    # @tool_method
    # def detect_one_bbox(self, image: Any, obj_name: str) -> ToolResult[List[BoundingBox]]:
    #     """Detect *one* instance of *obj_name* (highest-score box), pixel ``[x1,y1,x2,y2]``.

    #     **obj_name** should match the *concrete* object wording from the task (modifiers included): if the
    #     question refers to “the right chair” or “the orange bottle”, pass ``right chair`` or
    #     ``orange bottle``—not a generic noun like ``chair`` or ``bottle`` alone, which can pick the wrong
    #     instance.

    #     [[if:text]]Text output: Single bbox in pixel coordinates and detector score.[[/if:text]]
    #     [[if:image]]Visual output: Overlay with bounding box drawn.[[/if:image]]
    #     [[if:vars]]Stored variables: $grounding_dino_{obj_name}_bboxes_1.[[/if:vars]]
    #     """
    #     img = self._resolve_image(image)
    #     bboxes, scores = self._run_grounding(img, obj_name, one_only=True)
    #     return self._detection_bbox_result(img, bboxes, obj_name, scores=scores)

    @tool_method
    def detect_2d_bbox(self, image: Any, obj_name: str) -> ToolResult[List[BoundingBox]]:
        """Detect *all* instances of *obj_name* above thresholds; boxes sorted by score (high first).

        **obj_name** should match the *concrete* object wording from the task (modifiers included): if the
        question refers to “the right chair” or “the orange bottle”, pass ``right chair`` or
        ``orange bottle``—not a generic noun like ``chair`` or ``bottle`` alone, which can pick the wrong
        instance.

        [[if:text]]Text output: List of bboxes in pixel coordinates and scores.[[/if:text]]
        [[if:image]]Visual output: Overlay with all bounding boxes drawn.[[/if:image]]
        [[if:vars]]Stored variables: $grounding_dino_{obj_name}_bboxes_1, $..._2, … (one variable per box).[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            obj_name: Phrase for the *specific* target as in the prompt (modifiers included when the task disambiguates).

        Returns:
            list: Bounding boxes as ``[x1, y1, x2, y2]`` pixel integers per instance (high score first); ``ToolResult`` also carries summary text with scores, optional overlay image, and ``$grounding_dino_*_bboxes_i`` variables.
        """
        img = self._resolve_image(image)
        bboxes, scores = self._run_grounding(img, obj_name, one_only=False)
        return self._detection_bbox_result(img, bboxes, obj_name, scores=scores)
