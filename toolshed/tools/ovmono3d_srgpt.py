# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software without an express license agreement
# from NVIDIA CORPORATION is strictly prohibited.

"""
OVMono3D tool for open-vocabulary monocular 3D object detection.

Main API:
- detect_3d_bbox(image, obj_name): Detect 3D bbox for obj_name; returns the highest-scoring detection.

Output variables (highest-score detection only):
  $ovmono3d_{obj}_obb_width_m_1, $ovmono3d_{obj}_obb_height_m_1, $ovmono3d_{obj}_obb_length_m_1
  $ovmono3d_{obj}_obb_size_1: [width, height, length] in meters
  $ovmono3d_{obj}_obb_center_3d_1: [x, y, z] center in meters (OpenCV camera frame)

width = min(dims[0], dims[2]), height = dims[1], length = max(dims[0], dims[2])
(same convention as bounding_box and wilddet3d).
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult

logger = logging.getLogger(__name__)

_REPO_DIR = Path(__file__).resolve().parents[2] / "third_party" / "ovmono3d"  # SpaceTools-Toolshed/repo/ovmono3d
_DEFAULT_CONFIG = str(_REPO_DIR / "configs" / "OVMono3D_dinov2_SFP.yaml")
_DEFAULT_WEIGHTS = str(_REPO_DIR / "checkpoints" / "ovmono3d_lift.pth")


class OVMono3DTool(BaseTool):
    """3D object detection tool using OVMono3D (open-vocabulary monocular 3D detection).

    Predicts 3D bounding box dimensions [width, height, length] in metric units from a
    single RGB image. Output variable schema matches bounding_box.compute_bbox and
    qwenvl.detect_3d_bbox.
    """

    def __init__(
        self,
        config_file: str = _DEFAULT_CONFIG,
        weights: str = _DEFAULT_WEIGHTS,
        threshold: float = 0.2,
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
        repo_str = str(_REPO_DIR)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        import torch
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import get_cfg
        from detectron2.data import transforms as T
        from cubercnn.config import get_cfg_defaults
        from cubercnn.modeling.proposal_generator import RPNWithIgnore  # noqa: F401 – registers the module
        from cubercnn.modeling.roi_heads import ROIHeads3D  # noqa: F401
        from cubercnn.modeling.meta_arch import RCNN3D, build_model  # noqa: F401
        from cubercnn.modeling.backbone import build_dla_from_vision_fpn_backbone  # noqa: F401
        from cubercnn import util

        self._T = T
        self._util = util
        self._threshold = threshold

        cfg = get_cfg()
        get_cfg_defaults(cfg)
        cfg.merge_from_file(config_file)
        cfg.merge_from_list([
            "MODEL.ROI_HEADS.NAME", "ROIHeads3DGDINO",
            "MODEL.WEIGHTS", weights,
        ])
        cfg.freeze()
        self._cfg = cfg

        # roi_heads_gdino.py loads GroundingDINO with relative paths ("./configs/...",
        # "./checkpoints/..."), so CWD must be the ovmono3d repo during build_model.
        _orig_cwd = os.getcwd()
        try:
            os.chdir(str(_REPO_DIR))
            logger.info("Loading OVMono3D from %s …", weights)
            self._model = build_model(cfg)
            self._model.eval()
            DetectionCheckpointer(self._model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
                weights, resume=True
            )
        finally:
            os.chdir(_orig_cwd)

        min_size = cfg.INPUT.MIN_SIZE_TEST
        max_size = cfg.INPUT.MAX_SIZE_TEST
        self._augmentations = T.AugmentationList(
            [T.ResizeShortestEdge(min_size, max_size, "choice")]
        )
        logger.info("OVMono3D loaded.")

    def get_name(self) -> str:
        return "ovmono3d"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_obj_var_suffix(obj_name: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(obj_name).strip())
        return re.sub(r"_+", "_", s).strip("_") or "object"

    @staticmethod
    def _resolve_image(image: Any) -> np.ndarray:
        """Return BGR uint8 numpy array (H×W×3) from PIL or numpy input."""
        if isinstance(image, Image.Image):
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            return rgb[:, :, ::-1].copy()
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        return arr.astype(np.uint8)

    @staticmethod
    def _build_K(h: int, w: int) -> np.ndarray:
        f = 4.0 * h / 2
        return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])

    def _infer(
        self,
        image_bgr: np.ndarray,
        object_list: List[str],
        K: Optional[np.ndarray] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Any], List[str], np.ndarray]:
        """Run inference. Returns (detections, meshes, meshes_text, K)."""
        import torch

        h, w = image_bgr.shape[:2]
        if K is None:
            K = self._build_K(h, w)

        aug_input = self._T.AugInput(image_bgr)
        _ = self._augmentations(aug_input)
        image_aug = aug_input.image

        batched = [{
            "image": torch.as_tensor(
                np.ascontiguousarray(image_aug.transpose(2, 0, 1))
            ).cuda(),
            "height": h,
            "width": w,
            "K": K,
            "category_list": object_list,
        }]

        with torch.no_grad():
            dets = self._model(batched)[0]["instances"]

        items: List[Tuple[float, Dict[str, Any], Any, str]] = []
        for idx, (_, center_cam, _, dimensions, pose, score, cat_idx) in enumerate(zip(
            dets.pred_bbox3D,
            dets.pred_center_cam,
            dets.pred_center_2D,
            dets.pred_dimensions,
            dets.pred_pose,
            dets.scores,
            dets.pred_classes,
        )):
            score_val = float(score)
            if score_val < self._threshold:
                continue
            cat = object_list[int(cat_idx)]
            det = {"category": cat, "score": score_val, "dimensions": dimensions.tolist(), "center_3d": center_cam.tolist()}
            bbox3D = center_cam.tolist() + dimensions.tolist()
            mesh_label = f"{cat} {score_val:.2f}"
            color = [c / 255.0 for c in self._util.get_color(idx)]
            mesh = self._util.mesh_cuboid(bbox3D, pose.tolist(), color=color)
            items.append((score_val, det, mesh, mesh_label))

        items.sort(key=lambda x: x[0], reverse=True)
        # Keep only the highest-score detection
        if items:
            _, best_det, best_mesh, best_label = items[0]
            detections = [best_det]
            meshes = [best_mesh]
            meshes_text = [best_label]
        else:
            detections, meshes, meshes_text = [], [], []
        return detections, meshes, meshes_text, K

    # ------------------------------------------------------------------
    # Public tool method
    # ------------------------------------------------------------------

    @tool_method
    def detect_3d_bbox(
        self,
        image: Any,
        obj_name: str,
    ) -> ToolResult[Dict[str, Any]]:
        """Detect 3D bounding box of *obj_name* using OVMono3D monocular 3D detector.

        Returns the highest-scoring detection. Physical dimensions in meters:
        ``width = min(dims[0], dims[2])``, ``height = dims[1]``, ``length = max(dims[0], dims[2])``.

        [[if:text]]Text output: obb_size [width, height, length] in meters, detection score, and variable names.[[/if:text]]
        [[if:vars]]Stored variables:
            - $ovmono3d_{obj_name}_obb_width_m_1, $ovmono3d_{obj_name}_obb_height_m_1, $ovmono3d_{obj_name}_obb_length_m_1 (meters)
            - $ovmono3d_{obj_name}_obb_size_1: [width, height, length] in meters
            - $ovmono3d_{obj_name}_obb_center_3d_1: [x, y, z] OBB center in meters (OpenCV camera frame, from pred_center_cam)[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            obj_name: Category name to detect (e.g. ``chair``, ``monitor``).

        Returns:
            dict: ``obb_size`` [[width, height, length]] and ``detections`` with raw score.
        """
        img_bgr = self._resolve_image(image)
        detections, meshes, meshes_text, K = self._infer(img_bgr, [obj_name])

        suffix = self._safe_obj_var_suffix(obj_name)
        var_base = f"{self.get_name()}_{suffix}"

        obb_sizes: List[List[float]] = []
        centers: List[List[float]] = []
        for det in detections:
            dims = det["dimensions"]
            obb_sizes.append([
                float(min(dims[0], dims[2])),
                float(dims[1]),
                float(max(dims[0], dims[2])),
            ])
            centers.append([float(v) for v in det["center_3d"]])

        n = len(obb_sizes)
        value: Dict[str, Any] = {"obb_size": obb_sizes, "obb_center_3d": centers, "detections": detections}

        if n == 0:
            text = f"OVMono3D: no detection for '{obj_name}' (threshold={self._threshold})."
            return ToolResult(value, text=text, image=None, variables={})

        scores = [round(d["score"], 3) for d in detections]
        variables: Dict[str, Any] = {}
        if not self.no_output_vars:
            var_parts: List[str] = []
            for i, ((w, h, l_), ctr) in enumerate(zip(obb_sizes, centers), start=1):
                variables[f"{var_base}_obb_width_m_{i}"] = [w, l_]
                variables[f"{var_base}_obb_height_m_{i}"] = h
                variables[f"{var_base}_obb_size_{i}"] = [w, h, l_]
                variables[f"{var_base}_obb_center_3d_{i}"] = ctr
                var_parts.append(
                    f"${var_base}_obb_width_m_{i}, ${var_base}_obb_height_m_{i}, "
                    f"${var_base}_obb_size_{i}, ${var_base}_obb_center_3d_{i}"
                )
        w0, h0, l0 = obb_sizes[0]
        text = (
            f"OVMono3D detected {n} instance(s) of '{obj_name}'. Scores: {scores}. "
            f"width(m)=[{w0:.4f}, {l0:.4f}] height(m)={h0:.4f} "
            f"obb_center_3d(m)={centers[0]}. "
            "(width is a list [shorter, longer] of the two horizontal dims; height is the vertical dim). "
            f"IMPORTANT: for a width-estimation question your final answer line MUST be "
            f"`Answer: [{w0:.4f}, {l0:.4f}]` — a list of both horizontal values, not a single number."
        )
        if not self.no_output_vars:
            text += " Variables: " + "; ".join(var_parts) + "."

        overlay_image = None
        if not self.no_output_image and meshes:
            from cubercnn import vis as cubercnn_vis
            im_drawn_rgb, _, _ = cubercnn_vis.draw_scene_view(
                img_bgr, K, meshes,
                text=meshes_text,
                scale=img_bgr.shape[0],
                blend_weight=0.5,
                blend_weight_overlay=0.85,
            )
            if im_drawn_rgb.dtype != np.uint8:
                im_drawn_rgb = (np.clip(im_drawn_rgb, 0, 255)).astype(np.uint8)
            overlay_image = Image.fromarray(im_drawn_rgb)

        return ToolResult(value, text=text, image=overlay_image, variables=variables)
