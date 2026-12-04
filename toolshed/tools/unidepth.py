# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software without an express license agreement
# from NVIDIA CORPORATION is strictly prohibited.

"""
UniDepth V2 tool for RGB-to-metric depth and 3D points (`lpiccinelli-eth/UniDepth`).

Provides:
1. pointcloud_from_mask(image, mask): 3D point cloud inside a user mask (with valid-depth filter).
2. pointcloud_full(image): Full-scene 3D point cloud.
3. pointcloud_from_point(image, x, y): Single 3D point ``[[x,y,z]]`` at normalized (x,y).
4. estimate_depth_focal_length_px_intrinsics(image): Dense depth, focal length, intrinsics ``K``.
5. estimate_point_depth(image, x, y): Scalar depth at (x,y), plus focal length and ``K``.

``infer`` returns at least ``points``, ``depth``, ``intrinsics``; optional ``confidence`` (no ``mask``).

Install: ``install_tools/requirements/tool-unidepth.txt`` or
``pip install git+https://github.com/lpiccinelli-eth/UniDepth.git`` with a PyTorch CUDA extra index if needed.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_VAR_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch  # type: ignore

from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult

logger = logging.getLogger(__name__)

# Used when ``model_path`` is omitted in config (Hugging Face hub id or local directory).
DEFAULT_UNIDEPTH_MODEL = "lpiccinelli/unidepth-v2-vitl14"


class UniDepthTool(BaseTool):
    """UniDepth tool for mapping RGB images to 3D camera coordinates."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        pointcloud_save_dir: Optional[str] = None,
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
        self._pointcloud_save_dir = Path(pointcloud_save_dir).resolve() if pointcloud_save_dir else None

        load_path = model_path or DEFAULT_UNIDEPTH_MODEL

        logger.info("Loading UniDepth V2 from %s …", load_path)
        from unidepth.models import UniDepthV2  # type: ignore

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = UniDepthV2.from_pretrained(load_path).to(self._device)
        self._model.eval()
        logger.info("UniDepth model loaded on %s", self._device)

    def get_name(self) -> str:
        return "unidepth"

    @staticmethod
    def _focal_length_px_from_K(intrinsics: np.ndarray, width: int, height: int) -> float:
        """Mean focal length (pixels). Handles small ``fx,fy`` (normalized) vs pixel-scale ``K``."""
        K = np.asarray(intrinsics, dtype=np.float64)
        fx = float(K[0, 0])
        fy = float(K[1, 1]) if K.shape[0] > 1 else fx
        if max(abs(fx), abs(fy)) < 10.0:
            return (fx * width + fy * height) / 2.0
        return (fx + fy) / 2.0

    @staticmethod
    def _valid_pixels_from_depth(
        output: Dict[str, Any], depth_map: np.ndarray, h: int, w: int
    ) -> np.ndarray:
        """Return a boolean (H, W) mask: where depth is usable (UniDepth has no ``mask`` output).

        Rules:
        - ``True`` where ``depth`` is finite and **> 0** (metric depth).
        - If ``output`` contains ``confidence`` with shape ``(H, W)``, also require **> 0.05**.
        """
        valid = np.isfinite(depth_map) & (depth_map > 0)
        c = output.get("confidence")
        if isinstance(c, np.ndarray) and c.shape[:2] == (h, w):
            valid = valid & (np.asarray(c, dtype=np.float64) > 0.05)
        return valid

    def _pack_infer_dict(self, output: Dict[str, Any]) -> Dict[str, Any]:
        """Map UniDepth ``infer`` tensors to numpy: ``points`` (H,W,3), ``depth``/``confidence`` (H,W).

        Shapes from the model: ``points`` ``[1,3,H,W]``, ``depth``/``confidence`` ``[1,1,H,W]``,
        ``intrinsics`` ``[1,3,3]``. Do not use ``squeeze()`` on the full dict — it breaks ``points``.
        """
        result: Dict[str, Any] = {}
        for k, v in output.items():
            if not isinstance(v, torch.Tensor):
                result[k] = v
                continue
            t = v.detach().cpu()
            if k == "points":
                a = t[0].numpy()  # (3, H, W)
                result[k] = np.transpose(a, (1, 2, 0)).astype(np.float64)
            elif k in ("depth", "confidence"):
                result[k] = t[0, 0].numpy().astype(np.float64)
            elif k == "intrinsics":
                result[k] = t[0].numpy().astype(np.float64)
            else:
                result[k] = t[0].numpy() if t.shape[0] == 1 else t.numpy()
        return result

    def _infer_full(self, image: Image.Image) -> Dict[str, Any]:
        """Run UniDepth inference; typical keys: ``points``, ``depth``, ``intrinsics``, optional ``confidence``."""
        with torch.no_grad():
            # uint8 HWC → torch CHW; copy so tensor is writable (see PyTorch warning).
            arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            rgb = torch.from_numpy(arr).permute(2, 0, 1).to(self._device)
            output = self._model.infer(rgb)
        return self._pack_infer_dict(output)


    def _save_pointcloud_ply(self, coords_3d: np.ndarray, prefix: str = "pointcloud") -> Optional[str]:
        """Save point cloud to PLY file. Returns path if saved, else None."""
        if self._pointcloud_save_dir is None or len(coords_3d) == 0:
            return None
        self._pointcloud_save_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self._pointcloud_save_dir / f"{prefix}_{ts}.ply"
        n = len(coords_3d)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n")
            f.write("end_header\n")
            for i in range(n):
                f.write(f"{coords_3d[i, 0]:.6f} {coords_3d[i, 1]:.6f} {coords_3d[i, 2]:.6f}\n")
        logger.info("Saved point cloud to %s (%d points)", out_path, n)
        return str(out_path)

    @staticmethod
    def _resolve_image(image: Any) -> Image.Image:
        if not isinstance(image, Image.Image):
            try:
                image = Image.fromarray(image)  # type: ignore[arg-type]
            except Exception:
                raise TypeError(
                    "Unsupported image type for UniDepthTool; expected PIL.Image or numpy array."
                )
        return image

    def _resolve_output_var(self, output_var: Optional[str]) -> str:
        """Return variable name: always prefixed with tool name. Format: {tool_name}_{output_var or 'point_cloud'}."""
        suffix = "point_cloud"
        if output_var and str(output_var).strip():
            name = str(output_var).strip()
            if not _VAR_NAME_RE.match(name):
                raise ValueError(
                    f"output_var must be a valid identifier (letters, digits, underscore). Got: {output_var!r}"
                )
            suffix = name
        return f"{self.get_name()}_{suffix}"

    def _resolve_point_depth_var(self, output_var: Optional[str]) -> str:
        """Variable name for scalar depth at a point: {tool_name}_{output_var or 'point_depth'}."""
        suffix = "point_depth"
        if output_var and str(output_var).strip():
            name = str(output_var).strip()
            if not _VAR_NAME_RE.match(name):
                raise ValueError(
                    f"output_var must be a valid identifier (letters, digits, underscore). Got: {output_var!r}"
                )
            suffix = name
        return f"{self.get_name()}_{suffix}"

    def _resolve_from_point_var(self, output_var: Optional[str]) -> str:
        """Variable for single-point 3D query: {tool_name}_{output_var or 'from_point'}."""
        suffix = "from_point"
        if output_var and str(output_var).strip():
            name = str(output_var).strip()
            if not _VAR_NAME_RE.match(name):
                raise ValueError(
                    f"output_var must be a valid identifier (letters, digits, underscore). Got: {output_var!r}"
                )
            suffix = name
        return f"{self.get_name()}_{suffix}"

    @staticmethod
    def _resolve_mask(mask: Any) -> np.ndarray:
        """Resolve mask to boolean ndarray (H, W)."""
        try:
            import ray
            if isinstance(mask, ray.ObjectRef):
                mask = ray.get(mask)
        except ImportError:
            pass
        if not isinstance(mask, np.ndarray):
            try:
                mask = np.array(mask)
            except Exception:
                raise TypeError("mask must be numpy array or compatible")
        return mask.astype(bool)

    @tool_method
    def pointcloud_from_mask(
        self,
        image: Any,
        mask: Any,
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """Return 3D point cloud for the mask region only (intersect with valid-depth pixels).

        [[if:text]]Text output: Number of 3D points, and saved PLY path if pointcloud_save_dir is set.[[/if:text]]
        [[if:vars]]Stored variables: $output_var or $unidepth_point_cloud (Nx3)[[/if:vars]]

        Args:
            image (Image): RGB image (PIL or numpy).
            mask: Boolean mask (H, W), e.g. mask from Segmentation tool.
            output_var (str, optional): Custom variable name to store the point cloud. Use different names
                when extracting multiple objects (e.g. output_var="coffee_grinder_points").

        Returns:
            dict: {"point_cloud": [[x,y,z], ...], "num_points": N}
        """
        var_name = self._resolve_output_var(output_var)
        try:
            img = self._resolve_image(image)
            mask_arr = self._resolve_mask(mask)
            h, w = mask_arr.shape[:2]

            if (img.height, img.width) != (h, w):
                raise ValueError(
                    f"Mask shape {mask_arr.shape[:2]} must match image size ({img.height}, {img.width})"
                )

            output = self._infer_full(img)
            points_map = output["points"]
            depth_map = output["depth"]

            if points_map.shape[:2] != (h, w):
                raise ValueError(
                    f"unidepth output shape {points_map.shape[:2]} doesn't match mask {mask_arr.shape[:2]}"
                )

            valid_mask = self._valid_pixels_from_depth(output, depth_map, h, w)
            # Intersect user mask with valid-depth region
            region = mask_arr & valid_mask
            ys, xs = np.where(region)
            if len(ys) == 0:
                coords_3d = np.zeros((0, 3), dtype=np.float32)
                sampled_ys, sampled_xs = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
            else:
                coords_3d = points_map[ys, xs].astype(np.float32)
                sampled_ys, sampled_xs = ys, xs

            coords_list = coords_3d.tolist()
            variables = {} if self.no_output_vars else {var_name: coords_list}
            text = f"Extracted {len(coords_list)} 3D points from mask region."
            # saved_path = self._save_pointcloud_ply(coords_3d, prefix="pointcloud_from_mask")
            result_dict = {"point_cloud": coords_list, "num_points": len(coords_list)}
            # if saved_path:
            #     text += f" Saved to {saved_path}"
            #     result_dict["point_cloud_path"] = saved_path
            #     if not self.no_output_vars:
            #         variables[f"{var_name}_path"] = saved_path
            if not self.no_output_vars:
                text += f". Use ${var_name} to reference them."

            # Draw sampled points on image, colored by Z depth.
            # Use the full scene Z range as color scale so mask points are
            # comparable to the rest of the scene rather than auto-scaled.
            sampled_zs = coords_3d[:, 2] if len(coords_3d) > 0 else None
            if not self.no_output_image:
                scene_z = points_map[:, :, 2]
                finite_z = scene_z[np.isfinite(scene_z) & (scene_z > 0)]
                z_vmin = float(np.percentile(finite_z, 2)) if len(finite_z) > 0 else None
                z_vmax = float(np.percentile(finite_z, 98)) if len(finite_z) > 0 else None
            points_viz = None if self.no_output_image else self._draw_points_on_image(
                img.copy(), sampled_xs, sampled_ys, zs=sampled_zs,
                vmin=z_vmin, vmax=z_vmax,
            )

            return ToolResult(
                result_dict,
                text=text,
                image=points_viz,
                variables=variables,
            )
        except Exception as exc:
            logger.error("pointcloud_from_mask failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @tool_method
    def pointcloud_full(
        self,
        image: Any,
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """Return full-scene 3D point cloud (pixels with valid metric depth).

        [[if:text]]Text output: Number of 3D points, and saved PLY path if pointcloud_save_dir is set.[[/if:text]]
        [[if:vars]]Stored variables: $output_var or $unidepth_point_cloud (Nx3).[[/if:vars]]

        Args:
            image (Image): RGB image (PIL or numpy).
            output_var (str, optional): Custom variable name to store the point cloud.

        Returns:
            dict: {"point_cloud": [[x,y,z], ...], "num_points": N}
        """
        var_name = self._resolve_output_var(output_var)
        try:
            img = self._resolve_image(image)
            output = self._infer_full(img)
            points_map = output["points"]
            depth_map = output["depth"]
            h, w = points_map.shape[:2]
            valid_mask = self._valid_pixels_from_depth(output, depth_map, h, w)

            ys, xs = np.where(valid_mask)
            if len(ys) == 0:
                coords_3d = np.zeros((0, 3), dtype=np.float32)
            else:
                coords_3d = points_map[ys, xs].astype(np.float32)

            coords_list = coords_3d.tolist()
            variables = {} if self.no_output_vars else {var_name: coords_list}
            text = f"Extracted {len(coords_list)} 3D points from full image ({h}x{w})."
            # saved_path = self._save_pointcloud_ply(coords_3d, prefix="pointcloud_full")
            result_dict = {"point_cloud": coords_list, "num_points": len(coords_list)}
            # if saved_path:
            #     text += f" Saved to {saved_path}"
            #     result_dict["point_cloud_path"] = saved_path
            #     if not self.no_output_vars:
            #         variables[f"{var_name}_path"] = saved_path
            if not self.no_output_vars:
                text += f". Use ${var_name} to reference them."

            return ToolResult(
                result_dict,
                text=text,
                variables=variables,
            )
        except Exception as exc:
            logger.error("pointcloud_full failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @tool_method
    def pointcloud_from_point(
        self,
        image: Any,
        x: float,
        y: float,
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """3D position in the camera coordinate system for what unidepth sees at one image location.

        The values are the **metric 3D point** ``(x, y, z)`` (meters) assigned to pixel ``(px, py)``
        — i.e. the reconstructed surface sample along that viewing ray, in the same OpenCV-style
        camera frame as unidepth’s dense ``points`` map.

        **Coordinates:** ``x``, ``y`` are **normalized image coordinates** in ``[0, 1]``, with
        ``(0,0)`` at the top-left and ``(1,1)`` at the bottom-right; they map to pixel indices
        before lookup.

        The structured result includes ``point_3d`` as ``[x,y,z]`` and ``point_cloud`` as
        ``[[x,y,z]]`` (a single-sample point set in the same units).

        [[if:text]]Text output: 3D coordinates (m) and pixel index.[[/if:text]]
        [[if:image]]Visual output: RGB with the query point marked.[[/if:image]]
        [[if:vars]]Stored variables: ``$unidepth_{output_var or from_point}`` as ``[[x,y,z]]``.[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            x: Normalized horizontal coordinate in ``[0, 1]``.
            y: Normalized vertical coordinate in ``[0, 1]``.
            output_var: Optional suffix for the variable name (default stores as ``$unidepth_from_point``).

        Returns:
            dict: ``point_3d`` ``[x,y,z]`` or ``None`` if invalid; ``point_cloud`` ``[[x,y,z]]``;
            ``num_points`` 0 or 1; ``pixel_x``, ``pixel_y``, normalized coords.
        """
        var_name = self._resolve_from_point_var(output_var)
        try:
            img = self._resolve_image(image)
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"Coordinates ({x}, {y}) must be in range [0, 1]")

            w, h = img.size
            pixel_x = int(round(x * (w - 1)))
            pixel_y = int(round(y * (h - 1)))
            pixel_x = max(0, min(w - 1, pixel_x))
            pixel_y = max(0, min(h - 1, pixel_y))

            output = self._infer_full(img)
            points_map = output["points"]
            ph, pw = points_map.shape[:2]
            if (ph, pw) != (h, w):
                raise ValueError(
                    f"unidepth points shape {(ph, pw)} does not match image {(h, w)}"
                )

            depth_map = output["depth"]
            valid_m = self._valid_pixels_from_depth(output, depth_map, h, w)

            p3 = points_map[pixel_y, pixel_x].astype(np.float64)
            valid_here = bool(valid_m[pixel_y, pixel_x]) and np.all(np.isfinite(p3))

            if valid_here:
                pt_list = [float(p3[0]), float(p3[1]), float(p3[2])]
                cloud = [pt_list]
                text = (
                    f"unidepth 3D point at normalized ({x:.4f}, {y:.4f}) → pixel ({pixel_x}, {pixel_y}): "
                    f"[{pt_list[0]:.4f}, {pt_list[1]:.4f}, {pt_list[2]:.4f}] m (camera frame)."
                )
            else:
                pt_list = None
                cloud = []
                text = (
                    f"unidepth 3D point at pixel ({pixel_x}, {pixel_y}) is invalid "
                    f"(invalid depth or non-finite coordinates)."
                )

            result_dict: Dict[str, Any] = {
                "point_3d": pt_list,
                "point_cloud": cloud,
                "num_points": 1 if valid_here else 0,
                "pixel_x": pixel_x,
                "pixel_y": pixel_y,
                "normalized_x": float(x),
                "normalized_y": float(y),
            }

            variables: Dict[str, Any] = {}
            if not self.no_output_vars and valid_here:
                variables[var_name] = cloud
                text += f" Use ${var_name} to reference this 3D position (one row [[x,y,z]])."
            overlay = None
            if not self.no_output_image:
                xs = np.array([pixel_x], dtype=np.int64)
                ys = np.array([pixel_y], dtype=np.int64)
                r = max(3, int(0.005 * w))
                overlay = self._draw_points_on_image(img.copy(), xs, ys, radius=r, color="lime")

            return ToolResult(result_dict, text=text, image=overlay, variables=variables)
        except Exception as exc:
            logger.error("pointcloud_from_point failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @tool_method
    def estimate_focal_length_px(self, image: Any) -> ToolResult[Dict[str, Any]]:
        """Focal length in pixels from a single image (UniDepth; K used internally only).

        [[if:text]]Text output: focal_length_px.[[/if:text]]
        [[if:vars]]Stored variables: $focal_length_px[[/if:vars]]

        Args:
            image (Image): RGB image (PIL or numpy).

        Returns:
            dict: ``focal_length_px`` only.
        """
        try:
            img = self._resolve_image(image)
            output = self._infer_full(img)
            depth_map = output["depth"]
            intrinsics = np.asarray(output.get("intrinsics", np.eye(3)), dtype=np.float64)
            h, w = depth_map.shape[:2]

            focal_length_px = float(self._focal_length_px_from_K(intrinsics, w, h))

            result_dict: Dict[str, Any] = {"focal_length_px": focal_length_px}
            variables = {} if self.no_output_vars else {"focal_length_px": focal_length_px}
            text = f"focal_length_px: {focal_length_px:.1f}"
            if not self.no_output_vars:
                text += " (use $focal_length_px)"

            return ToolResult(result_dict, text=text, image=None, variables=variables)
        except Exception as exc:
            logger.error("estimate_depth_focal_length_px_intrinsics failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    # @tool_method
    def estimate_point_depth(
        self,
        image: Any,
        x: float,
        y: float,
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """Metric depth (meters along the viewing ray) at normalized image coordinates.

        ``x`` and ``y`` are in ``[0, 1]``: horizontal left→right, vertical top→bottom of the image.
        unidepth’s value at ``depth[py, px]`` is the **depth** at that pixel. Also returns camera
        **focal length** (px) and **intrinsics** ``K`` (3×3), consistent with :meth:`estimate_depth`.

        [[if:text]]Text output: Depth at the point (m), focal length, intrinsics summary.[[/if:text]]
        [[if:image]]Visual output: RGB with the query point marked.[[/if:image]]
        [[if:vars]]Stored variables: $unidepth_{output_var or point_depth} (scalar m), $focal_length_px, $intrinsics[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            x: Normalized horizontal coordinate in [0, 1] (left → right).
            y: Normalized vertical coordinate in [0, 1] (top → bottom).
            output_var: Optional suffix for the scalar depth variable (default ``point_depth`` → ``$unidepth_point_depth``).

        Returns:
            dict: point_depth_m, focal_length_px, intrinsics (3×3 list), width, height, pixel_x, pixel_y.
        """
        var_name = self._resolve_point_depth_var(output_var)
        try:
            img = self._resolve_image(image)
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"Coordinates ({x}, {y}) must be in range [0, 1]")

            w, h = img.size
            pixel_x = int(round(x * (w - 1)))
            pixel_y = int(round(y * (h - 1)))
            pixel_x = max(0, min(w - 1, pixel_x))
            pixel_y = max(0, min(h - 1, pixel_y))

            output = self._infer_full(img)
            depth_map = output["depth"]
            intrinsics = np.asarray(output.get("intrinsics", np.eye(3)), dtype=np.float64)
            dh, dw = depth_map.shape[:2]
            if (dh, dw) != (h, w):
                raise ValueError(f"Depth map shape {(dh, dw)} does not match image {(h, w)}")

            focal_length_px = self._focal_length_px_from_K(intrinsics, w, h)

            valid_m = self._valid_pixels_from_depth(output, depth_map, h, w)

            d = float(depth_map[pixel_y, pixel_x])
            valid_here = bool(valid_m[pixel_y, pixel_x]) and np.isfinite(d) and d > 0

            result_dict: Dict[str, Any] = {
                "point_depth_m": d if valid_here else None,
                "focal_length_px": float(focal_length_px),
                "intrinsics": np.round(intrinsics, 6).tolist(),
                "width": w,
                "height": h,
                "pixel_x": pixel_x,
                "pixel_y": pixel_y,
                "normalized_x": float(x),
                "normalized_y": float(y),
            }

            variables: Dict[str, Any] = {}
            if not self.no_output_vars:
                variables[var_name] = d if valid_here else None
                variables["focal_length_px"] = float(focal_length_px)
                variables["intrinsics"] = np.round(intrinsics, 6).tolist()

            k_list = np.round(intrinsics, 6).tolist()
            k_json = json.dumps(k_list, separators=(",", ":"))
            if valid_here:
                text = (
                    f"unidepth depth at normalized ({x:.4f}, {y:.4f}) → pixel ({pixel_x}, {pixel_y}): "
                    f"{d:.4f} m. Focal length: {focal_length_px:.1f} px. Intrinsics K (3x3): {k_json}"
                )
            else:
                text = (
                    f"unidepth depth at pixel ({pixel_x}, {pixel_y}) is invalid or non-finite "
                    f"(invalid depth/NaN). Focal length: {focal_length_px:.1f} px. Intrinsics K (3x3): {k_json}"
                )
            if not self.no_output_vars:
                text += f" Use ${var_name} (meters), $focal_length_px, $intrinsics."

            overlay = None
            if not self.no_output_image:
                xs = np.array([pixel_x], dtype=np.int64)
                ys = np.array([pixel_y], dtype=np.int64)
                r = max(3, int(0.005 * w))
                overlay = self._draw_points_on_image(img.copy(), xs, ys, radius=r, color="lime")

            return ToolResult(result_dict, text=text, image=overlay, variables=variables)
        except Exception as exc:
            logger.error("estimate_point_depth failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)


    @staticmethod
    def _draw_points_on_image(
        image: Image.Image,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: Optional[np.ndarray] = None,
        radius: int = 0.5,
        color: str = "lime",
        colormap: str = "turbo",
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
    ) -> Optional[Image.Image]:
        """Draw 2D point coordinates on image, optionally colored by Z depth via colormap.

        vmin/vmax pin the color scale to a global range (e.g. full scene Z extent).
        If omitted, the 2%/98% percentile of zs is used as the range.
        """
        if len(xs) == 0 or len(ys) == 0:
            return None
        overlay = image.convert("RGB")
        draw = ImageDraw.Draw(overlay)

        if zs is not None and len(zs) > 0:
            import matplotlib.cm as cm
            from matplotlib.colors import Normalize
            z_arr = np.asarray(zs, dtype=np.float64)
            finite = np.isfinite(z_arr)
            if vmin is None:
                vmin = float(np.percentile(z_arr[finite], 2)) if finite.any() else 0.0
            if vmax is None:
                vmax = float(np.percentile(z_arr[finite], 98)) if finite.any() else 1.0
            if vmax == vmin:
                vmax = vmin + 1.0
            norm = Normalize(vmin=vmin, vmax=vmax)
            cmap = cm.get_cmap(colormap)
            point_colors: List[Any] = [
                (int(r * 255), int(g * 255), int(b * 255))
                for r, g, b, _ in cmap(norm(z_arr))
            ]
        else:
            point_colors = [color] * len(xs)

        for xi, yi, c in zip(xs.tolist(), ys.tolist(), point_colors):
            draw.ellipse(
                (xi - radius, yi - radius, xi + radius, yi + radius),
                fill=c,
                outline=c,
            )
        return overlay

    @staticmethod
    def _create_depth_visualization(
        original_image: Image.Image,
        depth_map: np.ndarray,
        colormap: str = "turbo",
    ) -> Image.Image:
        """Create a colorized depth visualization image from a depth map."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.cm as cm
            from matplotlib.colors import Normalize
        except ImportError:
            logger.warning("matplotlib not found, skipping depth visualization")
            return original_image

        valid = depth_map[~np.isnan(depth_map) & ~np.isinf(depth_map)]
        vmin = float(np.percentile(valid, 1)) if len(valid) > 0 else 0
        vmax = float(np.percentile(valid, 99)) if len(valid) > 0 else 1

        cmap = cm.get_cmap(colormap)
        norm = Normalize(vmin=vmin, vmax=vmax)
        colored = cmap(norm(depth_map))
        rgb = (colored[:, :, :3] * 255).astype(np.uint8)
        return Image.fromarray(rgb)
