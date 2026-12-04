# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software without an express license agreement
# from NVIDIA CORPORATION is strictly prohibited.

"""
MoGe tool for RGB-to-3D and depth using Microsoft MoGe2.

Provides:
1. pointcloud_from_mask(image, mask): Return 3D point cloud for mask region only.
2. pointcloud_full(image): Return full-scene 3D point cloud.
3. pointcloud_from_point(image, x, y): 3D position in the camera frame for the visible surface
   along the ray through one normalized image location (returned as a one-row ``[[x,y,z]]``).
4. estimate_depth(image): Estimate per-pixel depth map (metric scale).
5. estimate_point_depth(image, x, y): Metric depth at normalized (x, y), plus focal and intrinsics.

MoGe output: points (H,W,3), depth (H,W), normal (H,W,3), mask (H,W), intrinsics (3,3).
All in OpenCV camera frame. Depth and points are in metric scale.

NOTE: Requires the moge package. Install via: pip install git+https://github.com/microsoft/MoGe.git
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

class MoGeTool(BaseTool):
    """MoGe2 tool for mapping RGB images to 3D camera coordinates."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        num_tokens: int = 3600,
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
        self._num_tokens = num_tokens
        self._pointcloud_save_dir = Path(pointcloud_save_dir).resolve() if pointcloud_save_dir else None

        load_path = model_path

        logger.info("Loading MoGe model from %s …", load_path)
        from moge.model.v2 import MoGeModel  # type: ignore

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = MoGeModel.from_pretrained(load_path).to(self._device)
        logger.info("MoGe model loaded on %s", self._device)

    def get_name(self) -> str:
        return "moge"

    def _infer_full(self, image: Image.Image) -> Dict[str, np.ndarray]:
        """Run MoGe inference and return full output: points, depth, normal, mask, intrinsics."""
        with torch.no_grad():
            rgb = torch.from_numpy(
                np.array(image.convert("RGB"), dtype=np.float32) / 255.0
            ).permute(2, 0, 1).unsqueeze(0).to(self._device)
            output = self._model.infer(rgb, num_tokens=self._num_tokens)
        result = {}
        for k, v in output.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.squeeze().detach().cpu().numpy()
            else:
                result[k] = v
        return result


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
                    "Unsupported image type for MoGeTool; expected PIL.Image or numpy array."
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
        """Return 3D point cloud for the mask region only (filtered by MoGe valid_mask).

        [[if:text]]Text output: Number of 3D points, and saved PLY path if pointcloud_save_dir is set.[[/if:text]]
        [[if:vars]]Stored variables: $output_var or $moge_point_cloud (Nx3)[[/if:vars]]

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
            valid_mask = output.get("mask", np.ones((h, w), dtype=bool))
            if isinstance(valid_mask, np.ndarray):
                valid_mask = valid_mask.astype(bool)

            if points_map.shape[:2] != (h, w):
                raise ValueError(
                    f"MoGe output shape {points_map.shape[:2]} doesn't match mask {mask_arr.shape[:2]}"
                )

            # Intersect user mask with MoGe valid_mask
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
        """Return full-scene 3D point cloud (only valid pixels per MoGe mask).

        [[if:text]]Text output: Number of 3D points, and saved PLY path if pointcloud_save_dir is set.[[/if:text]]
        [[if:vars]]Stored variables: $output_var or $moge_point_cloud (Nx3).[[/if:vars]]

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
            valid_mask = output.get("mask", np.ones_like(points_map[..., 0], dtype=bool))
            if isinstance(valid_mask, np.ndarray):
                valid_mask = valid_mask.astype(bool)
            h, w = points_map.shape[:2]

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
        """3D position in the camera coordinate system for what MoGe sees at one image location.

        The values are the **metric 3D point** ``(x, y, z)`` (meters) assigned to pixel ``(px, py)``
        — i.e. the reconstructed surface sample along that viewing ray, in the same OpenCV-style
        camera frame as MoGe’s dense ``points`` map.

        **Coordinates:** ``x``, ``y`` are **normalized image coordinates** in ``[0, 1]``, with
        ``(0,0)`` at the top-left and ``(1,1)`` at the bottom-right; they map to pixel indices
        before lookup.

        The structured result includes ``point_3d`` as ``[x,y,z]`` and ``point_cloud`` as
        ``[[x,y,z]]`` (a single-sample point set in the same units).

        [[if:text]]Text output: 3D coordinates (m) and pixel index.[[/if:text]]
        [[if:image]]Visual output: RGB with the query point marked.[[/if:image]]
        [[if:vars]]Stored variables: ``$moge_{output_var or from_point}`` as ``[[x,y,z]]``.[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            x: Normalized horizontal coordinate in ``[0, 1]``.
            y: Normalized vertical coordinate in ``[0, 1]``.
            output_var: Optional suffix for the variable name (default stores as ``$moge_from_point``).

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
                    f"MoGe points shape {(ph, pw)} does not match image {(h, w)}"
                )

            valid_m = output.get("mask", np.ones((h, w), dtype=bool))
            if isinstance(valid_m, np.ndarray):
                valid_m = valid_m.astype(bool)
            else:
                valid_m = np.ones((h, w), dtype=bool)

            p3 = points_map[pixel_y, pixel_x].astype(np.float64)
            valid_here = bool(valid_m[pixel_y, pixel_x]) and np.all(np.isfinite(p3))

            if valid_here:
                pt_list = [float(p3[0]), float(p3[1]), float(p3[2])]
                cloud = [pt_list]
                text = (
                    f"MoGe 3D point at normalized ({x:.4f}, {y:.4f}) → pixel ({pixel_x}, {pixel_y}): "
                    f"[{pt_list[0]:.4f}, {pt_list[1]:.4f}, {pt_list[2]:.4f}] m (camera frame)."
                )
            else:
                pt_list = None
                cloud = []
                text = (
                    f"MoGe 3D point at pixel ({pixel_x}, {pixel_y}) is invalid "
                    f"(mask or non-finite coordinates)."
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
        """Focal length in pixels from a single image (MoGe2; intrinsics used internally only).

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
            intrinsics = output.get("intrinsics", np.eye(3))
            h, w = depth_map.shape[:2]

            fx = float(intrinsics[0, 0])
            fy = float(intrinsics[1, 1]) if intrinsics.shape[0] > 1 else fx
            focal_length_px = (fx * w + fy * h) / 2.0
            if focal_length_px < 10:
                focal_length_px = max(fx, fy) if max(fx, fy) > 10 else w

            focal_float = float(focal_length_px)
            result_dict: Dict[str, Any] = {"focal_length_px": focal_float}
            variables = {} if self.no_output_vars else {"focal_length_px": focal_float}
            text = f"focal_length_px: {focal_float:.1f}"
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
        MoGe’s value at ``depth[py, px]`` is the **depth** at that pixel. Also returns camera
        **focal length** (px) and **intrinsics** ``K`` (3×3), consistent with :meth:`estimate_depth`.

        [[if:text]]Text output: Depth at the point (m), focal length, intrinsics summary.[[/if:text]]
        [[if:image]]Visual output: RGB with the query point marked.[[/if:image]]
        [[if:vars]]Stored variables: $moge_{output_var or point_depth} (scalar m), $focal_length_px, $intrinsics[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            x: Normalized horizontal coordinate in [0, 1] (left → right).
            y: Normalized vertical coordinate in [0, 1] (top → bottom).
            output_var: Optional suffix for the scalar depth variable (default ``point_depth`` → ``$moge_point_depth``).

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
            intrinsics = output.get("intrinsics", np.eye(3))
            dh, dw = depth_map.shape[:2]
            if (dh, dw) != (h, w):
                raise ValueError(f"Depth map shape {(dh, dw)} does not match image {(h, w)}")

            fx = float(intrinsics[0, 0])
            fy = float(intrinsics[1, 1]) if intrinsics.shape[0] > 1 else fx
            focal_length_px = (fx * w + fy * h) / 2.0
            if focal_length_px < 10:
                focal_length_px = max(fx, fy) if max(fx, fy) > 10 else w

            valid_m = output.get("mask", np.ones((h, w), dtype=bool))
            if isinstance(valid_m, np.ndarray):
                valid_m = valid_m.astype(bool)
            else:
                valid_m = np.ones((h, w), dtype=bool)

            d = float(depth_map[pixel_y, pixel_x])
            valid_here = bool(valid_m[pixel_y, pixel_x]) and np.isfinite(d) and d > 0

            result_dict: Dict[str, Any] = {
                "point_depth_m": d if valid_here else None,
                "focal_length_px": float(focal_length_px),
                "intrinsics": intrinsics.tolist(),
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
                variables["intrinsics"] = intrinsics.tolist()

            k_list = np.asarray(intrinsics, dtype=np.float64).round(6).tolist()
            k_json = json.dumps(k_list, separators=(",", ":"))
            if valid_here:
                text = (
                    f"MoGe depth at normalized ({x:.4f}, {y:.4f}) → pixel ({pixel_x}, {pixel_y}): "
                    f"{d:.4f} m. Focal length: {focal_length_px:.1f} px. Intrinsics K (3x3): {k_json}"
                )
            else:
                text = (
                    f"MoGe depth at pixel ({pixel_x}, {pixel_y}) is invalid or non-finite "
                    f"(mask/NaN). Focal length: {focal_length_px:.1f} px. Intrinsics K (3x3): {k_json}"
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
