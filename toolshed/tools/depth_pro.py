# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
Depth Estimation tool using Apple's ml-depth-pro model.

Provides:
1. pointcloud_from_mask(image, mask): Return 3D point cloud for mask region only.
2. pointcloud_full(image): Return full-scene 3D point cloud.
3. pointcloud_from_point(image, x, y): 3D position in the camera frame for the surface sample
   at one normalized image location (one row ``[[x,y,z]]``), from depth + pinhole unprojection.
4. estimate_depth(image): Estimate per-pixel depth map (metric scale).
5. estimate_point_depth(image, x, y): Metric depth at normalized (x, y), plus focal length and intrinsics K.

The image argument can be either a PIL.Image.Image object or a Ray
ObjectRef pointing to one (to avoid large argument copies between Ray
workers).

NOTE: This implementation expects the depth_pro package to be installed.
The actor must request at least one GPU when configured via toolshed's
`tool_configs`.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

_VAR_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult

# Heavy dependencies - imported directly since tools are only instantiated
# inside Ray actors running in tool-specific conda environments where
# dependencies are guaranteed to be available.
import depth_pro  # type: ignore
from depth_pro.depth_pro import (
    DepthProConfig,
    DEFAULT_MONODEPTH_CONFIG_DICT,
)
import torch  # type: ignore

logger = logging.getLogger(__name__)


def _find_toolshed_root() -> str:
    """Find toolshed root from package location."""
    import toolshed
    return os.path.dirname(os.path.dirname(os.path.abspath(toolshed.__file__)))


class DepthEstimatorTool(BaseTool):
    """Depth estimation tool using ml-depth-pro (Apple Depth Pro)."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        pointcloud_save_dir: Optional[str] = None,
        no_output_image: bool = False,
        no_output_vars: bool = False,
        exclude_methods: list[str] = None,
        exclude_behavior: str = "warn",
    ) -> None:
        """Initialize the depth estimation tool.

        Args:
            checkpoint_path: Optional path to the depth_pro checkpoint. If not provided,
                will look for it in standard locations.
            pointcloud_save_dir: Optional directory to save point clouds as PLY files.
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
        self._pointcloud_save_dir = Path(pointcloud_save_dir).resolve() if pointcloud_save_dir else None

        # Resolve checkpoint path
        if checkpoint_path is None:
            # Default: use checkpoints/depth_pro.pt relative to toolshed root
            toolshed_root = _find_toolshed_root()
            checkpoint_path = os.path.join(toolshed_root, "checkpoints", "depth_pro.pt")
        else:
            # Expand user home directory and resolve relative paths
            checkpoint_path = os.path.expanduser(checkpoint_path)
            if not os.path.isabs(checkpoint_path):
                toolshed_root = _find_toolshed_root()
                checkpoint_path = os.path.join(toolshed_root, checkpoint_path)
        
        # Validate checkpoint exists
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Depth checkpoint not found: {checkpoint_path}\n"
                "Download from: https://github.com/apple/ml-depth-pro"
            )

        # Load the model
        logger.info("Loading depth estimation model …")

        config = DepthProConfig(
            patch_encoder_preset=DEFAULT_MONODEPTH_CONFIG_DICT.patch_encoder_preset,
            image_encoder_preset=DEFAULT_MONODEPTH_CONFIG_DICT.image_encoder_preset,
            decoder_features=DEFAULT_MONODEPTH_CONFIG_DICT.decoder_features,
            use_fov_head=DEFAULT_MONODEPTH_CONFIG_DICT.use_fov_head,
            fov_encoder_preset=DEFAULT_MONODEPTH_CONFIG_DICT.fov_encoder_preset,
            checkpoint_uri=checkpoint_path,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model, self._transform = depth_pro.create_model_and_transforms(
            config=config,
            device=device,
            precision=torch.float32,
        )
        self._model.eval()
        logger.info("Depth model loaded on %s", device)

    # ------------------------------------------------------------------
    # BaseTool interface
    # ------------------------------------------------------------------
    def get_name(self) -> str:
        return "depth_pro"

    # ------------------------------------------------------------------
    # Internal helpers for point cloud
    # ------------------------------------------------------------------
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
        """Variable name for single-point cloud ``[[x,y,z]]``: {tool_name}_{output_var or 'from_point'}."""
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
    def _intrinsics_from_focal(focal_length_px: float, width: int, height: int) -> np.ndarray:
        """Pinhole K consistent with _compute_point_cloud (fx=fy, principal at image center)."""
        cx = width / 2.0
        cy = height / 2.0
        fx = float(focal_length_px)
        return np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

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

    @staticmethod
    def _compute_point_cloud(
        depth_map: np.ndarray,
        focal_length_px: float,
        width: int,
        height: int,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert depth map to 3D point cloud. Optionally filter by mask.

        Args:
            depth_map: 2D numpy array containing depth values in meters
            focal_length_px: Focal length of the camera in pixels
            width: Width of the image in pixels
            height: Height of the image in pixels
            mask: Optional boolean mask (H, W). If provided, only return points where mask is True.

        Returns:
            (points, xs, ys): ``points`` is (N, 3) camera-frame XYZ; ``xs``, ``ys`` are pixel column/row
            indices for each kept point (for overlay visualization).
        """
        v, u = np.mgrid[0:height, 0:width]
        cx = width / 2
        cy = height / 2
        x = (u - cx) / focal_length_px * depth_map
        y = (v - cy) / focal_length_px * depth_map
        z = depth_map
        points = np.stack((x.flatten(), y.flatten(), z.flatten()), axis=-1)

        valid_mask = (
            ~np.isnan(points).any(axis=1)
            & ~np.isinf(points).any(axis=1)
            & (points[:, 2] > 0)
            & (points[:, 2] < 100)
        )
        if mask is not None:
            valid_mask &= mask.flatten()
        points = points[valid_mask]
        xs = u.flatten()[valid_mask].astype(np.int64)
        ys = v.flatten()[valid_mask].astype(np.int64)
        return points.astype(np.float32), xs, ys

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------
    @tool_method
    def pointcloud_from_mask(
        self,
        image: Any,
        mask: Any,
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """Return 3D point cloud for the mask region only.

        [[if:text]]Text output: Number of 3D points, and saved PLY path if pointcloud_save_dir is set.[[/if:text]]
        [[if:image]]Visual output: RGB with sampled mask pixels marked (same style as MoGe pointcloud_from_mask).[[/if:image]]
        [[if:vars]]Stored variables: $output_var or $depth_pro_point_cloud (Nx3)[[/if:vars]]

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

            depth_result = self.estimate_depth(image).value
            depth_map = depth_result["depth_map"]
            focal_length_px = depth_result["focal_length_px"]
            width = depth_result["width"]
            height = depth_result["height"]

            coords_3d, sampled_xs, sampled_ys = self._compute_point_cloud(
                depth_map, focal_length_px, width, height, mask=mask_arr
            )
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

            points_viz = None
            if not self.no_output_image:
                points_viz = DepthEstimatorTool._draw_points_on_image(
                    img.copy(), sampled_xs, sampled_ys
                )

            return ToolResult(result_dict, text=text, image=points_viz, variables=variables)
        except Exception as exc:
            logger.error("pointcloud_from_mask failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @tool_method
    def pointcloud_full(
        self,
        image: Any,
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """Return full-scene 3D point cloud.

        [[if:text]]Text output: Number of 3D points, and saved PLY path if pointcloud_save_dir is set.[[/if:text]]
        [[if:vars]]Stored variables: $output_var or $depth_pro_point_cloud (Nx3)[[/if:vars]]

        Args:
            image (Image): RGB image (PIL or numpy).
            output_var (str, optional): Custom variable name to store the point cloud.

        Returns:
            dict: {"point_cloud": [[x,y,z], ...], "num_points": N}
        """
        var_name = self._resolve_output_var(output_var)
        try:
            depth_result = self.estimate_depth(image).value
            depth_map = depth_result["depth_map"]
            focal_length_px = depth_result["focal_length_px"]
            width = depth_result["width"]
            height = depth_result["height"]

            coords_3d, _, _ = self._compute_point_cloud(
                depth_map, focal_length_px, width, height, mask=None
            )
            coords_list = coords_3d.tolist()

            variables = {} if self.no_output_vars else {var_name: coords_list}
            text = f"Extracted {len(coords_list)} 3D points from full image ({height}x{width})."
            # saved_path = self._save_pointcloud_ply(coords_3d, prefix="pointcloud_full")
            result_dict = {"point_cloud": coords_list, "num_points": len(coords_list)}
            # if saved_path:
            #     text += f" Saved to {saved_path}"
            #     result_dict["point_cloud_path"] = saved_path
            #     if not self.no_output_vars:
            #         variables[f"{var_name}_path"] = saved_path
            if not self.no_output_vars:
                text += f". Use ${var_name} to reference them."

            return ToolResult(result_dict, text=text, variables=variables)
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
        """3D position in the camera coordinate system at one image location (depth + pinhole model).

        Depth Pro predicts a **metric depth** at each pixel; this method unprojects that depth to
        **(X, Y, Z)** in meters using the same pinhole geometry as :meth:`_compute_point_cloud`:
        principal point at the image center, ``fx = fy = focal_length_px``.

        **Coordinates:** ``x``, ``y`` are **normalized image coordinates** in ``[0, 1]``, with
        ``(0,0)`` at the top-left and ``(1,1)`` at the bottom-right.

        The structured result includes ``point_3d`` as ``[X,Y,Z]`` and ``point_cloud`` as
        ``[[X,Y,Z]]`` (a single-sample point set).

        [[if:text]]Text output: 3D coordinates (m) and pixel index.[[/if:text]]
        [[if:image]]Visual output: RGB with the query point marked.[[/if:image]]
        [[if:vars]]Stored variables: ``$depth_pro_{output_var or from_point}`` as ``[[x,y,z]]``.[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            x: Normalized horizontal coordinate in ``[0, 1]``.
            y: Normalized vertical coordinate in ``[0, 1]``.
            output_var: Optional suffix for the variable name (default ``$depth_pro_from_point``).

        Returns:
            dict: ``point_3d`` ``[x,y,z]`` or ``None`` if invalid; ``point_cloud`` ``[[x,y,z]]``;
            ``num_points`` 0 or 1; ``pixel_x``, ``pixel_y``, normalized coords.
        """
        var_name = self._resolve_from_point_var(output_var)
        try:
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"Coordinates ({x}, {y}) must be in range [0, 1]")

            img = self._resolve_image(image)
            img_array = np.array(img.convert("RGB"))
            height, width = img_array.shape[:2]
            pixel_x = max(0, min(width - 1, int(round(x * (width - 1)))))
            pixel_y = max(0, min(height - 1, int(round(y * (height - 1)))))

            img_tensor = self._transform(img_array)
            if img_tensor.dim() == 3:
                img_tensor = img_tensor.unsqueeze(0)

            with torch.no_grad():
                prediction = self._model.infer(img_tensor, f_px=None)

            depth_map = prediction["depth"].cpu().numpy()
            focal_length_px = prediction["focallength_px"]
            if isinstance(focal_length_px, torch.Tensor):
                focal_length_px = focal_length_px.item()
            focal_length_px = float(focal_length_px)

            dh, dw = depth_map.shape[:2]
            if (dh, dw) != (height, width):
                raise ValueError(
                    f"Depth map shape {(dh, dw)} does not match image {(height, width)}"
                )

            z = float(depth_map[pixel_y, pixel_x])
            cx = width / 2.0
            cy = height / 2.0
            f = focal_length_px
            valid_here = (
                np.isfinite(z)
                and z > 0
                and z < 100
                and f > 0
            )

            if valid_here:
                x_cam = (pixel_x - cx) / f * z
                y_cam = (pixel_y - cy) / f * z
                pt_list = [float(x_cam), float(y_cam), float(z)]
                cloud = [pt_list]
                text = (
                    f"3D point at normalized ({x:.4f}, {y:.4f}) → pixel ({pixel_x}, {pixel_y}): "
                    f"[{pt_list[0]:.4f}, {pt_list[1]:.4f}, {pt_list[2]:.4f}] m (camera frame, from depth unprojection)."
                )
            else:
                pt_list = None
                cloud = []
                text = (
                    f"3D point at pixel ({pixel_x}, {pixel_y}) is invalid "
                    f"(non-finite depth or out of valid range)."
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
                r = max(3, int(0.005 * width))
                overlay = DepthEstimatorTool._draw_points_on_image(
                    img.copy(), xs, ys, radius=r, color="lime"
                )

            return ToolResult(result_dict, text=text, image=overlay, variables=variables)
        except Exception as exc:
            logger.error("pointcloud_from_point failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    # @tool_method
    # def get_depth_with_pointcloud(self, image: Any) -> ToolResult[Dict[str, Any]]:
    #     """Estimate depth and generate 3D point cloud (legacy; prefer pointcloud_full).

    #     Returns depth_map, focal_length_px, point_cloud, width, height for backward compatibility.
    #     """
    #     try:
    #         depth_result = self.estimate_depth(image).value
    #         depth_map = depth_result["depth_map"]
    #         focal_length_px = depth_result["focal_length_px"]
    #         width = depth_result["width"]
    #         height = depth_result["height"]

    #         coords_3d, _, _ = self._compute_point_cloud(
    #             depth_map, focal_length_px, width, height, mask=None
    #         )
    #         point_cloud = coords_3d  # numpy array

    #         result_dict = {
    #             **depth_result,
    #             "point_cloud": point_cloud,
    #         }
    #         variables = {} if self.no_output_vars else {
    #             "depth_map": depth_map,
    #             "point_cloud": point_cloud.tolist(),
    #             "focal_length_px": float(focal_length_px),
    #         }
    #         text = f"Generated {width}x{height} depth map and {len(point_cloud):,} 3D points."
    #         if not self.no_output_vars:
    #             text += " Use $depth_map, $point_cloud, $focal_length_px."

    #         img = self._resolve_image(image)
    #         depth_viz = None if self.no_output_image else self._create_depth_visualization(img, depth_map)

    #         return ToolResult(result_dict, text=text, image=depth_viz, variables=variables)
    #     except Exception as exc:
    #         logger.error("estimate_depth_with_pointcloud failed: %s", exc)
    #         return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @tool_method
    def estimate_focal_length_px(self, image) -> ToolResult[Dict[str, Any]]:
        """Focal length in pixels from a single image (Depth Pro; depth used internally only).

        [[if:text]]Text output: focal_length_px.[[/if:text]]
        [[if:vars]]Stored variables: $focal_length_px[[/if:vars]]

        Args:
            image (Image): Image to analyze.

        Returns:
            dict: ``focal_length_px`` only.
        """
        img = self._resolve_image(image)

        img_array = np.array(img.convert("RGB"))
        height, width = img_array.shape[:2]

        img_tensor = self._transform(img_array)
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)

        with torch.no_grad():
            prediction = self._model.infer(img_tensor, f_px=None)

        focal_length_px = prediction["focallength_px"]
        if isinstance(focal_length_px, torch.Tensor):
            focal_length_px = focal_length_px.item()
        focal_float = float(focal_length_px)

        result_dict: Dict[str, Any] = {"focal_length_px": focal_float}
        variables = {} if self.no_output_vars else {"focal_length_px": focal_float}
        text = f"focal_length_px: {focal_float:.1f}"
        if not self.no_output_vars:
            text += " (use $focal_length_px)"

        return ToolResult(result_dict, text=text, image=None, variables=variables)


    def estimate_depth(self, image) -> ToolResult[Dict[str, Any]]:
        """Estimate depth map from a single image.

        [[if:text]]Text output: Summary of depth estimation including image dimensions, focal length, and depth statistics.[[/if:text]]
        [[if:image]]Visual output: A colorized depth map visualization where closer objects appear cooler (blue/purple) and distant objects appear warmer (red/yellow).[[/if:image]]
        [[if:vars]]Stored variables: $depth_map: 2D array of depth values in meters, $focal_length_px: Estimated focal length in pixels[[/if:vars]]

        Args:
            image (Image): Image to analyze for depth estimation.

        Returns:
            dict: Dictionary containing:
                - depth_map: 2D numpy array of depth values in meters
                - focal_length_px: Estimated focal length in pixels
                - width: Image width in pixels
                - height: Image height in pixels
        """
        img = self._resolve_image(image)
        
        # Convert PIL image to numpy array (RGB)
        img_array = np.array(img.convert('RGB'))
        height, width = img_array.shape[:2]
        
        # Transform the image for the model
        img_tensor = self._transform(img_array)
        
        # Add batch dimension if needed
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        
        # Run inference
        with torch.no_grad():
            # The model is already on the correct device
            prediction = self._model.infer(img_tensor, f_px=None)
            
        # Extract results
        depth_map = prediction["depth"].cpu().numpy()
        focal_length_px = prediction["focallength_px"]
        
        # Convert focal length to float if it's a tensor
        if isinstance(focal_length_px, torch.Tensor):
            focal_length_px = focal_length_px.item()
        
        # Create visualization only if not suppressed
        depth_viz = None if self.no_output_image else self._create_depth_visualization(img, depth_map)
        
        # Calculate depth statistics for the text description
        valid_depths = depth_map[~np.isnan(depth_map) & ~np.isinf(depth_map)]
        if len(valid_depths) > 0:
            min_depth = float(np.min(valid_depths))
            max_depth = float(np.max(valid_depths))
            mean_depth = float(np.mean(valid_depths))
            depth_stats_text = f" Depth range: {min_depth:.2f}m to {max_depth:.2f}m (mean: {mean_depth:.2f}m)."
        else:
            depth_stats_text = ""
        
        result_dict = {
            "depth_map": depth_map,
            "focal_length_px": float(focal_length_px),
            "width": width,
            "height": height
        }
        
        # Prepare variables only if not suppressed
        variables = {} if self.no_output_vars else {"depth_map": depth_map, "focal_length_px": float(focal_length_px)}
        
        # Adjust text based on whether variables are suppressed
        text = f"Estimated depth map for {width}x{height} image. Focal length: {focal_length_px:.1f}px.{depth_stats_text}"
        if not self.no_output_vars:
            text += f" Use $depth_map (numpy array, {height}x{width}) to reference the depth data and $focal_length_px (float) to reference the focal length."
        
        return ToolResult(
            result_dict,  # The actual value for code execution
            text=text,
            image=depth_viz,  # Will be None if no_output_image is True
            variables=variables
        )

    # @tool_method
    def estimate_point_depth(
        self,
        image: Any,
        x: float,
        y: float,
        output_var: Optional[str] = None,
    ) -> ToolResult[Dict[str, Any]]:
        """Metric depth at normalized image coordinates (same convention as ``sam2.segment_from_point``).

        Runs Depth Pro once, samples ``depth_map[py, px]`` in meters. Returns ``focal_length_px`` and a 3×3
        intrinsics matrix **K** (fx=fy, principal point at image center), consistent with :meth:`_compute_point_cloud`.

        [[if:text]]Text output: Depth at the point (m), focal length, intrinsics K as JSON.[[/if:text]]
        [[if:image]]Visual output: RGB with the query point marked.[[/if:image]]
        [[if:vars]]Stored variables: $depth_pro_{output_var or point_depth} (scalar m), $focal_length_px, $intrinsics[[/if:vars]]

        Args:
            image: RGB image (PIL or numpy).
            x: Normalized horizontal coordinate in [0, 1].
            y: Normalized vertical coordinate in [0, 1].
            output_var: Optional suffix for the scalar depth variable (default ``point_depth``).

        Returns:
            dict: point_depth_m, focal_length_px, intrinsics (3×3 list), width, height, pixel_x, pixel_y.
        """
        var_name = self._resolve_point_depth_var(output_var)
        try:
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"Coordinates ({x}, {y}) must be in range [0, 1]")

            img = self._resolve_image(image)
            img_array = np.array(img.convert("RGB"))
            height, width = img_array.shape[:2]
            pixel_x = max(0, min(width - 1, int(round(x * (width - 1)))))
            pixel_y = max(0, min(height - 1, int(round(y * (height - 1)))))

            img_tensor = self._transform(img_array)
            if img_tensor.dim() == 3:
                img_tensor = img_tensor.unsqueeze(0)

            with torch.no_grad():
                prediction = self._model.infer(img_tensor, f_px=None)

            depth_map = prediction["depth"].cpu().numpy()
            focal_length_px = prediction["focallength_px"]
            if isinstance(focal_length_px, torch.Tensor):
                focal_length_px = focal_length_px.item()
            focal_length_px = float(focal_length_px)

            dh, dw = depth_map.shape[:2]
            if (dh, dw) != (height, width):
                raise ValueError(f"Depth map shape {(dh, dw)} does not match image {(height, width)}")

            intrinsics = self._intrinsics_from_focal(focal_length_px, width, height)
            d = float(depth_map[pixel_y, pixel_x])
            valid_here = np.isfinite(d) and d > 0

            result_dict: Dict[str, Any] = {
                "point_depth_m": d if valid_here else None,
                "focal_length_px": focal_length_px,
                "intrinsics": intrinsics.tolist(),
                "width": width,
                "height": height,
                "pixel_x": pixel_x,
                "pixel_y": pixel_y,
                "normalized_x": float(x),
                "normalized_y": float(y),
            }

            variables: Dict[str, Any] = {}
            if not self.no_output_vars:
                variables[var_name] = d if valid_here else None
                variables["focal_length_px"] = focal_length_px
                variables["intrinsics"] = intrinsics.tolist()

            k_json = json.dumps(np.asarray(intrinsics).round(6).tolist(), separators=(",", ":"))
            if valid_here:
                text = (
                    f"Depth at normalized ({x:.4f}, {y:.4f}) → pixel ({pixel_x}, {pixel_y}): "
                    f"{d:.4f} m. Focal length: {focal_length_px:.1f} px. Intrinsics K (3x3): {k_json}"
                )
            else:
                text = (
                    f"Depth at pixel ({pixel_x}, {pixel_y}) is invalid or non-positive. "
                    f"Focal length: {focal_length_px:.1f} px. Intrinsics K (3x3): {k_json}"
                )
            if not self.no_output_vars:
                text += f" Use ${var_name} (meters), $focal_length_px, $intrinsics."

            overlay = None
            if not self.no_output_image:
                xs = np.array([pixel_x], dtype=np.int64)
                ys = np.array([pixel_y], dtype=np.int64)
                r = max(3, int(0.005 * width))
                overlay = DepthEstimatorTool._draw_points_on_image(
                    img.copy(), xs, ys, radius=r, color="lime"
                )

            return ToolResult(result_dict, text=text, image=overlay, variables=variables)
        except Exception as exc:
            logger.error("estimate_point_depth failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @staticmethod
    def _draw_points_on_image(
        image: Image.Image,
        xs: np.ndarray,
        ys: np.ndarray,
        radius: float = 0.5,
        color: str = "lime",
    ) -> Optional[Image.Image]:
        """Draw 2D point markers on RGB image (same pattern as :meth:`moge.MoGeTool._draw_points_on_image`)."""
        if len(xs) == 0 or len(ys) == 0:
            return None
        overlay = image.convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for xi, yi in zip(xs.tolist(), ys.tolist()):
            draw.ellipse(
                (xi - radius, yi - radius, xi + radius, yi + radius),
                fill=color,
                outline=color,
            )
        return overlay

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _create_depth_visualization(
        original_image: Image.Image,
        depth_map: np.ndarray,
        colormap: str = 'turbo',
        show_scale: bool = True,
        scale_position: str = 'right',
        scale_width_pct: float = 0.03,
        scale_margin_pct: float = 0.02,
        font_size_pct: float = 0.02
    ) -> Image.Image:
        """Create a visualization of the depth map with a color scale.
        
        Args:
            original_image: Original PIL image (for getting dimensions)
            depth_map: 2D numpy array of depth values
            colormap: Name of matplotlib colormap to use ('turbo', 'viridis', 'plasma', 'jet', etc.)
            show_scale: Whether to show the depth scale bar
            scale_position: Position of scale bar ('right' or 'left')
            scale_width_pct: Width of scale bar as percentage of image width
            scale_margin_pct: Margin around scale bar as percentage of image width
            font_size_pct: Font size as percentage of image height
            
        Returns:
            PIL Image with colorized depth map and optional scale bar
        """
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        from matplotlib.colors import Normalize
        import io
        
        # Get dimensions
        width, height = original_image.size
        
        # Normalize depth values to 0-1 range
        valid_depths = depth_map[~np.isnan(depth_map) & ~np.isinf(depth_map)]
        if len(valid_depths) == 0:
            # Handle edge case of all invalid depths
            vmin, vmax = 0, 1
        else:
            # Use percentiles for robust min/max to handle outliers
            vmin = np.percentile(valid_depths, 1)
            vmax = np.percentile(valid_depths, 99)
        
        # Apply colormap
        cmap = cm.get_cmap(colormap)
        norm = Normalize(vmin=vmin, vmax=vmax)
        
        # Convert depth map to RGB using colormap
        depth_normalized = norm(depth_map)
        depth_colored = cmap(depth_normalized)
        
        # Convert to PIL Image (remove alpha channel)
        depth_rgb = (depth_colored[:, :, :3] * 255).astype(np.uint8)
        depth_image = Image.fromarray(depth_rgb)
        
        if not show_scale:
            return depth_image
        
        # Calculate scale bar dimensions
        scale_width = max(20, int(width * scale_width_pct))
        scale_margin = max(10, int(width * scale_margin_pct))
        total_width = width + scale_width + 3 * scale_margin
        
        # Create a new image with space for the scale bar
        combined = Image.new('RGB', (total_width, height), color='white')
        
        # Place the depth image
        if scale_position == 'right':
            combined.paste(depth_image, (0, 0))
            scale_x = width + scale_margin
        else:
            combined.paste(depth_image, (scale_width + 3 * scale_margin, 0))
            scale_x = scale_margin
        
        # Create the scale bar
        scale_height = height - 2 * scale_margin
        scale_y = scale_margin
        
        # Generate gradient for scale bar
        gradient = np.linspace(1, 0, scale_height).reshape(-1, 1)
        gradient = np.repeat(gradient, scale_width, axis=1)
        
        # Apply the same colormap to the gradient
        gradient_colored = cmap(gradient)
        gradient_rgb = (gradient_colored[:, :, :3] * 255).astype(np.uint8)
        gradient_image = Image.fromarray(gradient_rgb)
        
        # Paste the gradient scale bar
        combined.paste(gradient_image, (scale_x, scale_y))
        
        # Draw scale labels
        draw = ImageDraw.Draw(combined)
        
        # Try to get a reasonable font size
        font_size = max(12, int(height * font_size_pct))
        try:
            # Try to use a better font if available
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except:
            # Fall back to default font
            font = ImageFont.load_default()
        
        # Add tick marks and labels
        num_ticks = 5
        for i in range(num_ticks):
            # Calculate position and value
            y_pos = scale_y + int(i * scale_height / (num_ticks - 1))
            depth_value = vmax - (vmax - vmin) * i / (num_ticks - 1)
            
            # Draw tick mark
            tick_x = scale_x + scale_width
            draw.line([(tick_x, y_pos), (tick_x + 5, y_pos)], fill='black', width=1)
            
            # Draw label
            label = f"{depth_value:.1f}m"
            # Get text bounding box for alignment
            bbox = draw.textbbox((0, 0), label, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            
            label_x = tick_x + 8
            label_y = y_pos - text_height // 2
            draw.text((label_x, label_y), label, fill='black', font=font)
        
        # Add title for the scale
        title = "Depth (m)"
        bbox = draw.textbbox((0, 0), title, font=font)
        title_width = bbox[2] - bbox[0]
        title_x = scale_x + (scale_width - title_width) // 2
        title_y = scale_y - font_size - 5
        draw.text((title_x, title_y), title, fill='black', font=font)
        
        return combined

    @staticmethod
    def _resolve_image(image):
        """Turn Ray ObjectRef → PIL.Image if necessary."""
        if not isinstance(image, Image.Image):
            try:
                image = Image.fromarray(image)  # type: ignore[arg-type]
            except Exception:
                raise TypeError(
                    "Unsupported image type for DepthEstimatorTool; expected PIL.Image "
                    "or numpy array."
                )
        return image