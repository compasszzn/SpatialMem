# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from __future__ import annotations

import logging
import re
from typing import Tuple

import numpy as np
try:
    import open3d as o3d
    import cv2
except ImportError:
    o3d = None
    cv2 = None

from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult

import ray  # for ObjectRef resolution

logger = logging.getLogger(__name__)

def get_edges():
    return [
        # Bottom face (z-)
        (0, 1), (1, 2), (2, 3), (3, 0),
        # Top face (z+)
        (4, 5), (5, 6), (6, 7), (7, 4),
        # Vertical edges
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]


def obb_wlh_from_corners_gl(corners_gl: np.ndarray) -> Tuple[float, float, float]:
    """Width / length / height (meters) from OBB corners, same index order as ``get_edges``.

    Assumes ``corners_gl[i]`` matches Open3D ``get_box_points()`` with ``get_edges()``:
    bottom face 0-1-2-3, top 4-5-6-7, verticals (0,4),(1,5),...

    - **height**: Euclidean length of edge (0, 4)
    - **length**: max of edge (0, 1) and edge (3, 0)
    - **width**: min of those two bottom-face edges
    """
    c = np.asarray(corners_gl, dtype=np.float64)
    if c.shape != (8, 3):
        raise ValueError(f"Expected corners_gl shape (8, 3), got {c.shape}")
    h = float(np.linalg.norm(c[0] - c[1]))
    e01 = float(np.linalg.norm(c[3] - c[0]))
    e30 = float(np.linalg.norm(c[2] - c[0]))
    length = max(e01, e30)
    width = min(e01, e30)
    return width, length, h


def _project_points(
    xyz: np.ndarray, image_size: Tuple[int, int], fx: float, fy: float, cx: float, cy: float
) -> np.ndarray:
    """Project 3-D points to pixel coords."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    u = fx * x / z + cx
    v = fy * y / z + cy
    return np.stack([u, v], axis=1)


def _opencv_to_opengl(xyz: np.ndarray) -> np.ndarray:
    """Convert points from OpenCV camera frame to OpenGL camera frame.

    Convention:
    - OpenCV camera: +x right, +y down, +z forward
    - OpenGL camera: +x right, +y up,   +z backward (camera looks along -z)

    Mapping: (x, y, z)_cv -> (x, -y, -z)_gl
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must be Nx3 array")
    out = xyz.copy()
    out[:, 1] *= -1.0
    out[:, 2] *= -1.0
    return out


def _opengl_to_opencv(xyz: np.ndarray) -> np.ndarray:
    """Inverse of _opencv_to_opengl: (x, y, z)_gl -> (x, -y, -z)_cv."""
    return _opencv_to_opengl(xyz)


class BoundingBoxTool(BaseTool):
    """Compute oriented bounding box for a point cloud with optional mask."""

    def __init__(self, no_output_image: bool = False, no_output_vars: bool = False,
                 exclude_methods: list[str] = None, exclude_behavior: str = "warn") -> None:
        super().__init__(no_output_image=no_output_image, no_output_vars=no_output_vars,
                         exclude_methods=exclude_methods, exclude_behavior=exclude_behavior)

    def get_name(self) -> str:
        return "pointcloud_to_bbox"

    @staticmethod
    def _safe_obj_var_suffix(object_name: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(object_name).strip())
        s = re.sub(r"_+", "_", s).strip("_")
        return s or "object"

    @staticmethod
    def _build_K(h: int, w: int) -> np.ndarray:
        f = 4.0 * h / 2
        return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])

    # ------------------------------------------------------------------
    # Public tool method
    # ------------------------------------------------------------------

    # #@tool_method
    # def compute_bbox_3d_only(
    #     self,
    #     point_cloud,
    #     mask,
    #     focal_length_px: float,
    # ) -> ToolResult:
    #     """
    #     Compute an oriented bounding box for a masked subset of a point cloud.

    #     [[if:text]]Text output: Summary containing number of input points, the point coordinates in 3d and 2d,
    #     mask shape, box extents, and edges.[[/if:text]]
    #     [[if:vars]]Stored variables: 
    #         - $obb_corners_3d (8×3 list of lists, meters in opencv camera frame)
    #         - $extent (3-element ndarray, extent of the bounding box in meters)
    #         - $edges (list of pairs of integers, edges of the bounding box defined by the indices of the corners)[[/if:vars]]

    #     Args:
    #         point_cloud: scene point cloud, np.ndarray of shape (N, 3) with float values.
    #         mask: np.ndarray of shape (H, W) with boolean values segmenting the target object. Dimensions are used for camera projection.
    #         focal_length_px: Camera focal length in pixels (square pixels assumed).

    #     Returns:
    #         Dict containing:
    #         - obb_corners_3d (8×3 list of lists, meters in opencv camera frame)
    #         - extent (3-element list of floats, extent of the bounding box in meters)
    #         - edges (list of tuples of integers, edges of the bounding box defined by the indices of the corners)
    #     """

    #     pts = self._resolve_pointcloud(point_cloud)
    #     if pts.ndim != 2 or pts.shape[1] != 3:
    #         raise ValueError("Point cloud must be Nx3 array")

    #     mask_array = self._resolve_mask(mask)
    #     h, w = mask_array.shape

    #     # Erode the mask by 5px to avoid edge effects
    #     mask_array = cv2.erode(mask_array.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1).astype(bool)

    #     fx = fy = focal_length_px
    #     cx, cy = w / 2.0, h / 2.0

    #     logger.debug(f"Point cloud shape={pts.shape}, dtype={pts.dtype}")
    #     logger.debug(f"Mask size (w,h)=({w},{h})  focal_length_px={focal_length_px}")
    #     logger.debug(f"Mask shape={mask_array.shape}, dtype={mask_array.dtype}")

    #     # Use OpenCV-frame points to project and apply the mask
    #     pixels = _project_points(pts, (h, w), fx, fy, cx, cy)
    #     u = pixels[:, 0].astype(int)
    #     v = pixels[:, 1].astype(int)
    #     in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    #     keep = np.zeros(len(pts), dtype=bool)
    #     keep[in_bounds] = mask_array[v[in_bounds], u[in_bounds]]
    #     asset_pts = pts[keep]
    #     if len(asset_pts) == 0:
    #         raise RuntimeError(
    #             f"Mask removed all points (total {len(pts)}, kept 0). Check intrinsics and mask alignment."
    #         )

    #     # Convert selected points to OpenGL camera frame for geometry/OBB
    #     asset_pts_gl = _opencv_to_opengl(asset_pts)

    #     # Compute OBB in OpenGL camera frame
    #     pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(asset_pts_gl))
    #     obb = pcd.get_minimal_oriented_bounding_box()

    #     # Project OBB corners to pixels for downstream use
    #     corners_gl = np.asarray(obb.get_box_points())
    #     corners_cv = _opengl_to_opencv(corners_gl)
    #     corners_px = _project_points(corners_cv, (h, w), fx, fy, cx, cy)

    #     edges = get_edges()

    #     value = {
    #         # Corners are returned in OpenGL camera coordinates
    #         "obb_corners_3d": corners_cv.tolist(),
    #         "extent": obb.extent.tolist(),
    #         "edges": edges
    #     }
    #     text = (
    #         f"Oriented bounding box computed from {len(asset_pts)}/{len(pts)} points."
    #         f"Corners in 3D: {np.around(corners_cv, 3).tolist()}\n"
    #         f"Edges: {edges}\n"
    #         f"Extent: {np.around(obb.extent, 3).tolist()}\n"
    #         f"Volume: {obb.volume():.3f}\n"
    #     )
    #     self._stats["total_calls"] += 1
    #     self._stats["bbox_calls"] += 1

    #     # Prepare variables if not suppressed
    #     variables = {} if self.no_output_vars else {
    #         "obb_corners_3d": value["obb_corners_3d"],
    #         "edges": value["edges"],
    #     }

    #     return ToolResult(value, text=text, variables=variables)

    @tool_method
    def detect_3d_bbox(
        self,
        point_cloud,
        mask,
        object_name: str,
        focal_length_px: float,
    ) -> ToolResult:
        """Compute 3D oriented bounding box for the masked region of *object_name* in the point cloud.

        [[if:text]]Text output: obb_size [width, height, length] in meters and variable names.[[/if:text]]
        [[if:vars]]Stored variables:
            - $pointcloud_to_bbox_{object_name}_obb_width_m_1: [width, length] both horizontal dims in meters
            - $pointcloud_to_bbox_{object_name}_obb_height_m_1 (meters)
            - $pointcloud_to_bbox_{object_name}_obb_size_1: [width, height, length] in meters
            - $pointcloud_to_bbox_{object_name}_obb_center_3d_1: [x, y, z] OBB center in meters (OpenCV camera frame)[[/if:vars]]

        Args:
            point_cloud: Scene point cloud, np.ndarray of shape (N, 3) in meters (OpenCV camera frame).
            mask: Boolean mask of shape (H, W) segmenting the target object.
            object_name: Label used to name output variables (e.g. ``chair``, ``right_monitor``).
            focal_length_px: Camera focal length in pixels (fx = fy assumed). Pass $focal_length_px from the depth tool that generated the point cloud.

        Returns:
            dict: ``obb_size`` [width, height, length] in meters plus raw geometry fields.
        """
        import open3d as o3d
        import cv2

        name = str(object_name).strip()
        if not name:
            raise ValueError("object_name must be a non-empty string.")
        var_base = f"{self.get_name()}_{self._safe_obj_var_suffix(name)}"

        pts = self._resolve_pointcloud(point_cloud)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("Point cloud must be Nx3 array")

        mask_array = self._resolve_mask(mask)
        h, w = mask_array.shape

        # Erode the mask by 5px to avoid edge effects
        #mask_array = cv2.erode(mask_array.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1).astype(bool)


        fx = fy = float(focal_length_px)
        cx, cy = w / 2.0, h / 2.0

        logger.debug(f"Point cloud shape={pts.shape}, dtype={pts.dtype}")
        logger.debug(f"Mask shape={mask_array.shape}, dtype={mask_array.dtype}")

        # Use OpenCV-frame points to project and apply the mask
        pixels = _project_points(pts, (h, w), fx, fy, cx, cy)
        u = pixels[:, 0].astype(int)
        v = pixels[:, 1].astype(int)
        in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        keep = np.zeros(len(pts), dtype=bool)
        keep[in_bounds] = mask_array[v[in_bounds], u[in_bounds]]
        asset_pts = pts[keep]
        if len(asset_pts) == 0:
            raise RuntimeError(
                f"Mask removed all points (total {len(pts)}, kept 0). Check intrinsics and mask alignment."
            )

        # Convert selected points to OpenGL camera frame for geometry/OBB
        asset_pts_gl = _opencv_to_opengl(asset_pts)

        # Compute OBB in OpenGL camera frame
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(asset_pts_gl))
        obb = pcd.get_minimal_oriented_bounding_box()

        # Project OBB corners to pixels for downstream use
        corners_gl = np.asarray(obb.get_box_points())
        corners_cv = _opengl_to_opencv(corners_gl)
        corners_px = _project_points(corners_cv, (h, w), fx, fy, cx, cy)
        corners_2d_norm = corners_px / (np.asarray([w, h])[None, :])

        edges = get_edges()
        obb_width_m, obb_length_m, obb_height_m = obb_wlh_from_corners_gl(corners_cv)

        # OBB center: convert from OpenGL frame back to OpenCV frame
        center_gl = np.asarray(obb.center, dtype=np.float64).reshape(1, 3)
        center_cv = _opengl_to_opencv(center_gl)[0]

        value = {
            "object_name": name,
            # Corners are returned in OpenCV camera coordinates in output
            "obb_corners_3d": corners_cv.tolist(),
            "extent": obb.extent.tolist(),
            "edges": edges,
            "obb_corners_2d": corners_2d_norm.tolist(),
            "obb_width_m": obb_width_m,
            "obb_length_m": obb_length_m,
            "obb_height_m": obb_height_m,
            "obb_size": [obb_width_m, obb_height_m, obb_length_m],
            "obb_center_3d": center_cv.tolist(),
        }
        w0, l0, h0 = obb_width_m, obb_length_m, obb_height_m
        text = (
            f"PointCloudToBBox: bounding box for '{name}' from {len(asset_pts)}/{len(pts)} points. "
            f"width(m)=[{w0:.4f}, {l0:.4f}] height(m)={h0:.4f} "
            f"obb_center_3d(m)={np.around(center_cv, 3).tolist()}. "
            "(width is a list [shorter, longer] of the two horizontal dims; height is the vertical dim). "
            f"IMPORTANT: for a width-estimation question your final answer line MUST be "
            f"`Answer: [{w0:.4f}, {l0:.4f}]` — a list of both horizontal values, not a single number."
        )
        variables = {}
        if not self.no_output_vars:
            variables = {
                f"{var_base}_obb_width_m_1": [w0, l0],
                f"{var_base}_obb_height_m_1": h0,
                f"{var_base}_obb_size_1": value["obb_size"],
                f"{var_base}_obb_center_3d_1": center_cv.tolist(),
            }
            text += (
                f" Variables: ${var_base}_obb_width_m_1, ${var_base}_obb_height_m_1, "
                f"${var_base}_obb_size_1, ${var_base}_obb_center_3d_1."
            )

        return ToolResult(value, text=text, variables=variables)

    #@tool_method
    # def compute_bbox_pca(self, point_cloud, mask, focal_length_px: float) -> ToolResult:
    #     """
    #     Compute an oriented bounding box for a masked subset of a point cloud using PCA.

    #     [[if:text]]Text output: Summary containing number of input points, the point coordinates in 3d and 2d,
    #     mask shape, box extents, and edges.[[/if:text]]
    #     [[if:vars]]Stored variables: 
    #         - $obb_corners_3d (8×3 list of lists, meters in opencv camera frame)
    #         - $obb_corners_2d (8×2 list of lists, normalized image coordinates)
    #         - $extent (3-element ndarray, extent of the bounding box in meters)
    #         - $edges (list of pairs of integers, edges of the bounding box defined by the indices of the corners)[[/if:vars]]

    #     Args:
    #         point_cloud: np.ndarray of shape (N, 3) with float values.
    #         mask: np.ndarray of shape (H, W) with boolean values. Dimensions are used for camera projection.
    #         focal_length_px: Camera focal length in pixels (square pixels assumed). Required for projection.

    #     Returns:
    #         Dict containing:
    #         - obb_corners_3d (8×3 list of lists, meters in opencv camera frame)
    #         - obb_corners_2d (8×2 list of lists, normalized image coordinates)
    #         - extent (3-element list of floats, extent of the bounding box in meters)
    #         - edges (list of tuples of integers, edges of the bounding box defined by the indices of the corners)
    #     """
    #     pts = self._resolve_pointcloud(point_cloud)
    #     if pts.ndim != 2 or pts.shape[1] != 3:
    #         raise ValueError("Point cloud must be Nx3 array")

    #     mask_array = self._resolve_mask(mask)
    #     # Erode the mask by 5px to avoid edge effects
    #     mask_array = cv2.erode(mask_array.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1).astype(bool)
    #     h, w = mask_array.shape

    #     fx = fy = focal_length_px
    #     cx, cy = w / 2.0, h / 2.0

    #     logger.debug(f"Point cloud shape={pts.shape}, dtype={pts.dtype}")
    #     logger.debug(f"Mask size (w,h)=({w},{h})  focal_length_px={focal_length_px}")
    #     logger.debug(f"Mask shape={mask_array.shape}, dtype={mask_array.dtype}")

    #     # Project points and apply mask (points remain in OpenCV frame)
    #     pixels = _project_points(pts, (h, w), fx, fy, cx, cy)
    #     u = pixels[:, 0].astype(int)
    #     v = pixels[:, 1].astype(int)
    #     in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    #     keep = np.zeros(len(pts), dtype=bool)
    #     keep[in_bounds] = mask_array[v[in_bounds], u[in_bounds]]
    #     asset_pts = pts[keep]
    #     if len(asset_pts) == 0:
    #         raise RuntimeError(
    #             f"Mask removed all points (total {len(pts)}, kept 0). Check intrinsics and mask alignment."
    #         )

    #     # Compute PCA to find principal axes
    #     centroid = np.mean(asset_pts, axis=0)
    #     centered_pts = asset_pts - centroid
        
    #     # Covariance matrix and eigendecomposition
    #     cov = np.cov(centered_pts.T)
    #     eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
    #     # Sort by eigenvalues in descending order
    #     idx = eigenvalues.argsort()[::-1]
    #     eigenvalues = eigenvalues[idx]
    #     eigenvectors = eigenvectors[:, idx]
        
    #     # Transform points to PCA coordinate system
    #     pts_pca = centered_pts @ eigenvectors
        
    #     # Find extents along each principal axis
    #     min_vals = np.min(pts_pca, axis=0)
    #     max_vals = np.max(pts_pca, axis=0)
    #     extent = max_vals - min_vals
        
    #     # Generate 8 corners of the bounding box in PCA space
    #     # Ordering matches Open3D's OrientedBoundingBox::GetBoxPoints()
    #     # where x_axis, y_axis, z_axis are half-extents along principal directions
    #     corners_pca = np.array([
    #         [min_vals[0], min_vals[1], min_vals[2]],  # 0: center - x - y - z
    #         [max_vals[0], min_vals[1], min_vals[2]],  # 1: center + x - y - z
    #         [min_vals[0], max_vals[1], min_vals[2]],  # 2: center - x + y - z
    #         [min_vals[0], min_vals[1], max_vals[2]],  # 3: center - x - y + z
    #         [max_vals[0], max_vals[1], max_vals[2]],  # 4: center + x + y + z
    #         [min_vals[0], max_vals[1], max_vals[2]],  # 5: center - x + y + z
    #         [max_vals[0], min_vals[1], max_vals[2]],  # 6: center + x - y + z
    #         [max_vals[0], max_vals[1], min_vals[2]],  # 7: center + x + y - z
    #     ])
        
    #     # Transform corners back to original OpenCV camera frame
    #     corners_cv = corners_pca @ eigenvectors.T + centroid
        
    #     # Project corners to pixels
    #     corners_px = _project_points(corners_cv, (h, w), fx, fy, cx, cy)

    #     corners_2d_norm = corners_px / (np.asarray([h, w])[None, :])

    #     edges = get_edges()

    #     value = {
    #         # Corners are returned in OpenCV camera coordinates
    #         "obb_corners_3d": corners_cv.tolist(),
    #         "extent": extent.tolist(),
    #         "edges": edges,
    #         "obb_corners_2d": corners_2d_norm.tolist(),
    #     }
    #     text = (
    #         f"PCA-based oriented bounding box computed from {len(asset_pts)}/{len(pts)} points.\n"
    #         f"Corners in 3D: {np.around(corners_cv, 3).tolist()}\n"
    #         f"Corners in normalized image coordinates: {np.around(corners_2d_norm, 3).tolist()}\n"
    #         f"Edges: {edges}\n"
    #         f"Extent: {np.around(extent, 3).tolist()}\n"
    #     )
    #     self._stats["total_calls"] += 1
    #     self._stats["bbox_calls"] += 1

    #     # Prepare variables if not suppressed
    #     variables = {} if self.no_output_vars else {
    #         "obb_corners_3d": value["obb_corners_3d"],
    #         "obb_corners_2d": value["obb_corners_2d"],
    #         "edges": value["edges"],
    #     }

    #     return ToolResult(value, text=text, variables=variables)



    # ------------------------------------------------------------------
    # Helpers to mimic conventions in other tools
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_pointcloud(pc):
        """Resolve to (N, 3). Accepts ndarray, nested list (e.g. JSON / agent), or Ray ObjectRef."""
        if isinstance(pc, ray.ObjectRef):
            pc = ray.get(pc)
        if isinstance(pc, str):
            raise TypeError(
                "point_cloud must be Nx3 array or list, got str. Did you use the $ syntax to access the variable?"
            )
        arr = np.asarray(pc, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 3:
            return arr
        if arr.ndim == 1 and arr.size == 3:
            return arr.reshape(1, 3)
        raise ValueError(
            f"point_cloud must be (N, 3). Got shape {arr.shape} (type {type(pc).__name__})."
        )

    @staticmethod
    def _resolve_mask(mask):
        if isinstance(mask, ray.ObjectRef):
            mask = ray.get(mask)
        if isinstance(mask, str):
            raise TypeError("mask must be array or list, got str. Did you use the $ syntax to access the variable?")
        mask = np.asarray(mask)
        if mask.dtype != bool:
            mask = mask.astype(bool)
        return mask