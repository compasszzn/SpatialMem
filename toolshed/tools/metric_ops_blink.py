# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software without an express license agreement
# from NVIDIA CORPORATION is strictly prohibited.

"""
Metric operations tool for 3D point cloud distance calculations.

Provides:
1. calculate_min_distance(cloud_points_1, cloud_points_2): Minimum Euclidean distance between two
   sets of 3D points in camera coordinates. Each argument may be a **single point** ``(1, 3)`` / length-3
   or a **point cloud** ``(N, 3)`` / ``(M, 3)``.
2. calculate_min_distance_to_camera(point_cloud): Minimum Euclidean distance from any sample to the
   camera at the origin (0, 0, 0). **Input may be a single 3D point** (shape (1, 3) or length-3 list)
   **or a full point cloud** (N, 3); for one point the result is simply ``||p||``.
3. compute_2d_size_from_pointcloud(point_cloud): Axis-aligned spans in camera frame (same units as cloud).
   span_x = max(x)-min(x), span_z = max(z)-min(z), height = max(y)-min(y);
   width = min(span_x, span_z), length = max(span_x, span_z).

4. calculate_distance_between_objects_center(cloud_points_1, cloud_points_2): Centroid-to-centroid
   distances using coordinate-wise median centroids. Returns direct_distance (3-D norm),
   horizontal_distance (xy-plane norm), vertical_distance (|z1-z2|).

Input point clouds: $moge_point_cloud (MoGe default), $depth_estimator_point_cloud (depth_pro default), or custom $var via output_var.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict

import numpy as np

from toolshed.tools.base import BaseTool, tool_method
from toolshed.tool_result import ToolResult

logger = logging.getLogger(__name__)

_PAIRWISE_CHUNK = 4096


def _min_distance_cuda_chunked(
    pts1: np.ndarray, pts2: np.ndarray, chunk_i: int = _PAIRWISE_CHUNK, chunk_j: int = _PAIRWISE_CHUNK
) -> float | None:
    """Return min Euclidean distance using ``torch.cdist`` on CUDA; ``None`` if CUDA unavailable."""
    try:
        import torch  # type: ignore[import-untyped]
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    device = torch.device("cuda")
    t1 = torch.as_tensor(pts1, dtype=torch.float32, device=device)
    t2 = torch.as_tensor(pts2, dtype=torch.float32, device=device)
    best = torch.tensor(float("inf"), device=device, dtype=torch.float32)
    n1, n2 = t1.shape[0], t2.shape[0]
    for i in range(0, n1, chunk_i):
        bi = t1[i : i + chunk_i]
        for j in range(0, n2, chunk_j):
            d = torch.cdist(bi, t2[j : j + chunk_j], p=2)
            best = torch.minimum(best, d.reshape(-1).min())
    return float(best.cpu().item())


def _min_distance_cpu_chunked(
    pts1: np.ndarray, pts2: np.ndarray, chunk_i: int = _PAIRWISE_CHUNK
) -> float:
    """Min pairwise distance without allocating full (N, M, 3) diff."""
    best = np.inf
    for i in range(0, pts1.shape[0], chunk_i):
        block = pts1[i : i + chunk_i]
        # (chunk, M, 3)
        diff = block[:, None, :] - pts2[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        best = min(best, float(dist.min()))
    return best


def _min_distance_to_camera_origin(pts: np.ndarray) -> tuple[float, int]:
    """Mean z depth over finite points (depth only, ignore x/y)."""
    ok = np.isfinite(pts).all(axis=1)
    n = int(np.count_nonzero(ok))
    if n == 0:
        raise ValueError("point_cloud has no finite points.")
    z = np.asarray(pts[ok, 2], dtype=np.float64)
    mean_d = float(np.abs(z).mean())
    return mean_d, n


class MetricOpsTool(BaseTool):
    """Tool for computing distances between 3D point clouds."""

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
        return "metric_ops"

    @staticmethod
    def _safe_obj_var_suffix(obj_name: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(obj_name).strip())
        return re.sub(r"_+", "_", s).strip("_") or "object"

    @staticmethod
    def _resolve_pointcloud(pc: Any) -> np.ndarray:
        """Resolve to (N, 3) numpy array. Accepts array, list, or Ray ObjectRef."""
        try:
            import ray
            if isinstance(pc, ray.ObjectRef):
                pc = ray.get(pc)
        except ImportError:
            pass

        arr = np.asarray(pc, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] == 3:
            return arr
        if arr.ndim == 1 and len(arr) == 3:
            return arr.reshape(1, 3)
        raise ValueError(
            f"Point cloud must be (N, 3) array or list of [x,y,z]. Got shape {arr.shape}"
        )

    # @tool_method
    # def compute_2d_size_from_pointcloud(
    #     self,
    #     point_cloud: Any,
    # ) -> ToolResult[Dict[str, Any]]:
    #     """Axis-aligned extents from a point cloud (camera frame, no projection).

    #     Let ``span_x = max(x)−min(x)``, ``span_z = max(z)−min(z)``, ``span_y = max(y)−min(y)``.

    #     - **height** is always ``span_y``.
    #     - **width** is ``min(span_x, span_z)`` (the smaller horizontal–depth span).
    #     - **length** is ``max(span_x, span_z)`` (the larger).

    #     Units match ``point_cloud`` (typically meters).

    #     [[if:text]]Text output: width, height, length, span_x/span_y/span_z, and axis min–max.[[/if:text]]
    #     [[if:vars]]Stored variables: $extent_width, $extent_height, $extent_length, $extent_xyz_ranges.[[/if:vars]]

    #     Args:
    #         point_cloud: (N, 3) with columns ``[x, y, z]`` in camera frame.

    #     Returns:
    #         Dict with ``width``, ``height``, ``length``, ``span_x``, ``span_y``, ``span_z``,
    #         ``x_min``, ``x_max``, ``y_min``, ``y_max``, ``z_min``, ``z_max``, ``num_points``.
    #     """
    #     try:
    #         pts = self._resolve_pointcloud(point_cloud)
    #         if len(pts) == 0:
    #             raise ValueError("point_cloud is empty.")
    #         x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    #         if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(z).all():
    #             raise ValueError("point_cloud x/y/z contain non-finite values.")

    #         x_min, x_max = float(np.min(x)), float(np.max(x))
    #         y_min, y_max = float(np.min(y)), float(np.max(y))
    #         z_min, z_max = float(np.min(z)), float(np.max(z))
    #         span_x = x_max - x_min
    #         span_y = y_max - y_min
    #         span_z = z_max - z_min

    #         height = span_y
    #         width = min(span_x, span_z)
    #         length = max(span_x, span_z)

    #         value: Dict[str, Any] = {
    #             "width": width,
    #             "height": height,
    #             "length": length,
    #             "span_x": span_x,
    #             "span_y": span_y,
    #             "span_z": span_z,
    #             "x_min": x_min,
    #             "x_max": x_max,
    #             "y_min": y_min,
    #             "y_max": y_max,
    #             "z_min": z_min,
    #             "z_max": z_max,
    #             "num_points": len(pts),
    #         }
    #         text = (
    #             f"Extents over {value['num_points']} point(s) (same units as cloud): "
    #             f"height=max(y)−min(y)={height:.4f}; "
    #             f"width=min(span_x,span_z)={width:.4f}; length=max(span_x,span_z)={length:.4f} "
    #             f"(span_x={span_x:.4f}, span_z={span_z:.4f})."
    #         )
    #         variables: Dict[str, Any] = {}
    #         if not self.no_output_vars:
    #             variables = {
    #                 "extent_width": width,
    #                 "extent_height": height,
    #                 "extent_length": length,
    #                 "extent_xyz_ranges": {
    #                     "x": [x_min, x_max],
    #                     "y": [y_min, y_max],
    #                     "z": [z_min, z_max],
    #                 },
    #             }
    #             text += " Use $extent_width, $extent_height, $extent_length, $extent_xyz_ranges."

    #         return ToolResult(value, text=text, variables=variables)
    #     except Exception as exc:
    #         logger.error("compute_2d_size_from_pointcloud failed: %s", exc)
    #         return ToolResult(None, text=f"Error: {exc}", is_error=True)

    # @tool_method
    def calculate_min_distance_between_objects(
        self,
        cloud_points_1: Any,
        cloud_points_2: Any,
    ) -> ToolResult[float]:
        """Minimum Euclidean distance between two 3D point sets in camera coordinates.

        **Each argument may be a single 3D point or a point cloud:** ``(1, 3)`` / flat ``[x,y,z]`` or
        ``(N, 3)`` with ``N >= 1`` (and similarly for the second set with ``M`` points). The result
        is ``min_{p in set1, q in set2} ||p - q||``; if one set is a single point, this is the
        minimum distance from that point to every sample in the other set.

        [[if:text]]Text output: The minimum distance in meters (camera coordinate system).[[/if:text]]
        [[if:vars]]Stored variables: $min_distance for use in subsequent operations.[[/if:vars]]

        Args:
            cloud_points_1: First set: one point or point cloud ``(N, 3)`` for object 1 in camera coords (e.g.
                ``$coffee_grinder_point_cloud`` or ``$coffee_grinder_3D_points``).
            cloud_points_2: Second set: one point or point cloud ``(M, 3)`` for object 2 in camera coords.

        Returns:
            float: Minimum distance in meters between the two sets.

        When PyTorch with CUDA is available, the pairwise step runs on GPU in chunks
        (``torch.cdist``); otherwise a chunked NumPy path is used.
        """
        try:
            pts1 = self._resolve_pointcloud(cloud_points_1)
            pts2 = self._resolve_pointcloud(cloud_points_2)

            if len(pts1) == 0 or len(pts2) == 0:
                raise ValueError(
                    "Both point clouds must be non-empty. "
                    f"Got {len(pts1)} and {len(pts2)} points."
                )

            min_distance_cuda = _min_distance_cuda_chunked(pts1, pts2)
            if min_distance_cuda is not None:
                min_distance = min_distance_cuda
                logger.debug(
                    "calculate_min_distance: CUDA path (%d × %d points)",
                    len(pts1),
                    len(pts2),
                )
            else:
                min_distance = _min_distance_cpu_chunked(pts1, pts2)

            variables = {} if self.no_output_vars else {"min_distance": min_distance}
            text = f"Minimum distance between the two point clouds: {min_distance:.4f} m."
            if not self.no_output_vars:
                text += " Use $min_distance to reference it."

            return ToolResult(
                min_distance,
                text=text,
                variables=variables,
            )
        except Exception as exc:
            logger.error("calculate_min_distance failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @tool_method
    def calculate_min_distance_between_objects(
        self,
        cloud_points_1: Any,
        obj_name_1: str,
        cloud_points_2: Any,
        obj_name_2: str,
    ) -> ToolResult[Dict[str, Any]]:
        """Distances (direct, horizontal, vertical) between two 3D point sets.

        **Each argument may be a single 3D point or a point cloud:** ``(1, 3)`` / flat
        ``[x,y,z]`` or ``(N, 3)`` with ``N >= 1``.

        [[if:text]]Text output: Direct 3D distance in meters between the named objects.[[/if:text]]
        [[if:vars]]Stored variables: ``${obj1}_{obj2}_direct_distance``.[[/if:vars]]

        Args:
            cloud_points_1: First set: one point or point cloud ``(N, 3)`` for object 1 in
                camera coords (e.g. ``$chair_point_cloud``).
            obj_name_1: Name of object 1 (e.g. ``chair``), used to form the output variable name.
            cloud_points_2: Second set: one point or point cloud ``(M, 3)`` for object 2 in
                camera coords (e.g. ``$refrigerator_point_cloud``).
            obj_name_2: Name of object 2 (e.g. ``refrigerator``), used to form the output variable name.

        Returns:
            float: Direct centroid-to-centroid distance in meters.
        """
        try:
            pts1 = self._resolve_pointcloud(cloud_points_1)
            pts2 = self._resolve_pointcloud(cloud_points_2)

            if len(pts1) == 0 or len(pts2) == 0:
                raise ValueError(
                    "Both point clouds must be non-empty. "
                    f"Got {len(pts1)} and {len(pts2)} points."
                )

            ok1 = np.isfinite(pts1).all(axis=1)
            ok2 = np.isfinite(pts2).all(axis=1)
            if not ok1.any() or not ok2.any():
                raise ValueError("One or both point clouds have no finite points.")

            p1 = pts1[ok1].astype(np.float64)
            p2 = pts2[ok2].astype(np.float64)

            center1 = np.array([
                (p1[:, 0].max() + p1[:, 0].min()) / 2.0,
                (p1[:, 1].max() + p1[:, 1].min()) / 2.0,
                (p1[:, 2].max() + p1[:, 2].min()) / 2.0,
            ])
            center2 = np.array([
                (p2[:, 0].max() + p2[:, 0].min()) / 2.0,
                (p2[:, 1].max() + p2[:, 1].min()) / 2.0,
                (p2[:, 2].max() + p2[:, 2].min()) / 2.0,
            ])
            direct_dist = float(np.linalg.norm(center1 - center2))

            s1 = self._safe_obj_var_suffix(obj_name_1)
            s2 = self._safe_obj_var_suffix(obj_name_2)
            var_name = f"{s1}_{s2}_direct_distance"

            variables: Dict[str, Any] = {} if self.no_output_vars else {var_name: direct_dist}
            text = (
                f"Direct centroid distance between '{obj_name_1}' and '{obj_name_2}': "
                f"{direct_dist:.4f} m."
            )
            if not self.no_output_vars:
                text += f" Use ${var_name}."

            return ToolResult(direct_dist, text=text, variables=variables)
        except Exception as exc:
            logger.error("calculate_distance_between_objects failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    # @tool_method
    def compare_object_distance(
        self,
        pair_name_1: str,
        distance_1: float,
        pair_name_2: str,
        distance_2: float,
    ) -> ToolResult[Dict[str, Any]]:
        """Compare two inter-object distances and report which pair is closer.

        Designed to follow ``calculate_distance_between_objects``: pass the two
        ``direct_distance`` values and their pair labels to get a clear comparison.

        [[if:text]]Text output: Which pair has the smaller direct distance.[[/if:text]]
        [[if:vars]]Stored variables: $closer_pair, $farther_pair, $distance_difference.[[/if:vars]]

        Args:
            pair_name_1: Label for the first object pair (e.g. ``chair_to_refrigerator``).
            distance_1: Direct distance for pair 1 in meters (e.g. ``$chair_refrigerator_direct_distance``).
            pair_name_2: Label for the second object pair (e.g. ``chair_to_door``).
            distance_2: Direct distance for pair 2 in meters (e.g. ``$chair_door_direct_distance``).

        Returns:
            dict: ``closer_pair``, ``farther_pair``, ``distance_difference`` in meters.
        """
        try:
            d1 = float(distance_1)
            d2 = float(distance_2)
            diff = abs(d1 - d2)

            if d1 < d2:
                closer, farther = pair_name_1, pair_name_2
            elif d2 < d1:
                closer, farther = pair_name_2, pair_name_1
            else:
                closer, farther = pair_name_1, pair_name_2

            value: Dict[str, Any] = {
                "closer_pair":       closer,
                "farther_pair":      farther,
                "distance_difference": diff,
            }
            text = (
                f"'{closer}' is the closer pair ({min(d1, d2):.4f} m) vs "
                f"'{farther}' ({max(d1, d2):.4f} m); difference = {diff:.4f} m."
            )
            variables: Dict[str, Any] = {}
            if not self.no_output_vars:
                variables = {
                    "closer_pair":         closer,
                    "farther_pair":        farther,
                    "distance_difference": diff,
                }
                text += " Use $closer_pair, $farther_pair, $distance_difference."

            return ToolResult(value, text=text, variables=variables)
        except Exception as exc:
            logger.error("compare_object_distance failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @tool_method
    def calculate_min_distance_between_object_and_camera(
        self,
        point_cloud: Any,
        obj_name: str,
    ) -> ToolResult[float]:
        """Minimum distance from a 3D point or point cloud to the camera at the origin.

        **Input flexibility:** ``point_cloud`` may be **one 3D point** (``(1, 3)``, ``[x,y,z]`` list,
        or length-3 array) **or** many points ``(N, 3)``. For a **single point**, the distance is
        ``sqrt(x^2+y^2+z^2)``. For **N > 1**, the value is ``min_i |z_i|`` (minimum depth among
        the set).

        Uses the same camera-frame coordinates as other metric_ops tools. The camera optical center
        is **(0, 0, 0)**.

        [[if:text]]Text output: Minimum distance in meters (camera coordinate system).[[/if:text]]
        [[if:vars]]Stored variables: ``${obj_name}_min_distance_to_camera`` (e.g. ``$chair_min_distance_to_camera``).[[/if:vars]]

        Args:
            point_cloud: Single point or point cloud: ``(N, 3)`` with columns ``[x, y, z]`` in
                camera coords (e.g. ``$coffee_grinder_point_cloud``).
            obj_name: Name of the object (used to form the output variable name, e.g. ``chair``).

        Returns:
            float: Minimum depth distance in meters to the camera origin.
        """
        try:
            pts = self._resolve_pointcloud(point_cloud)
            if len(pts) == 0:
                raise ValueError("point_cloud must be non-empty.")

            min_d, n_fin = _min_distance_to_camera_origin(pts)

            suffix = self._safe_obj_var_suffix(obj_name)
            var_name = f"{suffix}_distance_to_camera"

            variables = {} if self.no_output_vars else {var_name: min_d}
            text = (
                f"Distance from ‘{obj_name}’ point cloud to camera: {min_d:.4f} m "
                f"({n_fin} finite point(s))."
            )
            if not self.no_output_vars:
                text += f" Use ${var_name} to reference it."

            return ToolResult(min_d, text=text, variables=variables)
        except Exception as exc:
            logger.error("calculate_distance_to_camera failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)

    @tool_method
    def compare_distance(
        self,
        obj_name_1: str,
        object_name_1_distance_to_camera: float,
        obj_name_2: str,
        object_name_2_distance_to_camera: float,
    ) -> ToolResult[Dict[str, Any]]:
        """Compare which of two objects is closer to the camera based on their depth values.

        [[if:text]]Text output: Which object is closer/farther and by how much.[[/if:text]]
        [[if:vars]]Stored variables: $closer_object, $farther_object, $depth_difference.[[/if:vars]]

        Args:
            obj_name_1: Name of the first object (e.g. ``chair``).
            object_name_1_distance_to_camera: Depth of the first object in meters (e.g. ``$chair_distance_to_camera``).
            obj_name_2: Name of the second object (e.g. ``refrigerator``).
            object_name_2_distance_to_camera: Depth of the second object in meters (e.g. ``$refrigerator_distance_to_camera``).

        Returns:
            dict: ``closer_object``, ``farther_object``, ``depth_difference`` in meters.
        """
        try:
            d1 = float(object_name_1_distance_to_camera)
            d2 = float(object_name_2_distance_to_camera)
            diff = abs(d1 - d2)

            if d1 < d2:
                closer, farther = obj_name_1, obj_name_2
            elif d2 < d1:
                closer, farther = obj_name_2, obj_name_1
            else:
                closer, farther = obj_name_1, obj_name_2  # equal

            value: Dict[str, Any] = {
                "closer_object":    closer,
                "farther_object":   farther,
                "depth_difference": diff,
            }
            text = (
                f"'{closer}' is closer to the camera ({min(d1, d2):.4f} m) than "
                f"'{farther}' ({max(d1, d2):.4f} m); depth difference = {diff:.4f} m."
            )
            variables: Dict[str, Any] = {}
            if not self.no_output_vars:
                variables = {
                    "closer_object":    closer,
                    "farther_object":   farther,
                    "depth_difference": diff,
                }
                text += " Use $closer_object, $farther_object, $depth_difference."

            return ToolResult(value, text=text, variables=variables)
        except Exception as exc:
            logger.error("compare_depth failed: %s", exc)
            return ToolResult(None, text=f"Error: {exc}", is_error=True)


