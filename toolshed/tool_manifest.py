# Copyright (c) 2025-2026 NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Static manifest mapping of tool names to their import paths.

End-users may extend this by specifying ``import_path`` in the tool config
for external tools.
"""

TOOL_MANIFEST = {
    # Example tools
    "calculator": "toolshed.tools.calculator:CalculatorTool",
    "greeting": "toolshed.tools.greeting:GreetingTool",
    # Code execution

    "code_executor": "toolshed.tools.code_executor_tool:CodeExecutorTool",
    "vision_ops": "toolshed.tools.vision_ops:VisionOpsTool",
    "metric_ops": "toolshed.tools.metric_ops:MetricOpsTool",
    "metric_ops_srgpt": "toolshed.tools.metric_ops_srgpt:MetricOpsTool",
    "metric_ops_cvbench_depth": "toolshed.tools.metric_ops_cvbench_depth:MetricOpsTool",
    "metric_ops_cvbench_distance": "toolshed.tools.metric_ops_cvbench_distance:MetricOpsTool",
    "size_ops": "toolshed.tools.size_ops:SizeOpsTool",
    "visual_io": "toolshed.tools.visual_io:VisualIO",


    # "roborefer": "toolshed.tools.roborefer:RoboreferTool",

    # "depth_estimator": "toolshed.tools.depth_pro:DepthEstimatorTool",

    # "grasp_generator": "toolshed.tools.grasp_generator:GraspGeneratorTool",
    # Bounding box tool
    "ovmono3d": "toolshed.tools.ovmono3d:OVMono3DTool",
    "ovmono3d_srgpt": "toolshed.tools.ovmono3d_srgpt:OVMono3DTool",
    "pointcloud_to_bbox": "toolshed.tools.pointcloud_to_bbox:BoundingBoxTool",
    "pointcloud_to_bbox_srgpt": "toolshed.tools.pointcloud_to_bbox_srgpt:BoundingBoxTool",
    "qwenvl": "toolshed.tools.qwenvl:QwenVLTool",
    
    "grounding_dino": "toolshed.tools.grounding_dino:GroundingDinoTool",
    "wilddet3d": "toolshed.tools.wilddet3d:WildDet3DTool",
    "wilddet3d_srgpt": "toolshed.tools.wilddet3d_srgpt:WildDet3DTool",
    # Point tools (VLM / Molmo)
    # "vlm": "toolshed.tools.vlm:VLMTool",
    "molmo": "toolshed.tools.molmo:MolmoTool",
    # SAM2 and SAM3 segmentation tools
    "sam2": "toolshed.tools.sam2:Sam2SegmentationTool",
    "sam3": "toolshed.tools.sam3:Sam3SegmentationTool",

    # Depth and cloud point tools
    "depth_pro": "toolshed.tools.depth_pro:DepthEstimatorTool",
    "moge": "toolshed.tools.moge:MoGeTool",
    "unidepth": "toolshed.tools.unidepth:UniDepthTool",
    # "real_depth_estimator": "toolshed.tools.real_depth:DepthEstimatorTool",  # HTTP-based depth from robot

    # Robot control
    "robot": "toolshed.tools.robot:RobotTool",
    "mock_robot": "toolshed.tools.mock_robot:MockRobotTool",
}