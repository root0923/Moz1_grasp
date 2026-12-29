"""Data types for the pose_estimate pipeline.

Conventions
-----------
- mask: np.ndarray, shape (H, W), dtype uint8, full-image coordinates, 255 = foreground.
- depth: np.ndarray, shape (H, W), dtype uint16, units = 0.1mm.
- camera frame: standard optical frame (X right, Y down, Z forward).
- positions/orientations: float64, orientation as [x, y, z, w] (scipy / ROS convention).
"""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_json(cls, path: str | Path) -> "CameraIntrinsics":
        """从 save_intrinsics.py 写出的 JSON 读内参.

        期望字段: fx / fy / cx / cy (顶层). 也会保存完整 intrinsic_matrix,
        但本类只用四个标量.
        """
        data = json.loads(Path(path).read_text())
        return cls(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
        )
