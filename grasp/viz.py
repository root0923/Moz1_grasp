"""Visualization / debug helpers for the pose_estimate pipeline.

- save_ply: write ASCII PLY readable by open3d / meshlab / pcl_viewer. Use this
  to compare intermediate clouds against C++ outputs ``[initial].ply`` /
  ``[processed].ply`` saved in /opt/stardustpro/trash_detect_data/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_ply(cloud: np.ndarray, path: str | Path) -> None:
    """Write an (N, 3) or (N, 6) array to an ASCII PLY file.

    Args:
        cloud: (N, 3) xyz, or (N, 6) xyzrgb with rgb in 0-255 uint8.
        path: output file path. Parent directory is created if missing.
    """
    cloud = np.asarray(cloud)
    if cloud.ndim != 2 or cloud.shape[1] not in (3, 6):
        raise ValueError(f"cloud must be (N, 3) or (N, 6), got {cloud.shape}")
    n = cloud.shape[0]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    has_rgb = cloud.shape[1] == 6
    with path.open("w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if has_rgb:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")
        for row in cloud:
            if has_rgb:
                f.write(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f} "
                        f"{int(row[3])} {int(row[4])} {int(row[5])}\n")
            else:
                f.write(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}\n")


def load_ply(path: str | Path) -> np.ndarray:
    """读 ASCII PLY (save_ply 的逆操作), 返回 (N, 3) 或 (N, 6).

    兼容 save_ply 写出的 xyz / xyzrgb 两种格式. 仅识别 ASCII 格式 PLY,
    不解析 binary / 带 face 元素等复杂格式.
    """
    path = Path(path)
    rows: list[list[float]] = []
    in_data = False
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not in_data:
                if line == "end_header":
                    in_data = True
                continue
            parts = line.split()
            if len(parts) >= 3:
                rows.append([float(p) for p in parts])
    if not rows:
        return np.zeros((0, 3), dtype=np.float64)
    arr = np.array(rows, dtype=np.float64)
    # save_ply 写出的只有 3 列 (xyz) 或 6 列 (xyzrgb); 其他列截掉
    return arr[:, :3] if arr.shape[1] < 6 else arr[:, :6]
