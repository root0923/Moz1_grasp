"""
结合2D mask 和 depth image 转化成3D点云
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
from grasp.types import CameraIntrinsics
from grasp.viz import save_ply


def mask_to_pointcloud(
    mask: np.ndarray,
    depth_mm: np.ndarray,
    intrinsics: CameraIntrinsics,
    save_path: Optional[str | Path] = None,
) -> np.ndarray:
    """结合2D mask 和 depth image 转化成3D点云.

    Args:
        mask: (H, W) uint8, 255 = 分割颜色.
        depth_mm: (H, W) uint16. 必须和RGB像素级对齐.
        intrinsics: 相机内参 (fx, fy, cx, cy) 【如果对齐RGB图像像素，则必须用彩色相机内参】.
        save_path: 可选,如果提供就把点云存成 PLY 文件.

    Returns:
        (N, 3) float64 数组.
    """
    if mask.shape != depth_mm.shape:
        raise ValueError(
            f"mask shape {mask.shape} != depth shape {depth_mm.shape}"
        )

    ys, xs = np.where(mask > 0) # 取分割像素

    depths_m = depth_mm[ys, xs].astype(np.float64) / 10000.0  # 0.1mm -> m
    valid = depths_m > 0.0
    xs = xs[valid].astype(np.float64)
    ys = ys[valid].astype(np.float64)
    depths_m = depths_m[valid]

    fx, fy = float(intrinsics.fx), float(intrinsics.fy)
    cx, cy = float(intrinsics.cx), float(intrinsics.cy)

    z = depths_m
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    cloud = np.stack([x, y, z], axis=1)

    if save_path is not None:
        save_ply(cloud, save_path)

    return cloud


def mask_select_pointcloud(
    mask: np.ndarray,
    cloud_hwc: np.ndarray,
    save_path: Optional[str | Path] = None,
) -> np.ndarray:
    """从 SDK 点云里按 mask 选点 (替代 mask_to_pointcloud 的针孔反投影).

    SDK 点云由相机固件用完整标定参数 (含畸变) 计算, 与 depth/RGB 像素对齐,
    因此直接用 mask 下标选点即可.

    Args:
        mask: (H, W) uint8, 255 = 分割颜色. 必须和点云像素级对齐 (同 depth 网格).
        cloud_hwc: (H, W, 3) float, 相机 SDK 按像素给出的点云
            (相机系, 单位 mm, 与 RGB 像素对齐, 无效点为 (0,0,0)).
        save_path: 可选,如果提供就把点云存成 PLY 文件.

    Returns:
        (N, 3) float64 数组, 单位米.
    """
    if cloud_hwc.ndim != 3 or cloud_hwc.shape[2] != 3:
        raise ValueError(f"cloud 应为 (H,W,3), 实际 shape={cloud_hwc.shape}")
    if mask.shape != cloud_hwc.shape[:2]:
        raise ValueError(
            f"mask shape {mask.shape} != cloud shape {cloud_hwc.shape[:2]}"
        )

    pts = cloud_hwc[mask > 0].astype(np.float64)
    # SDK 无效点通常置 (0,0,0), 用 z>0 + finite 过滤; mm -> m
    valid = np.all(np.isfinite(pts), axis=1) & (pts[:, 2] > 0)
    cloud = pts[valid] / 1000.0

    if save_path is not None:
        save_ply(cloud, save_path)

    return cloud


def _main() -> None:
    """测试: 从 tests/data 读 mask+depth,跑 mask_to_pointcloud,存 PLY."""
    import argparse
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        default="./tests/data",
        help="测试场景目录 (需要 mask.png + depth.png)",
    )
    parser.add_argument(
        "--out",
        default="./tests/data/cloud_initial.ply",
        help="PLY 输出路径",
    )
    args = parser.parse_args()

    scene_dir = Path(args.scene)
    mask = cv2.imread(str(scene_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)

    depth_mm = cv2.imread(str(scene_dir / "depth.png"), cv2.IMREAD_ANYDEPTH)
    intrinsics = CameraIntrinsics(
        fx=525.0, fy=525.0,
        cx=319.5, cy=239.5,
    )

    cloud = mask_to_pointcloud(mask, depth_mm, intrinsics, save_path=args.out)

    print(f"scene            : {scene_dir}")
    print(f"mask pixels      : {int(np.count_nonzero(mask))}")
    print(f"cloud points     : {cloud.shape[0]}")
    if cloud.shape[0] > 0:
        print(f"x range [m]      : [{cloud[:, 0].min():.4f}, {cloud[:, 0].max():.4f}]")
        print(f"y range [m]      : [{cloud[:, 1].min():.4f}, {cloud[:, 1].max():.4f}]")
        print(f"z range [m]      : [{cloud[:, 2].min():.4f}, {cloud[:, 2].max():.4f}]")
        print(f"centroid [m]     : {cloud.mean(axis=0).tolist()}")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    _main()
