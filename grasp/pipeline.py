"""高层接口: mask + 点云 -> T_base_grasp (base 系物体位姿) -> T_target (目标末端位姿).

组合三个底层模块:
    1. cloud_from_mask.mask_select_pointcloud: mask 选点 -> 原始点云
    2. preprocess.preprocess_cloud          : 降采样 + SOR + 最大簇 -> 干净点云
    3. icp_pose.estimate_T_base_grasp       : ICP 配准模板 -> T_base_grasp (base 系)

移植自 manip_ws/pose_estimate/pipeline.py, 去掉了对称物体消歧.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

from grasp.cloud_from_mask import mask_select_pointcloud, mask_to_pointcloud
from grasp.icp_pose import DEFAULT_ICP_VOXEL_SIZE, DEFAULT_MIN_INLIER_RATIO, estimate_T_base_grasp
from grasp.preprocess import DEFAULT_VOXEL_LEAF_SIZE, preprocess_cloud
from grasp.segment import pick_instance, segment, visualize
from grasp.transforms import format_pose, save_transform
from grasp.types import CameraIntrinsics

MaskLike = Union[str, Path, np.ndarray]
DepthLike = Union[str, Path, np.ndarray]


def load_mask_depth(mask: MaskLike, depth: DepthLike) -> Tuple[np.ndarray, np.ndarray]:
    """从路径或数组获取 mask/depth. 已是数组则直接返回 (mask 二值化).

    Args:
        mask: 路径 (str/Path) 或 (H,W) uint8 数组. 任意值 >0 视为前景.
        depth: 路径 (str/Path) 或 (H,W) uint16 数组, 0.1mm.

    Returns:
        (mask, depth_mm): 两个 (H,W) ndarray, shape 一致.
    """
    if isinstance(mask, np.ndarray):
        mask_arr = mask
    else:
        mask_arr = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        if mask_arr is None:
            raise FileNotFoundError(f"读 mask 失败: {mask}")
    if mask_arr.ndim != 2:
        raise ValueError(f"mask 应为 (H,W) 灰度, 实际 shape={mask_arr.shape}")
    _, mask_arr = cv2.threshold(mask_arr, 127, 255, cv2.THRESH_BINARY)

    if isinstance(depth, np.ndarray):
        depth_arr = depth
    else:
        depth_arr = cv2.imread(str(depth), cv2.IMREAD_ANYDEPTH)
        if depth_arr is None:
            raise FileNotFoundError(f"读 depth 失败: {depth}")
    if depth_arr.ndim != 2:
        raise ValueError(f"depth 应为 (H,W) uint16, 实际 shape={depth_arr.shape}")

    if mask_arr.shape != depth_arr.shape:
        raise ValueError(f"mask shape {mask_arr.shape} != depth shape {depth_arr.shape}")
    return mask_arr, depth_arr


def estimate_grasp_pose(
    mask: MaskLike,
    depth: DepthLike,
    intrinsics: CameraIntrinsics,
    *,
    T_base_flange: np.ndarray,
    T_flange_cam: np.ndarray,
    template_path: Union[str, Path],
    icp_voxel_size: float = DEFAULT_ICP_VOXEL_SIZE,
    min_inlier_ratio: float = DEFAULT_MIN_INLIER_RATIO,
    voxel_leaf_size: float = DEFAULT_VOXEL_LEAF_SIZE,
    cloud_hwc: Optional[np.ndarray] = None,
    save_dir: Optional[Path] = None,
    enable_cluster: bool = True,
) -> np.ndarray:
    """mask + depth (或 SDK 点云) + 模板 -> T_base_grasp (base 系物体位姿, 4x4).

    点云来源二选一:
        - cloud_hwc 不为 None: SDK 点云按 mask 选点, 固件/SDK 已做畸变校正,
          忽略 depth/intrinsics (推荐, 新流程用).
        - cloud_hwc 为 None: mask + depth 针孔反投影 (旧流程兼容).

    Args:
        mask: (H,W) uint8 数组, 或 PNG 路径. 任意值 >0 视为前景.
        depth: (H,W) uint16 数组 (0.1mm), 或 PNG 路径.
        intrinsics: 相机内参.
        T_base_flange: 拍照时刻法兰在 base 系下的位姿 (4x4).
        T_flange_cam: 手眼标定 (cam -> flange, 4x4).
        template_path: ICP 模板 PLY 路径 (例如 tasks/<task>/template.ply).
        icp_voxel_size: ICP 体素大小 (m), 影响 FPFH 半径 + RANSAC 距离阈值.
        min_inlier_ratio: 配准率低于它就报错, 见 icp_pose.registration_quality.
        voxel_leaf_size: 预处理体素降采样边长 (m), 场景和模板统一用这一套.
        cloud_hwc: (H,W,3) SDK 点云 (相机系, 单位 mm), 必须与 mask 像素对齐.
        save_dir: 中间文件保存目录 (01_cloud_initial.ply, 02_cloud_processed.ply,
            03_icp_transform.npy, 03_grasp_pose_cam.npz). None 不存.
        enable_cluster: 预处理是否做最大簇提取 (场景和模板都适用). False 时只做 降采样 + SOR.

    Returns:
        T_base_grasp (4x4): base 系下物体位姿.
    """
    mask_arr, depth_arr = load_mask_depth(mask, depth)

    # step 1: 生成原始点云 (SDK 点云选点 或 针孔反投影)
    print("\n========== [step 1] 点云生成 ==========")
    cloud_ply = save_dir / "01_cloud_initial.ply" if save_dir is not None else None
    if cloud_hwc is not None:
        print("方式  : SDK 点云 + mask 选点")
        print(f"mask  shape={mask_arr.shape}  前景像素={int(np.count_nonzero(mask_arr))}")
        print(f"cloud shape={cloud_hwc.shape}  dtype={cloud_hwc.dtype}")
        cloud_raw = mask_select_pointcloud(mask_arr, cloud_hwc, save_path=cloud_ply)
    else:
        print("方式  : mask + depth 针孔反投影")
        print(f"mask  shape={mask_arr.shape}  前景像素={int(np.count_nonzero(mask_arr))}")
        print(f"depth shape={depth_arr.shape} dtype={depth_arr.dtype}")
        cloud_raw = mask_to_pointcloud(mask_arr, depth_arr, intrinsics, save_path=cloud_ply)
    print(f"raw cloud  : {cloud_raw.shape[0]} pts")
    if cloud_raw.shape[0] < 10:
        raise RuntimeError(f"原始点云点数过少 ({cloud_raw.shape[0]}), 检查 mask/depth 是否对齐")

    # step 2: 预处理 (voxel + SOR + 最大簇)
    print("\n========== [step 2] SOR + 最大簇 ==========")
    print(f"input  : {cloud_raw.shape[0]} pts")
    pp_ply = save_dir / "02_cloud_processed.ply" if save_dir is not None else None
    cloud_pp = preprocess_cloud(
        cloud_raw, voxel_leaf_size=voxel_leaf_size, save_path=pp_ply,
        enable_cluster=enable_cluster,
    )
    print(f"output : {cloud_pp.shape[0]} pts")
    if cloud_pp.shape[0] < 10:
        raise RuntimeError(f"预处理后点数过少 ({cloud_pp.shape[0]}), 可能 SOR 剔太多或聚类失败")

    # step 3: ICP 估计 T_base_grasp
    return estimate_T_base_grasp(
        cloud_pp,
        T_base_flange,
        T_flange_cam,
        template_path=template_path,
        icp_voxel_size=icp_voxel_size,
        min_inlier_ratio=min_inlier_ratio,
        voxel_leaf_size=voxel_leaf_size,
        enable_cluster=enable_cluster,
        save_dir=save_dir,
    )


def save_debug_frame(debug_dir: Path, prefix: str, frame, mask: np.ndarray, vis: np.ndarray) -> None:
    """存一帧的调试图: rgb / mask / depth (16-bit, 0.1mm) / depth_vis / 分割叠加."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    jpeg = [cv2.IMWRITE_JPEG_QUALITY, 90]
    cv2.imwrite(str(debug_dir / f"{prefix}_rgb.jpg"), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), jpeg)
    cv2.imwrite(str(debug_dir / f"{prefix}_mask.png"), mask)
    cv2.imwrite(str(debug_dir / f"{prefix}_depth.png"), frame.depth)  # 16-bit PNG, 0.1mm
    valid = frame.depth[frame.depth > 0]
    if valid.size:
        lo, hi = np.percentile(valid, [1, 99])
        hi = max(hi, lo + 1)
        norm = np.clip((frame.depth.astype(np.float32) - lo) / (hi - lo), 0, 1)
        norm[frame.depth == 0] = 0
        depth_vis = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        cv2.imwrite(str(debug_dir / f"{prefix}_depth_vis.png"), depth_vis)
    cv2.imwrite(str(debug_dir / f"{prefix}_vis.jpg"), vis, jpeg)
    print(f"[debug] rgb/mask/depth/vis -> {debug_dir} (前缀 {prefix}_)")


def segment_target(seg, rgb: np.ndarray, task):
    """按任务配置分割一帧: 任务写了 exemplar 就用示例图提示, 否则用文本提示 prompt."""
    if task.exemplar is not None:
        ref_rgb, box_xywh = task.exemplar.load()
        print(f"[seg] 示例图提示: {task.exemplar.image_path.name} + 目标图拼接, 框 {box_xywh}")
        return segment(seg, rgb, None, exemplar=(ref_rgb, box_xywh))
    print(f"[seg] 文本提示: {task.prompt!r}")
    return segment(seg, rgb, task.prompt)


def perceive_target(cam, seg, task, T_base_flange: np.ndarray, T_flange_cam: np.ndarray, save_dir: Path,
                    T_correction: Optional[np.ndarray] = None):
    """拍照 + 分割 + 估物体位姿 (+ 应用示教修正), 返回 (T_base_grasp, T_target).

    T_correction 为 None 时只估物体位姿, T_target 返回 None.

    Args:
        cam / seg: OrbbecCamera 与 Sam3Segmenter.
        task: 任务配置 (prompt 或 exemplar, instance_idx, mask_dilate_px, template, 配准参数).
        T_base_flange: 拍照时刻法兰在 base 系下的位姿 (4x4). 机械臂此刻必须静止.
        T_flange_cam: 手眼标定 (cam -> flange, 4x4).
        save_dir: 中间文件保存目录.
        T_correction: 示教得到的修正变换 (4x4), T_target = T_base_grasp @ T_correction.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    frame = cam.capture()
    prefix = time.strftime("%Y%m%d_%H%M%S")

    result = segment_target(seg, frame.rgb, task)
    mask, chosen = pick_instance(result, task.instance_idx, task.mask_dilate_px)
    save_debug_frame(save_dir / "seg_debug", prefix, frame, mask,
                     visualize(frame.rgb, result, chosen["index"]))

    T_base_grasp = estimate_grasp_pose(
        mask=mask,
        depth=frame.depth,
        intrinsics=frame.intrinsics,
        cloud_hwc=frame.cloud_hwc,
        T_base_flange=T_base_flange,
        T_flange_cam=T_flange_cam,
        template_path=task.template,
        icp_voxel_size=task.icp_voxel_size,
        voxel_leaf_size=task.voxel_leaf_size,
        save_dir=save_dir,
    )
    save_transform(save_dir / "04_grasp_target.npy", T_base_grasp, title="物体位姿 T_base_grasp (base 系, ICP)")
    print(f"[pose] T_base_grasp: {format_pose(T_base_grasp)}")

    T_target = None
    if T_correction is not None:
        T_target = T_base_grasp @ T_correction
        save_transform(save_dir / "05_target.npy", T_target, title="目标末端位姿 = T_base_grasp @ T_correction (base 系)")
        print(f"[pose] T_target   : {format_pose(T_target)}")
    return T_base_grasp, T_target
