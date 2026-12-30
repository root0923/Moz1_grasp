"""ICP 配准估计抓取位姿.

公式:
    T_base_grasp = T_base_flange @ T_flange_cam @ T_template_to_scene
    (T_template_grasp 默认 = I, 真实抓取点偏移由 teach 阶段的 T_correction 吸收)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Union

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from grasp.preprocess import DEFAULT_VOXEL_LEAF_SIZE, preprocess_cloud
from grasp.transforms import save_transform
from grasp.viz import load_ply


# 配准距离阈值
DEFAULT_COARSE_DISTANCE = 0.005  # RANSAC 粗匹配 correspondence 距离阈值
DEFAULT_FINE_DISTANCE = 0.010    # ICP 精匹配 max_correspondence_distance

# ICP 体素大小基准 (影响 FPFH 半径)
DEFAULT_ICP_VOXEL_SIZE = 0.005

# 配准后模板点落在场景点云 DEFAULT_FINE_DISTANCE 内的比例, 低于它视为彻底配飞
DEFAULT_MIN_INLIER_RATIO = 0.5


def load_ply_as_numpy(path: Path | str) -> np.ndarray:
    """加载 PLY -> (N,3) numpy. 自动判断 ASCII / binary.

    ASCII 用 viz.load_ply, binary 用 open3d.
    只取 xyz, 丢弃 normal/rgb (后续 compute_fpfh 会重估法向).
    """
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(1024).decode("ascii", errors="ignore")
    if "format ascii" in head:
        cloud = load_ply(path)
    else:
        pcd = o3d.io.read_point_cloud(str(path))
        # 必须拷贝: np.asarray(pcd.points) 是挂在 o3d C++ 内存上的视图,
        # pcd 回收后变成悬垂指针, 后续访问 use-after-free (segfault)
        cloud = np.asarray(pcd.points).copy()
    if cloud.ndim != 2 or cloud.shape[1] < 3 or cloud.shape[0] == 0:
        raise RuntimeError(f"PLY 加载失败或为空: {path} shape={getattr(cloud, 'shape', None)}")
    return np.array(cloud[:, :3], dtype=np.float64, copy=True)


def numpy_to_o3d_with_normals(
    cloud: np.ndarray,
    normal_radius: float = 0.02,
    normal_max_nn: int = 30,
) -> o3d.geometry.PointCloud:
    """(N,3) numpy -> open3d PointCloud + 法向估计 (point-to-plane ICP 用).

    不做 voxel/SOR/cluster, 输入已预处理过.
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(cloud, dtype=np.float64))
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius, max_nn=normal_max_nn,
        )
    )
    return pcd


def compute_fpfh(pcd: o3d.geometry.PointCloud, voxel: float):
    """计算 FPFH 特征描述子, RANSAC 配准用."""
    radius_normal = voxel * 2
    radius_feature = voxel * 5
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius_normal, 30))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius_feature, 100),
    )
    return fpfh


def ransac_registration(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    voxel_size: float,
    distance_threshold: float = DEFAULT_COARSE_DISTANCE,
) -> np.ndarray:
    """基于 FPFH 特征匹配的 RANSAC 粗配准, 返回 4x4 变换矩阵.

    Args:
        source / target: 配准源 / 目标点云 (含法向, FPFH 用).
        voxel_size: FPFH 半径基准 (radius_normal = voxel*2, radius_feature = voxel*5).
        distance_threshold: RANSAC correspondence 距离阈值 (m). 默认 5mm.
    """
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source,
        target,
        compute_fpfh(source, voxel_size),
        compute_fpfh(target, voxel_size),
        True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        4,
        [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
    )
    return result.transformation


def _extract_points(cloud) -> np.ndarray:
    """o3d PointCloud 或 (N,3) ndarray -> (N,3) numpy (o3d 对象存活期间提取)."""
    if isinstance(cloud, np.ndarray):
        return np.asarray(cloud, dtype=np.float64)
    return np.asarray(cloud.points, dtype=np.float64)


def _extract_normals(cloud) -> Optional[np.ndarray]:
    """o3d PointCloud -> (N,3) 法向; ndarray 或无法向时返回 None."""
    if isinstance(cloud, np.ndarray):
        return None
    normals = np.asarray(cloud.normals, dtype=np.float64)
    return normals if normals.shape[0] == len(cloud.points) else None


def icp_refine(
    source,
    target,
    init: np.ndarray,
    max_correspondence_distance: float = DEFAULT_FINE_DISTANCE,
    max_iter: int = 50,
    tol: float = 1e-6,
    method: str = "point_to_point",
) -> np.ndarray:
    """ICP 精配准, 手写实现 (规避 Open3D segfault).

    默认 point-to-point (SVD 闭式解, Kabsch-Umeyama). 想用 point-to-plane 传 method="point_to_plane".

    Args:
        source: 源点云, (N,3) ndarray 或 o3d PointCloud.
        target: 目标点云, (M,3) ndarray 或 o3d PointCloud
            (point-to-plane 模式需要 target 法向).
        init: 初始变换 (4x4).
        max_correspondence_distance: 配对距离阈值 (m). 默认 10mm.
        max_iter: 最大迭代次数.
        tol: 收敛阈值 (loss 改变量小于此值停止).
        method: "point_to_point" (默认) 或 "point_to_plane".

    Returns:
        4x4 变换矩阵.
    """
    if method == "point_to_point":
        return _icp_refine_point_to_point(
            _extract_points(source), _extract_points(target),
            init, max_correspondence_distance, max_iter, tol,
        )
    if method == "point_to_plane":
        tgt_normals = _extract_normals(target)
        if tgt_normals is None:
            raise ValueError("point_to_plane 需要 target 带法向 (o3d PointCloud 已 estimate_normals)")
        return _icp_refine_point_to_plane(
            _extract_points(source), _extract_points(target), tgt_normals,
            init, max_correspondence_distance, max_iter, tol,
        )
    raise ValueError(f"unknown method: {method!r}, expected 'point_to_point' or 'point_to_plane'")


def _icp_refine_point_to_point(
    src_pts: np.ndarray,
    tgt_pts: np.ndarray,
    init: np.ndarray,
    max_correspondence_distance: float,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    """point-to-point ICP (手写, Kabsch-Umeyama SVD 闭式解).

    每次迭代:
        1. 变换源点: s_i' = R · s_i + t
        2. cKDTree 找最近邻 + 距离阈值过滤
        3. 求 (R_delta, t_delta) 最小化 sum |R_delta · s_i' + t_delta - t_i|^2
           - 去质心: s_c = s_i' - mean(s_i'),  t_c = t_i - mean(t_i')
           - 叉协方差 H = s_c^T @ t_c  (3x3)
           - SVD: H = U S V^T
           - R_delta = V @ diag(1, 1, det(V @ U^T)) @ U^T  (最后一项处理反射)
           - t_delta = mean(t_i') - R_delta @ mean(s_i')
        4. 累积: R = R_delta @ R,  t = R_delta @ t + t_delta

    point-to-point 不依赖 target 法向, 收敛比 point-to-plane 慢但更鲁棒 (大残差时不会卡局部最优).
    """
    src_pts = np.asarray(src_pts, dtype=np.float64)
    tgt_pts = np.asarray(tgt_pts, dtype=np.float64)

    if len(src_pts) == 0 or len(tgt_pts) == 0:
        raise RuntimeError("ICP 失败: 空点云")

    tree = cKDTree(tgt_pts)

    T_init = np.ascontiguousarray(init, dtype=np.float64).copy()
    R = T_init[:3, :3].copy()
    t = T_init[:3, 3].copy()

    prev_loss = np.inf
    for iteration in range(max_iter):
        # 变换源点
        src_t = (R @ src_pts.T).T + t  # (N, 3)

        # 找最近邻
        distances, indices = tree.query(src_t, k=1)  # (N,)

        # 距离阈值过滤
        valid_mask = distances <= max_correspondence_distance
        n_valid = int(np.sum(valid_mask))
        if n_valid < 3:
            print(f"  ICP iter {iteration}: 有效配对 {n_valid} < 3, 停止")
            break

        src_valid = src_t[valid_mask]                          # (M, 3)
        matched_t = tgt_pts[indices[valid_mask]]              # (M, 3)

        # 当前 loss (用变换后的源点和匹配点的距离平方和, SVD 解完会单调下降)
        loss = float(np.sum(distances[valid_mask] ** 2))

        # Kabsch-Umeyama: 求 R_delta 使 R_delta @ src_valid ≈ matched_t
        src_centroid = src_valid.mean(axis=0)
        tgt_centroid = matched_t.mean(axis=0)
        src_centered = src_valid - src_centroid               # (M, 3)
        tgt_centered = matched_t - tgt_centroid               # (M, 3)
        H = src_centered.T @ tgt_centered                      # (3, 3)
        U, _, Vt = np.linalg.svd(H)
        V = Vt.T
        # 处理反射: 若 det(V @ U^T) < 0, 翻 V 最后一列
        d = np.sign(np.linalg.det(V @ U.T))
        D = np.diag([1.0, 1.0, d])
        R_delta = V @ D @ U.T

        # 平移增量
        t_delta = tgt_centroid - R_delta @ src_centroid

        # 累积变换 (src_t = R @ src + t, 我们要 R_delta @ src_t + t_delta ≈ matched)
        R = R_delta @ R
        t = R_delta @ t + t_delta

        print(f"  ICP iter {iteration}: pairs={n_valid}, loss={loss:.6e}, |t_delta|={np.linalg.norm(t_delta):.4e}")
        if abs(prev_loss - loss) < tol:
            print(f"  收敛 (loss 改变量 < {tol})")
            break
        prev_loss = loss

    T_out = np.eye(4)
    T_out[:3, :3] = R
    T_out[:3, 3] = t
    return T_out


def _icp_refine_point_to_plane(
    src_pts: np.ndarray,
    tgt_pts: np.ndarray,
    tgt_normals: np.ndarray,
    init: np.ndarray,
    max_correspondence_distance: float,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    """point-to-plane ICP (手动实现, 小角度近似 + lstsq).

    Open3D 的 registration_icp + TransformationEstimationPointToPlane 在某些
    环境下 segfault. 这里手写 point-to-plane ICP, 用 scipy.cKDTree 找最近邻,
    numpy.linalg.lstsq 解最小二乘. 算法等价, 代码路径独立.

    每次迭代:
        1. 变换源点: s_i' = R · s_i + t
        2. cKDTree 找最近邻 + 距离阈值过滤
        3. 小角度近似 R ≈ I + [ω]_×
        4. 解 A · [ω; Δt] = -r
           - A 行 = [s_i' × n_i, n_i]  (1×6)
           - r_i = (s_i' - t_i) · n_i  (当前残差)
        5. Rodrigues 公式构造 R_delta, 累积变换

    point-to-plane 需要 target 法向, 收敛比 point-to-point 快, 但大残差时容易卡局部最优.
    """
    src_pts = np.asarray(src_pts, dtype=np.float64)
    tgt_pts = np.asarray(tgt_pts, dtype=np.float64)
    tgt_normals = np.asarray(tgt_normals, dtype=np.float64)

    if len(src_pts) == 0 or len(tgt_pts) == 0:
        raise RuntimeError("ICP 失败: 空点云")
    if tgt_normals.shape[0] != len(tgt_pts):
        raise RuntimeError("target 没有法向, 跑 estimate_normals 先")

    tree = cKDTree(tgt_pts)

    T_init = np.ascontiguousarray(init, dtype=np.float64).copy()
    R = T_init[:3, :3].copy()
    t = T_init[:3, 3].copy()

    prev_loss = np.inf
    for iteration in range(max_iter):
        # 变换源点
        src_t = (R @ src_pts.T).T + t  # (N, 3)

        # 找最近邻 (vectorized)
        distances, indices = tree.query(src_t, k=1)  # (N,)

        # 距离阈值过滤
        valid_mask = distances <= max_correspondence_distance
        n_valid = int(np.sum(valid_mask))
        if n_valid < 6:
            print(f"  ICP iter {iteration}: 有效配对 {n_valid} < 6, 停止")
            break

        src_valid = src_t[valid_mask]
        matched_t = tgt_pts[indices[valid_mask]]
        matched_n = tgt_normals[indices[valid_mask]]

        # point-to-plane 最小二乘
        # cost_i ≈ (s_i' - t_i) · n_i + ω · (s_i' × n_i) + Δt · n_i
        residual = np.sum((src_valid - matched_t) * matched_n, axis=1)  # (s_i' - t_i) · n_i
        cross = np.cross(src_valid, matched_n)                          # s_i' × n_i
        A = np.hstack([cross, matched_n])                               # (N, 6)
        b = -residual                                                   # (N,)

        x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        omega = x[:3]
        t_delta = x[3:6]

        # Rodrigues 旋转增量
        theta = float(np.linalg.norm(omega))
        if theta > 1e-12:
            axis = omega / theta
            K = np.array([
                [0, -axis[2], axis[1]],
                [axis[2], 0, -axis[0]],
                [-axis[1], axis[0], 0],
            ])
            R_delta = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
        else:
            R_delta = np.eye(3)

        # 累积变换
        R = R_delta @ R
        t = R_delta @ t + t_delta

        loss = float(np.sum(residual ** 2))
        print(f"  ICP iter {iteration}: pairs={n_valid}, loss={loss:.6e}, |omega|={theta:.4e}")
        if abs(prev_loss - loss) < tol:
            print(f"  收敛 (loss 改变量 < {tol})")
            break
        prev_loss = loss

    T_out = np.eye(4)
    T_out[:3, :3] = R
    T_out[:3, 3] = t
    return T_out


def register_template_to_scene(
    template_cloud: np.ndarray,
    scene_cloud: np.ndarray,
    voxel_size: float = 0.005,
) -> np.ndarray:
    """模板点云配准到场景点云, 返回 T (4,4).

    输入应为已预处理的点云 (voxel + SOR + cluster 在外部完成). 这里只估法向 + RANSAC + ICP.

    Args:
        template_cloud: (N,3) 模板点云 (m), 已预处理.
        scene_cloud: (M,3) 场景点云 (m), 已预处理.
        voxel_size: 配准用体素大小 (m), 影响 FPFH 半径 + RANSAC 距离阈值.

    Returns:
        (4,4) 变换矩阵 T, 把 template 对齐到 scene (template -> scene).
    """
    template_pp = numpy_to_o3d_with_normals(template_cloud)
    scene_pp = numpy_to_o3d_with_normals(scene_cloud)
    print(f"template: {len(template_pp.points)} pts")
    print(f"scene   : {len(scene_pp.points)} pts")

    T_ransac = ransac_registration(template_pp, scene_pp, voxel_size)
    print(f"after RANSAC:\n{T_ransac}")
    ransac_mean_dist, ransac_inlier_ratio = registration_quality(T_ransac, template_cloud, scene_cloud)
    print(f"RANSAC 精度: 平均最近邻距离 {ransac_mean_dist * 1000:.2f} mm, 配准率 {ransac_inlier_ratio:.2f}")

    T_icp = icp_refine(template_pp, scene_pp, T_ransac)
    print(f"after ICP:\n{T_icp}")
    return T_icp


def registration_quality(T: np.ndarray, template_cloud: np.ndarray, scene_cloud: np.ndarray,
                         max_distance: float = DEFAULT_FINE_DISTANCE) -> tuple[float, float]:
    """模板按 T 变换后, 到场景点云的平均最近邻距离 (m) 和 max_distance 内的配准率.

    RANSAC 初值带随机性, 物体近似对称时 ICP 会落到别的局部最优甚至彻底配飞;
    残差和配准率是判断这次结果能不能信的依据.
    """
    dist = cKDTree(scene_cloud).query((T[:3, :3] @ template_cloud.T).T + T[:3, 3])[0]
    return float(dist.mean()), float((dist <= max_distance).mean())


def estimate_T_base_grasp(
    cloud: np.ndarray,
    T_base_flange: np.ndarray,
    T_flange_cam: np.ndarray,
    *,
    template_path: Union[str, Path],
    icp_voxel_size: float = DEFAULT_ICP_VOXEL_SIZE,
    min_inlier_ratio: float = DEFAULT_MIN_INLIER_RATIO,
    voxel_leaf_size: float = DEFAULT_VOXEL_LEAF_SIZE,
    enable_cluster: bool = True,
    save_dir: Optional[Path] = None,
) -> np.ndarray:
    """估计 base 系下抓取位姿 T_base_grasp (4x4).

    流程: 加载模板 PLY -> 与场景同一套 preprocess_cloud -> ICP 配准 (template -> scene)
    -> 配准质量检查 -> 乘 T_base_flange @ T_flange_cam 转 base 系.
    模板文件里存的是 template 命令选出的原始点云 (质心置零), 不需要提前预处理.

    T_template_grasp 默认 = I (模板系下抓取点 = 模板原点).
    真实抓取点偏移由 teach 阶段的 T_correction 吸收:
        T_target = T_base_grasp @ T_correction

    Args:
        cloud: (N,3) **已预处理**的场景点云 (cam 系, m). 通常来自 preprocess_cloud.
        T_base_flange: 拍照时刻法兰在 base 系下的位姿 (4x4).
        T_flange_cam: 手眼标定 (cam -> flange, 4x4).
        template_path: ICP 模板 PLY 路径 (原始选点云, 质心置零).
        icp_voxel_size: ICP 体素大小 (m), 影响 FPFH 半径 + RANSAC 距离阈值.
        min_inlier_ratio: 配准率低于它就报错 (彻底配飞的结果不能拿来驱动机器人).
        voxel_leaf_size: 模板预处理体素边长 (m), 与场景预处理用同一个值.
        enable_cluster: 模板预处理是否做最大簇提取.
        save_dir: 中间产物保存目录. None 不存.

    Returns:
        T_base_grasp (4x4): base 系下抓取位姿.
    """
    cloud = np.asarray(cloud, dtype=np.float64)
    if cloud.ndim != 2 or cloud.shape[1] != 3:
        raise ValueError(f"cloud 应为 (N,3), 实际 {cloud.shape}")

    print("\n========== [step 3] ICP 配准 (template -> scene) ==========")
    print(f"template : {template_path}")
    print(f"voxel    : {icp_voxel_size} m")
    print(f"scene    : {cloud.shape[0]} pts (已 step2 预处理)")

    template_np = load_ply_as_numpy(Path(template_path))
    n_template_raw = template_np.shape[0]
    template_np = preprocess_cloud(template_np, voxel_leaf_size=voxel_leaf_size, enable_cluster=enable_cluster)
    print(f"template : {n_template_raw} -> {template_np.shape[0]} pts (与场景同一套预处理)")

    T_template_to_scene = register_template_to_scene(
        template_np, cloud, voxel_size=icp_voxel_size,
    )

    mean_dist, inlier_ratio = registration_quality(T_template_to_scene, template_np, cloud)
    print(f"配准质量: 平均最近邻距离 {mean_dist * 1000:.2f} mm, 配准率 {inlier_ratio:.2f}")
    if inlier_ratio < min_inlier_ratio:
        raise RuntimeError(
            f"配准失败: 配准率 {inlier_ratio:.2f} < {min_inlier_ratio}, 平均距离 {mean_dist * 1000:.1f} mm. "
            f"重试一次; 仍失败就检查分割 mask 和模板"
        )

    # T_template_grasp = I, 真实偏移由 T_correction 吸收
    T_cam_grasp = T_template_to_scene
    T_base_grasp = (
        np.asarray(T_base_flange, dtype=np.float64)
        @ np.asarray(T_flange_cam, dtype=np.float64)
        @ T_cam_grasp
    )
    print(f"T_base_grasp:\n{T_base_grasp}")

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_transform(save_dir / "03_icp_transform.npy", T_template_to_scene,
                       title="ICP 变换 T_template_to_scene (cam 系)")
        np.savez(
            save_dir / "03_grasp_pose_cam.npz",
            method="icp",
            T_template_to_scene=T_template_to_scene,
            T_base_grasp=T_base_grasp,
            template_path=str(template_path),
            voxel_size=icp_voxel_size,
            mean_dist=mean_dist,
            inlier_ratio=inlier_ratio,
        )
        print(f"saved -> {save_dir / '03_icp_transform.npy'}")
        print(f"saved -> {save_dir / '03_grasp_pose_cam.npz'}")

    return T_base_grasp


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--template",
        required=True,
        help="模板 PLY 路径 (例如 tasks/<task>/template.ply)",
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="场景 PLY 路径 (例如 tasks/<task>/run_*/02_cloud_processed.ply)",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.005,
        help="配准体素大小 (m), 影响 FPFH 半径 + RANSAC 距离阈值 (默认 5mm)",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="保存变换矩阵的 .npy 路径 (可选)",
    )
    args = parser.parse_args()

    template_cloud = load_ply_as_numpy(Path(args.template))
    scene_cloud = load_ply_as_numpy(Path(args.scene))
    print(f"template raw: {template_cloud.shape}")
    print(f"scene raw   : {scene_cloud.shape}")

    T = register_template_to_scene(
        template_cloud,
        scene_cloud,
        voxel_size=args.voxel_size,
    )

    print(f"\nfinal T (template -> scene):\n{T}")
    if args.save:
        np.save(args.save, T)
        print(f"saved -> {args.save}")


if __name__ == "__main__":
    _main()
