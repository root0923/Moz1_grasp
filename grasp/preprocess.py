"""点云预处理: 降采样 + SOR 离群点去除 + 欧式聚类.

算法:
    1. StatisticalOutlierRemoval (SOR):
       对每个点 p, 计算到 K=50 个最近邻的平均距离 (不包括 p 自己).
       然后计算所有点这个平均距离的全局均值 μ 和标准差 σ.
       保留平均距离 <= μ + 1.0 * σ 的点.
    2. EuclideanClusterExtraction:
       BFS 聚类, 容差 = 0.02 m. 最小簇大小 = N / 10 (自适应),
       最大 = 50000. 保留最大簇.

"""
from __future__ import annotations
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from grasp.viz import save_ply

DEFAULT_SOR_MEANK = 50
DEFAULT_SOR_STD = 1.0
DEFAULT_CLUSTER_TOL = 0.02
DEFAULT_CLUSTER_MIN_RATIO = 0.1
DEFAULT_CLUSTER_MAX_SIZE = 50000
DEFAULT_VOXEL_LEAF_SIZE = 0.0025  # 2.5mm (场景和模板统一)


def statistical_outlier_removal(
    cloud: np.ndarray,
    meank: int = DEFAULT_SOR_MEANK,
    std_mult: float = DEFAULT_SOR_STD,
) -> np.ndarray:
    """剔除离群点.

    对每个点计算到 ``meank`` 个最近邻的平均距离.
    然后计算所有点这个平均距离的全局均值和标准差,
    保留平均距离 <= mean + std_mult * std 的点.

    Args:
        cloud: (N, 3) 输入点云.
        meank: 邻居数 (PCL meanK).
        std_mult: 标准差倍数 (PCL StddevMulThresh).

    Returns:
        (M, 3) 过滤后的点 (M <= N).
    """
    cloud = np.asarray(cloud, dtype=np.float64)
    n = cloud.shape[0]
    if n <= meank + 1:
        # 点数太少【小于预设需要计算的近邻点】, KNN 查询找不到 meank 个邻居. 直接返回
        return cloud

    tree = cKDTree(cloud)
    # 查询 k=meank+1; 第一列是查询点自己 (距离 0).
    k_query = meank + 1
    dists, _ = tree.query(cloud, k=k_query)
    # 到邻居的平均距离 (跳过第 0 列的自己)
    nn_dists = dists[:, 1:]  # shape (N, meank)
    per_point_mean = nn_dists.mean(axis=1)

    global_mean = per_point_mean.mean()
    global_std = per_point_mean.std()
    threshold = global_mean + std_mult * global_std
    keep_mask = per_point_mean <= threshold
    return cloud[keep_mask]


def keep_largest_cluster(
    cloud: np.ndarray,
    tol: float = DEFAULT_CLUSTER_TOL,
    min_size: int | None = None,
    max_size: int = DEFAULT_CLUSTER_MAX_SIZE,
    min_ratio: float = DEFAULT_CLUSTER_MIN_RATIO,
) -> np.ndarray:
    """保留最大簇.

    基于 KDTree 球查询 (半径 = tol) 的 BFS.
    大小在 [min_size, max_size] 之间的簇为有效; 有效簇中取最大者返回.
    若无簇满足 min_size, 则退化为返回最大簇.

    Args:
        cloud: (N, 3) 输入点云.
        tol: 聚类容差, 单位米.
        min_size: 最小簇大小. None 时用 ceil(N * min_ratio).
        max_size: 最大簇大小.
        min_ratio: min_size 为 None 时用来推导 min_size 的比例.

    Returns:
        (M, 3) 最大有效簇的点.
    """
    cloud = np.asarray(cloud, dtype=np.float64)
    n = cloud.shape[0]

    if min_size is None:
        min_size = max(1, int(n * min_ratio))

    tree = cKDTree(cloud)
    visited = np.zeros(n, dtype=bool)
    cluster_sizes: list[int] = []
    cluster_assignments = np.full(n, -1, dtype=np.int32)

    # 用迭代 BFS 避免大点云的 Python 递归限制
    cluster_id = 0
    for seed in range(n):
        if visited[seed]:
            continue
        # 新簇
        stack = [seed]
        size = 0
        while stack:
            cur = stack.pop()
            if visited[cur]:
                continue
            visited[cur] = True
            cluster_assignments[cur] = cluster_id
            size += 1
            neighbors = tree.query_ball_point(cloud[cur], r=tol)
            for nb in neighbors:
                if not visited[nb]:
                    stack.append(nb)
        cluster_sizes.append(size)
        cluster_id += 1

    # 取满足大小约束的最大簇
    valid_clusters = [
        i for i, sz in enumerate(cluster_sizes)
        if min_size <= sz <= max_size
    ]
    if valid_clusters:
        best = max(valid_clusters, key=lambda i: cluster_sizes[i])
    else:
        # 退化: 取最大簇, 不考虑大小约束
        best = max(range(len(cluster_sizes)), key=lambda i: cluster_sizes[i])

    keep_mask = cluster_assignments == best
    return cloud[keep_mask]


def voxel_downsample(
    cloud: np.ndarray,
    leaf_size: float = DEFAULT_VOXEL_LEAF_SIZE,
) -> np.ndarray:
    """体素降采样: 每个 leaf_size^3 体素内的点取均值替换.

    Args:
        cloud: (N, 3) 输入点云.
        leaf_size: 体素边长 (m). 默认 2.5mm. 0 表示不降采样.

    Returns:
        (M, 3) 降采样后点云, M <= N.
    """
    cloud = np.asarray(cloud, dtype=np.float64)
    if leaf_size <= 0.0 or cloud.shape[0] == 0:
        return cloud
    # 量化到体素栅格
    voxels = np.floor(cloud / leaf_size).astype(np.int64)
    # 唯一体素 + 反向索引 + 每个体素点数
    _, inverse, counts = np.unique(
        voxels, axis=0, return_inverse=True, return_counts=True
    )
    # 每个体素内所有点求和, 再除以点数得质心
    summed = np.zeros((len(counts), cloud.shape[1]), dtype=np.float64)
    np.add.at(summed, inverse, cloud)
    centroids = summed / counts[:, None]
    return centroids


def preprocess_cloud(
    cloud: np.ndarray,
    sor_meank: int = DEFAULT_SOR_MEANK,
    sor_std: float = DEFAULT_SOR_STD,
    cluster_tol: float = DEFAULT_CLUSTER_TOL,
    cluster_min_ratio: float = DEFAULT_CLUSTER_MIN_RATIO,
    cluster_max_size: int = DEFAULT_CLUSTER_MAX_SIZE,
    voxel_leaf_size: Optional[float] = DEFAULT_VOXEL_LEAF_SIZE,
    save_path: Optional[str | Path] = None,
    enable_cluster: bool = True,
) -> np.ndarray:
    """跑 体素降采样 + SOR + 最大簇提取.

    Args:
        voxel_leaf_size: 体素边长 (m). None 或 0 表示不降采样.
            默认 2.5mm. 场景和模板统一用这个值.
        enable_cluster: False 时跳过最大簇提取, 只做 降采样 + SOR.
    """
    if cloud.shape[0] == 0:
        return cloud

    if voxel_leaf_size is not None and voxel_leaf_size > 0:
        cloud = voxel_downsample(cloud, leaf_size=voxel_leaf_size)

    sor_filtered = statistical_outlier_removal(cloud, meank=sor_meank, std_mult=sor_std)
    if sor_filtered.shape[0] == 0:
        return sor_filtered
    if not enable_cluster:
        clustered = sor_filtered
    else:
        clustered = keep_largest_cluster(
            sor_filtered,
            tol=cluster_tol,
            min_size=None,  # 自适应: ceil(N * cluster_min_ratio)
            max_size=cluster_max_size,
            min_ratio=cluster_min_ratio,
        )
    if save_path is not None:
        save_ply(clustered, save_path)
    return clustered


def _main() -> None:
    """测试: 从 PLY 读点云, 预处理, 存 PLY."""
    import argparse
    from pathlib import Path
    from grasp.viz import load_ply

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(Path(__file__).parent / "tests" / "data" / "cloud_initial.ply"),
        help="输入 PLY 路径 (默认 tests/data/cloud_initial.ply)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="处理后点云的 PLY 输出路径 (默认写到输入同目录 cloud_processed.ply)",
    )
    args = parser.parse_args()

    out_path = args.out or str(Path(args.input).parent / "cloud_processed.ply")
    cloud_raw = load_ply(args.input)
    cloud_pp = preprocess_cloud(cloud_raw, save_path=out_path)

    print(f"input           : {args.input}")
    print(f"raw points      : {cloud_raw.shape[0]}")
    print(f"after preprocess: {cloud_pp.shape[0]}")
    if cloud_pp.shape[0] > 0:
        print(f"centroid [m]    : {cloud_pp.mean(axis=0).tolist()}")
        print(f"z range [m]     : [{cloud_pp[:, 2].min():.4f}, {cloud_pp[:, 2].max():.4f}]")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    _main()
