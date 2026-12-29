"""位姿工具 (Moz1 约定).

Moz1 末端位姿: [x, y, z, rx, ry, rz], 单位 m + rad, 姿态是旋转向量 (不是 RPY).
符号约定: T_A_B = "B 在 A 系下的位姿 / 把 B 系点变到 A 系的矩阵", p_A = T_A_B @ p_B.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def pose6_to_matrix(pose6) -> np.ndarray:
    """[x, y, z, rx, ry, rz] (m + 旋转向量 rad) -> 4x4."""
    pose6 = np.asarray(pose6, dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(pose6[3:]).as_matrix()
    T[:3, 3] = pose6[:3]
    return T


def matrix_to_pose6(T) -> np.ndarray:
    """4x4 -> [x, y, z, rx, ry, rz] (m + 旋转向量 rad)."""
    T = np.asarray(T, dtype=np.float64)
    return np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec()])


def pose_msg_to_matrix(pose) -> np.ndarray:
    """ROS Pose (position + quaternion xyzw) -> 4x4, 与 SDK 的 TransUtils.pose_msg_to_numpy 同一口径."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(
        [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
    ).as_matrix()
    T[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return T


def pose_delta(Ta, Tb) -> tuple[float, float]:
    """两个位姿之间的位置差 (m) 和旋转角 (deg)."""
    Ta = np.asarray(Ta, dtype=np.float64)
    Tb = np.asarray(Tb, dtype=np.float64)
    dpos = float(np.linalg.norm(Tb[:3, 3] - Ta[:3, 3]))
    dang = float(np.degrees(
        (Rotation.from_matrix(Tb[:3, :3]) * Rotation.from_matrix(Ta[:3, :3]).inv()).magnitude()
    ))
    return dpos, dang


def format_pose(T) -> str:
    """人读的位姿串: position (m) + 旋转向量 (rad)."""
    p = matrix_to_pose6(T)
    return (f"pos=[{p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}] m  "
            f"rotvec=[{p[3]:+.4f}, {p[4]:+.4f}, {p[5]:+.4f}] rad")


def save_transform(path: Path | str, T: np.ndarray, title: str = "") -> Path:
    """存 4x4 变换: .npy (程序读) + 同名 .txt (人读). 返回 .npy 路径."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"T must be (4,4), got {T.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, T)

    pos, rotvec = T[:3, 3], matrix_to_pose6(T)[3:]
    q = Rotation.from_matrix(T[:3, :3]).as_quat()  # xyzw
    with path.with_suffix(".txt").open("w") as f:
        if title:
            f.write(f"# {title}\n")
        f.write("# position 单位 m; 姿态用旋转向量 (rad) 表示, Moz1 约定\n")
        f.write(f"position  = [{pos[0]:.6f}, {pos[1]:.6f}, {pos[2]:.6f}]\n")
        f.write(f"rotvec    = [{rotvec[0]:.6f}, {rotvec[1]:.6f}, {rotvec[2]:.6f}]\n")
        f.write(f"quat_xyzw = [{q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f}, {q[3]:.6f}]\n")
        f.write(f"matrix =\n{np.array2string(T, precision=6, prefix='  ')}\n")
    return path


def load_matrix(path: Path | str) -> np.ndarray:
    """读 4x4 齐次矩阵.

    .npy : save_transform 存的 4x4.
    .json: {"T_flange_cam": [[...]]} 或 manip_ws 那套外部标定工具的输出
           {"calibration_result": {"transform": [[...]]}}.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    if path.suffix == ".npy":
        T = np.load(path)
    elif path.suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data.get("calibration_result"), dict) and "transform" in data["calibration_result"]:
            T = np.asarray(data["calibration_result"]["transform"], dtype=np.float64)
        elif "T_flange_cam" in data:
            T = np.asarray(data["T_flange_cam"], dtype=np.float64)
        else:
            raise KeyError(
                f"JSON 里没有 4x4 矩阵: 期望 'T_flange_cam' 或 'calibration_result.transform', "
                f"实际 keys: {list(data.keys())}"
            )
    else:
        raise ValueError(f"不支持的矩阵文件格式: {path.suffix} (只认 .npy / .json)")

    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"矩阵 shape 应为 (4,4), 实际 {T.shape}")
    return T
