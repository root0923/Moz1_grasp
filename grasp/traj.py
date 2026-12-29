"""轨迹生成与运动时长.

位置走直线、姿态走指数映射, 进度 s 按 min-jerk 时间律走 (起止速度、加速度都为 0),
和机器人上 traj_demo.py 里验证过的做法一致.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def min_jerk(s):
    """五次时间律 10s^3 - 15s^4 + 6s^5."""
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def cart_line(start6, target6, n: int) -> np.ndarray:
    """(n, 6) 末端位姿序列 [x, y, z, rx, ry, rz]: 位置直线插值, 姿态 R_i = exp(s * log(Rt * R0^-1)) * R0.

    首点 = 起点, 末点 = 目标.
    """
    if n < 2:
        raise ValueError(f"轨迹点数至少 2, 实际 {n}")
    s = min_jerk(np.linspace(0.0, 1.0, n))
    start6 = np.asarray(start6, dtype=float)
    target6 = np.asarray(target6, dtype=float)
    pos = start6[:3] + np.outer(s, target6[:3] - start6[:3])
    R0 = Rotation.from_rotvec(start6[3:])
    Rt = Rotation.from_rotvec(target6[3:])
    rotvec = np.outer(s, (Rt * R0.inv()).as_rotvec())
    rot = Rotation.from_rotvec(rotvec) * R0
    return np.hstack([pos, rot.as_rotvec()])


def joint_line(start, target, n: int) -> np.ndarray:
    """(n, 7) 关节序列, 关节空间直线 + min-jerk. 首点 = 起点, 末点 = 目标."""
    if n < 2:
        raise ValueError(f"轨迹点数至少 2, 实际 {n}")
    s = min_jerk(np.linspace(0.0, 1.0, n))
    start = np.asarray(start, dtype=float)
    target = np.asarray(target, dtype=float)
    return start + np.outer(s, target - start)


def pose_gap(start6, target6) -> tuple[float, float]:
    """两个末端位姿之间的位置差 (m) 和旋转角 (deg)."""
    start6 = np.asarray(start6, dtype=float)
    target6 = np.asarray(target6, dtype=float)
    dpos = float(np.linalg.norm(target6[:3] - start6[:3]))
    dang = float(np.degrees(
        (Rotation.from_rotvec(target6[3:]) * Rotation.from_rotvec(start6[3:]).inv()).magnitude()
    ))
    return dpos, dang


def cart_duration(dpos: float, dang_deg: float, max_lin_speed: float, max_ang_speed_deg: float,
                  min_duration: float) -> float:
    """笛卡尔运动的时长: 受最大线速度 / 角速度限制, 不短于 min_duration."""
    return max(min_duration, dpos / max_lin_speed, dang_deg / max_ang_speed_deg)


def joint_duration(dq_max: float, max_joint_speed: float, min_duration: float) -> float:
    """关节运动的时长: 按关节角变化量的最大值算, 不短于 min_duration."""
    return max(min_duration, dq_max / max_joint_speed)
