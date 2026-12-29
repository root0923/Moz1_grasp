"""Moz1 机械臂层.

两套访问方式:
  1. 只读 (纯 rclpy, 不涉及控制权, 平板连着时也能用): 读末端位姿 / 机器人状态 / 释放外部控制.
  2. SDK 流式控制 (mozrobot 0.1.0 容器版): 关节 / 笛卡尔 / 夹爪设定值以 control_hz 连续下发.

用 run.sh 启动 (它会 source ROS 并设好 RMW / domain), 直接跑 python 读不到话题.

需要留意的 SDK / 控制器行为 (都在机器人上实测过):
  - SDK 的 connect() 不会申请外部控制权, 这里 connect 后显式调 EnableOuterCtrl, 并以读回的
    task_mode (1 = 已拿到) 为准; 机器人重启后控制权是空的, 不申请则流式指令不生效.
  - 流式指令必须带未来的 perf_counter 时间戳, 已过期的指令 SDK 直接丢弃.
  - 关节指令必须同时带双臂, 只发单臂会被静默丢弃; 空闲臂用当前关节角填充.
  - 夹爪指令是双爪一起发, 没 commanding 的那只被填成上一次的值 (初始 0 = 闭合),
    所以单臂夹爪指令要把另一只爪的当前位置一并带上.
  - mc_core 同一时刻只允许一个控制源: 平板连着时 SDK 拿不到控制权; 流程结束要显式释放, 平板才能接管.
  - 流式位置控制要求该臂处于位置模式 (control_mode = 0), 阻抗模式 (3) 下停不稳.
"""
from __future__ import annotations

import json
import time

import numpy as np

from grasp.traj import cart_duration, cart_line, joint_duration, joint_line, pose_gap
from grasp.transforms import matrix_to_pose6, pose6_to_matrix, pose_delta, pose_msg_to_matrix

# /cart_states 与 /robot_states 各数组的下标顺序: [底盘, 躯干, 左臂, 右臂, 夹爪]
ARM_MU_IDX = {"left": 2, "right": 3}
GRIPPER_MU_IDX = 4
GRIPPER_MIN = 0.0   # m, 闭合
GRIPPER_MAX = 0.12  # m, 张开
POWER_ON_HINT = "bash ~/jezetek_ws/scripts/power_on_arms.sh"
RESET_HINT = "bash ~/jezetek_ws/scripts/reset_arms.sh"


class RobotStateError(RuntimeError):
    """机器人状态不满足: 没上电 / 不在位置模式 / 读不到状态 / 没拿到控制权."""


class MoveError(RuntimeError):
    """运动没到位: 跟不上设定值, 或终点误差超限."""


class RosReader:
    """只读订阅 cart_states / robot_states / gripper_states. 配合 with 使用."""

    def __init__(self):
        import rclpy
        from mc_core_interface.msg import MechUnitStateArray, RobotStatus
        from rclpy.node import Node
        from rclpy.qos import QoSProfile
        from std_msgs.msg import Float64MultiArray

        self._rclpy = rclpy
        # 同一进程里 SDK 可能已经 init 过, 那就借用它的 context, 关闭时不 shutdown
        self._owns_context = not rclpy.ok()
        if self._owns_context:
            rclpy.init()
        self.node = Node("grasp_ros_reader")
        self._latest = {}
        qos = QoSProfile(depth=5)
        self.node.create_subscription(MechUnitStateArray, "cart_states", self._keep("cart"), qos)
        self.node.create_subscription(RobotStatus, "robot_states", self._keep("status"), qos)
        self.node.create_subscription(Float64MultiArray, "gripper_states", self._keep("gripper"), qos)

    def _keep(self, key):
        def _cb(msg):
            self._latest[key] = (time.monotonic(), msg)
        return _cb

    def _fresh(self, key, topic, min_arrival, timeout):
        """取 arrival >= min_arrival 的最新一条消息.

        订阅队列里会积压旧消息 (节点刚建好、或刚调完服务之后都有几百毫秒的存量),
        所以不能拿"第一条新到的"当现状, 必须按到达时间过滤.
        """
        deadline = time.monotonic() + timeout
        while True:
            item = self._latest.get(key)
            if item is not None and item[0] >= min_arrival:
                return item[1]
            if time.monotonic() > deadline:
                raise RobotStateError(f"读不到 /{topic}: mc_core 没在跑, 或没通过 run.sh 启动")
            self._rclpy.spin_once(self.node, timeout_sec=0.05)

    def status(self, after: float = 0.0, timeout: float = 5.0) -> dict:
        """机器人状态. after: 只认调用时刻 after 秒之后到达的消息 (刚改过状态时留出生效时间)."""
        msg = self._fresh("status", "robot_states", time.monotonic() + after, timeout)
        return {
            "control_mode": [int(v) for v in msg.control_mode],
            "motor_status": [int(v) for v in msg.motor_status],
            "task_mode": int(msg.task_mode),
        }

    def flange_pose(self, arm: str, timeout: float = 5.0) -> np.ndarray:
        """当前末端 (法兰) 在 base 系下的 4x4 位姿."""
        msg = self._fresh("cart", "cart_states", time.monotonic(), timeout)
        mu = ARM_MU_IDX[arm]
        for state in msg.states:
            if state.mu_idx == mu:
                return pose_msg_to_matrix(state.end_pose)
        raise RobotStateError(f"/cart_states 里没有 mu_idx={mu} ({arm} 臂)")

    def gripper_pos(self, arm: str, timeout: float = 5.0) -> float:
        msg = self._fresh("gripper", "gripper_states", time.monotonic(), timeout)
        return float(msg.data[0 if arm == "left" else 1])

    def call(self, cmd: str, data: dict, timeout: float = 5.0):
        """同步调用 /robot_cmd_service."""
        from mc_core_interface.srv import RobotCmdService

        cli = self.node.create_client(RobotCmdService, "robot_cmd_service")
        if not cli.wait_for_service(timeout_sec=timeout):
            raise RobotStateError("robot_cmd_service 不可用")
        req = RobotCmdService.Request()
        req.cmd = cmd
        req.data = json.dumps(data)
        future = cli.call_async(req)
        self._rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        if not future.done():
            raise RobotStateError(f"{cmd} 服务调用超时")
        return future.result()

    def close(self):
        self.node.destroy_node()
        if self._owns_context:
            self._rclpy.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def check_ready(reader: RosReader, arm: str) -> dict:
    """SDK 流程开始前的只读检查: 该臂已上电且在位置模式."""
    mu = ARM_MU_IDX[arm]
    st = reader.status()
    if mu >= len(st["motor_status"]) or st["motor_status"][mu] != 1:
        raise RobotStateError(
            f"{arm} 臂未上电 (motor_status={st['motor_status']}, 下标 {mu}). 先执行: {POWER_ON_HINT}"
        )
    if st["control_mode"][mu] != 0:
        raise RobotStateError(
            f"{arm} 臂不在位置模式 (control_mode={st['control_mode']}, 下标 {mu}), "
            f"流式位置控制会停不稳. 先执行: {RESET_HINT}"
        )
    if st["task_mode"] > 0:
        print(f"[warn] 外部控制已是开启状态 (task_mode={st['task_mode']}): "
              f"确认没有别的 SDK 进程占着控制权")
    return st


def acquire_outer_control(reader: RosReader) -> int:
    """向控制器申请外部控制权. 返回申请后的 task_mode (1 = 已拿到, 0 = 没拿到).

    控制器收到 EnableOuterCtrl enable=true 后切到 PLAN_MODE_TARGET_TRACKING (按流式设定值跟踪);
    SDK 的 connect() 自己不发这个请求, 而机器人重启后控制器停在 PLAN_MODE_USER_CTRL,
    不申请的话流式指令不生效. 平板连着控制器时申请不到.
    """
    reader.call("EnableOuterCtrl", {"enable": True})
    return reader.status(after=0.3)["task_mode"]


def release_outer_control(reader: RosReader) -> int:
    """释放外部控制权 (控制器回到 PLAN_MODE_USER_CTRL), 之后平板才能重新接管. 返回释放后的 task_mode (0 = 已释放).

    以读回的 task_mode 为准, 不看服务响应.
    """
    reader.call("EnableOuterCtrl", {"enable": False})
    return reader.status(after=0.3)["task_mode"]


class Moz1Arm:
    """单臂的 SDK 流式控制. connect() 时向控制器申请外部控制权."""

    def __init__(self, arm: str, motion, control_hz: int = 120):
        if arm not in ARM_MU_IDX:
            raise ValueError(f"arm 只能是 left / right, 实际 {arm!r}")
        self.arm = arm
        self.key = f"{arm}arm"
        self.motion = motion
        self.hz = control_hz
        self.robot = None

    def connect(self):
        from mozrobot import MOZ1Robot, MOZ1RobotConfig

        self.robot = MOZ1Robot(MOZ1RobotConfig(no_camera=True, structure="auto", robot_control_hz=self.hz))
        self.robot.connect()
        self.hz = self.robot.control_hz
        with RosReader() as reader:
            task_mode = acquire_outer_control(reader)
            if task_mode <= 0:
                release_outer_control(reader)
        if task_mode <= 0:
            self.disconnect()
            raise RobotStateError("没拿到外部控制权 (task_mode=0): 平板是否还连着控制器? 断开平板后重试")
        print(f"[robot] SDK 已连接并拿到外部控制权, {self.arm} 臂, control_hz={self.hz}")

    def disconnect(self):
        if self.robot is not None:
            self.robot.disconnect()
            self.robot = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.disconnect()

    def _obs(self) -> dict:
        return self.robot.capture_observation()

    def flange_pose(self) -> np.ndarray:
        return pose6_to_matrix(self._obs()[f"{self.key}_state_cart_pos"])

    def joint_pos(self) -> np.ndarray:
        return np.asarray(self._obs()[f"{self.key}_state_joint_pos"], dtype=np.float64)

    def _settle(self):
        time.sleep(self.motion.settle_time)

    def _check_tracking(self, cmd_key: str, cmd: np.ndarray):
        """实际末端落后设定值太多 => 目标不可达 / 奇异 / 被挡, 中止."""
        obs = self._obs()
        if cmd_key.endswith("cart_pos"):
            err = float(np.linalg.norm(np.asarray(obs[f"{self.key}_state_cart_pos"])[:3] - cmd[:3]))
            limit, unit = self.motion.max_tracking_err, "m"
        else:
            err = float(np.max(np.abs(np.asarray(obs[f"{self.key}_state_joint_pos"]) - cmd)))
            limit, unit = self.motion.max_joint_tracking_err, "rad"
        if err > limit:
            raise MoveError(f"{self.arm} 臂跟不上设定值 (偏差 {err:.3f} {unit} > {limit} {unit}), 已中止")

    def _stream(self, actions, cmd_key=None):
        """按 control_hz 下发设定值. 每条带未来的 perf_counter 时间戳 (过期的会被 SDK 丢弃).

        cmd_key 不为空时, 每隔 track_check_period 比对一次实际位姿与设定值.
        """
        dt = 1.0 / self.hz
        check_every = max(1, int(round(self.hz * self.motion.track_check_period)))
        base = time.perf_counter()
        for i, action in enumerate(actions):
            action_time = base + (i + 1) * dt
            self.robot.send_action(action, action_time)
            if cmd_key is not None and (i + 1) % check_every == 0:
                self._check_tracking(cmd_key, action[cmd_key])
            slack = action_time - time.perf_counter()
            if slack > 0:
                time.sleep(slack)

    def _ticks(self, duration: float) -> int:
        return max(int(round(duration * self.hz)), 2)

    def move_cart(self, T_target, duration: float | None = None) -> None:
        """末端沿直线走到 T_target (base 系 4x4), 到位后校验终点误差."""
        start6 = matrix_to_pose6(self.flange_pose())
        target6 = matrix_to_pose6(T_target)
        dpos, dang = pose_gap(start6, target6)
        if duration is None:
            duration = cart_duration(
                dpos, dang, self.motion.max_lin_speed, self.motion.max_ang_speed_deg, self.motion.min_duration
            )
        traj = cart_line(start6, target6, self._ticks(duration))
        print(f"[move] {self.arm} 臂 -> 目标: 平移 {dpos * 1000:.1f} mm, 旋转 {dang:.1f} deg, "
              f"用时 {duration:.1f}s", flush=True)
        key = f"{self.key}_cmd_cart_pos"
        self._stream([{key: traj[i]} for i in range(len(traj))], key)
        self._settle()
        dpos, dang = pose_delta(self.flange_pose(), T_target)
        if dpos > self.motion.pos_tol or dang > self.motion.ang_tol_deg:
            raise MoveError(
                f"{self.arm} 臂没走到目标: 终点误差 {dpos * 1000:.1f} mm / {dang:.2f} deg "
                f"(允许 {self.motion.pos_tol * 1000:.1f} mm / {self.motion.ang_tol_deg:.1f} deg)"
            )
        print(f"[move] 到位: 终点误差 {dpos * 1000:.1f} mm / {dang:.2f} deg", flush=True)

    def move_joints(self, q_target, duration: float | None = None) -> None:
        """本臂关节走到 q_target (7 个, rad). 另一条臂原地保持."""
        q_target = np.asarray(q_target, dtype=np.float64).ravel()
        if q_target.shape != (7,):
            raise ValueError(f"q_target 应为 7 个关节角 (rad), 实际 shape {q_target.shape}")
        obs = self._obs()
        cur = {a: np.asarray(obs[f"{a}arm_state_joint_pos"], dtype=np.float64) for a in ("left", "right")}
        tgt = {a: (q_target if a == self.arm else cur[a]) for a in cur}
        dq_max = max(float(np.max(np.abs(tgt[a] - cur[a]))) for a in cur)
        if duration is None:
            duration = joint_duration(dq_max, self.motion.max_joint_speed, self.motion.min_duration)
        n = self._ticks(duration)
        trajs = {a: joint_line(cur[a], tgt[a], n) for a in cur}
        print(f"[move] {self.arm} 臂 -> 关节目标: 最大关节变化 {np.degrees(dq_max):.1f} deg, "
              f"用时 {duration:.1f}s", flush=True)
        self._stream(
            [{"leftarm_cmd_joint_pos": trajs["left"][i], "rightarm_cmd_joint_pos": trajs["right"][i]}
             for i in range(n)],
            f"{self.key}_cmd_joint_pos",
        )
        self._settle()
        err_deg = float(np.degrees(np.max(np.abs(self.joint_pos() - q_target))))
        if err_deg > self.motion.joint_tol_deg:
            raise MoveError(f"{self.arm} 臂没走到关节目标: 最大关节误差 {err_deg:.2f} deg "
                            f"(允许 {self.motion.joint_tol_deg:.1f} deg)")
        print(f"[move] 到位: 最大关节误差 {err_deg:.2f} deg", flush=True)

    def set_gripper(self, pos: float, duration: float | None = None) -> None:
        """本臂夹爪开度 pos (m, 0 闭合 ~ 0.12 张开); 另一只夹爪保持当前开度不动.

        夹爪状态来源: 优先 SDK 观测, 没有再试 /gripper_states 话题.
        gripper 单元没上电时两者都没有 (实测: motor_status 下标 4 = 0 时 SDK obs 里
        根本没有 gripper 键, /gripper_states 也不发布), 所以先查上电状态.
        """
        if not GRIPPER_MIN <= pos <= GRIPPER_MAX:
            raise ValueError(f"夹爪开度应在 [{GRIPPER_MIN}, {GRIPPER_MAX}] m, 实际 {pos}")
        other = "right" if self.arm == "left" else "left"
        hold = None
        with RosReader() as reader:
            ms = reader.status()["motor_status"]
            if len(ms) <= GRIPPER_MU_IDX or ms[GRIPPER_MU_IDX] != 1:
                raise RobotStateError(
                    f"gripper 单元未上电 (motor_status={ms}, 下标 {GRIPPER_MU_IDX}). "
                    f"先执行: {POWER_ON_HINT}"
                )
            try:  # /gripper_states 兜底 (SDK 观测没有 gripper 键时)
                hold = [reader.gripper_pos(other)]
            except RobotStateError:
                pass
        for _ in range(10):  # SDK 观测刚 connect 时可能还没到
            v = self._obs().get(f"{other}arm_gripper_state_pos")
            if v is not None:
                hold = [float(v[0])]
                break
            time.sleep(0.2)
        if hold is None:
            raise RobotStateError(
                f"读不到 {other} 臂夹爪的当前位置 (SDK 观测和 /gripper_states 都没有), 无法让它保持不动. "
                f"确认 gripper 单元已上电: {POWER_ON_HINT}"
            )
        action = {
            f"{self.key}_gripper_cmd_pos": np.array([pos], dtype=np.float32),
            f"{other}arm_gripper_cmd_pos": np.array([float(hold[0])], dtype=np.float32),
        }
        duration = self.motion.gripper_duration if duration is None else duration
        print(f"[gripper] {self.arm} -> {pos:.3f} m ({other} 保持 {float(hold[0]):.3f} m)", flush=True)
        self._stream([action] * self._ticks(duration))


def open_arm(arm: str, motion, control_hz: int = 120) -> Moz1Arm:
    """只读检查 (已上电 + 位置模式) 通过后, 再 connect SDK 并申请外部控制权."""
    with RosReader() as reader:
        check_ready(reader, arm)
    arm_obj = Moz1Arm(arm, motion, control_hz)
    arm_obj.connect()
    return arm_obj


def close_arm(arm_obj: Moz1Arm) -> None:
    """断开 SDK 并释放控制权, 这样平板之后才能重新接管."""
    arm_obj.disconnect()
    with RosReader() as reader:
        task_mode = release_outer_control(reader)
    print(f"[robot] SDK 已断开, 外部控制已释放 (task_mode={task_mode})", flush=True)
