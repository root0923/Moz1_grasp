"""机器人上的检查, 不下发任何运动指令: 状态读取 / SDK 控制权握手 / SDK 观测与 ROS 话题是否一致 / 观测耗时.

会 connect 一次 SDK (向控制器申请外部控制权), 结束时释放. 不会让任何关节运动.

用法 (机器人上):  bash run.sh tests/test_robot_readonly.py
"""
import statistics
import time

from grasp.config import load_config
from grasp.robot import Moz1Arm, RosReader, release_outer_control
from grasp.transforms import pose6_to_matrix, pose_delta

RESULTS = {}


def report(name, ok, detail=""):
    RESULTS[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def main():
    cfg = load_config()
    with RosReader() as reader:
        before = reader.status()
        ros_pose = {arm: reader.flange_pose(arm) for arm in ("left", "right")}
    print(f"初始状态: {before}")

    arm = Moz1Arm("left", cfg.motion)
    t0 = time.time()
    arm.connect()
    print(f"SDK connect 用时 {time.time() - t0:.1f}s")
    try:
        with RosReader() as reader:
            held = reader.status()["task_mode"]
        report("SDK connect 后拿到外部控制权", held > 0, f"task_mode={held}")

        sdk_pose = {a: pose6_to_matrix(arm._obs()[f"{a}arm_state_cart_pos"]) for a in ("left", "right")}
        for a in ("left", "right"):
            dpos, dang = pose_delta(sdk_pose[a], ros_pose[a])
            report(f"{a} 臂: SDK 观测位姿 == /cart_states 位姿", dpos < 1e-5 and dang < 1e-3,
                   f"差 {dpos * 1000:.4f} mm / {dang:.5f} deg")
        obs = arm._obs()
        print(f"SDK 观测: 左关节 {obs['leftarm_state_joint_pos'].round(4).tolist()}  "
              f"夹爪 L/R {obs.get('leftarm_gripper_state_pos')} {obs.get('rightarm_gripper_state_pos')}")

        costs = []
        for _ in range(100):
            t = time.perf_counter()
            arm.flange_pose()
            costs.append(time.perf_counter() - t)
        report("capture_observation 耗时", statistics.median(costs) < 0.005,
               f"中位数 {statistics.median(costs) * 1000:.2f} ms, 最大 {max(costs) * 1000:.2f} ms")
    finally:
        arm.disconnect()

    with RosReader() as reader:
        after = reader.status()["task_mode"]
        print(f"SDK disconnect 后 task_mode={after} (>0 说明进程退出不会自动释放控制权)")
        released = release_outer_control(reader)
        report("释放外部控制权", released == 0, f"task_mode={released}")

    failed = [k for k, v in RESULTS.items() if not v]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} 项通过" + (f", 失败: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
