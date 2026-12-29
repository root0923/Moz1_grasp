#!/usr/bin/env python3
"""眼在手上 (eye-in-hand) 手眼标定 —— 第 1 步: 数据采集 (Moz1 SDK 版).

参考 woosh 的 handeye_collect_xcore.py, 机械臂换成 grasp.robot.Moz1Arm, 相机换成 grasp.camera.
位姿约定: 末端位姿 [x, y, z, rx, ry, rz] = 米 + 旋转向量 (rad), 同 run.sh move / pose.
每张图存 calib/handeye_data_<arm>/, poses.json 记录 {"image", "T"} (T = 4x4, m, base<-flange).

用法 (机器人上, 需双臂上电 + 位置模式 + 平板断开):
  bash run.sh tools/handeye_collect.py --arm left

交互:
  x,y,z,rx,ry,rz : 绝对位姿 (m + 旋转向量 rad) -> 移到该位姿 (回车确认), 不取图
  回车           : 在当前位姿拍照保存 (若刚移动过, 额外做 FK vs 目标校验)
  d              : 撤销上一张
  q              : 退出 (释放外部控制权, 平板可重新接管)

拍完用 tools/handeye_solve.py 求解.
"""
from __future__ import annotations

import argparse
import json
import re
import time

import cv2
import numpy as np

from grasp.config import ROOT, load_config
from grasp.flows import confirm, make_camera
from grasp.robot import close_arm, open_arm
from grasp.transforms import format_pose, matrix_to_pose6, pose6_to_matrix, pose_delta

CHECK_PATTERN = (6, 8)   # 棋盘格内角点 (宽, 高), 与 woosh 标定一致
VERIFY_TOL_MM = 3.0
VERIFY_TOL_DEG = 1.0


def parse_pose(s: str):
    parts = [p for p in re.split(r"[,，\s]+", s.strip().strip("()[]{} ")) if p]
    if len(parts) != 6:
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def build_filename(idx: int, pose6) -> str:
    x, y, z, rx, ry, rz = [float(v) for v in np.round(pose6, 4)]
    return f"img_{idx:03d}__x{x:.4f}_y{y:.4f}_z{z:.4f}_rx{rx:.3f}_ry{ry:.3f}_rz{rz:.3f}.png"


def save_json(path, records) -> None:
    path.write_text(json.dumps(records, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["left", "right"], required=True)
    ap.add_argument("--out", default=None, help="数据目录, 默认 calib/handeye_data_<arm>")
    args = ap.parse_args()

    cfg = load_config()
    save_dir = ROOT / (args.out or f"calib/handeye_data_{args.arm}")
    save_dir.mkdir(parents=True, exist_ok=True)
    json_path = save_dir / "poses.json"
    records = json.loads(json_path.read_text()) if json_path.exists() else []
    if records:
        print(f"[Collect] 已有 {len(records)} 条记录, 继续追加")

    arm = open_arm(args.arm, cfg.motion)
    try:
        with make_camera(cfg) as cam:
            print("\n========== 开始采集 (位姿来源: SDK 观测, m + 旋转向量 rad) ==========")
            print("x,y,z,rx,ry,rz = 移动到该位姿 | 回车 = 拍照 | d = 撤销 | q = 退出")
            pending = None  # 刚移动的目标 4x4, 等回车取图时做 FK 校验
            try:
                while True:
                    cmd = input(">> ").strip().lower()

                    if cmd == "q":
                        break

                    if cmd == "d":
                        if records:
                            last = records.pop()
                            p = save_dir / last["image"]
                            if p.exists():
                                p.unlink()
                            save_json(json_path, records)
                            print("[Collect] 已撤销:", last["image"])
                        else:
                            print("[Collect] 无可撤销记录")
                        continue

                    if cmd == "":
                        T_fk = arm.flange_pose()
                        pose6 = matrix_to_pose6(T_fk)
                        meta = {"mode": "enter"}
                        if pending is not None:
                            T_tg = pending
                            pending = None
                            e_pos = float(np.linalg.norm(T_fk[:3, 3] - T_tg[:3, 3]))
                            e_ang = pose_delta(T_fk, T_tg)[1]
                            print(f"[校验] FK vs 目标: {e_pos * 1000:.2f} mm / {e_ang:.3f}°"
                                  + ("" if e_pos * 1000 < VERIFY_TOL_MM and e_ang < VERIFY_TOL_DEG
                                     else "  <-- 超差, 建议重拍"))
                            meta = {"mode": "move", "cmd": [round(float(v), 6) for v in matrix_to_pose6(T_tg)],
                                    "fk_err_mm": round(e_pos * 1000, 2), "fk_err_deg": round(e_ang, 3)}
                        print("[Collect] 当前位姿:", np.round(pose6, 4).tolist())

                        time.sleep(cfg.motion.settle_time)
                        frame = cam.capture()
                        fname = build_filename(len(records), pose6)
                        cv2.imwrite(str(save_dir / fname), cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
                        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
                        ok, _ = cv2.findChessboardCorners(
                            gray, CHECK_PATTERN,
                            flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
                        )
                        rec = {"image": fname, "T": T_fk.tolist(),
                               "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
                        rec.update(meta)
                        records.append(rec)
                        save_json(json_path, records)
                        print("[Collect] 保存 %s | 棋盘格:%s | 共 %d 张" %
                              (fname, "OK" if ok else "!!未检测到,建议d撤销重拍", len(records)))
                        continue

                    pose6 = parse_pose(cmd)
                    if pose6 is None:
                        print("[Collect] 无法解析: 6个数 (m + rad) / 回车 / d / q")
                        continue
                    T_tgt = pose6_to_matrix(pose6)
                    T_now = arm.flange_pose()
                    pending = None
                    dpos, dang = pose_delta(T_now, T_tgt)
                    print(f"[move] 目标位姿: {format_pose(T_tgt)}")
                    print(f"[move] 相对当前: 平移 {dpos * 1000:.1f} mm, 旋转 {dang:.1f} deg")
                    try:
                        confirm("移动?")
                    except KeyboardInterrupt:
                        print("\n[Collect] 已取消移动")
                        continue
                    try:
                        arm.move_cart(T_tgt)
                    except Exception as e:
                        print("[Collect] 移动失败(不可达/奇异):", e)
                        continue
                    pending = T_tgt
                    print("[Collect] 已到位, 回车取图 (或输入新位姿重新移动)")
            except KeyboardInterrupt:
                print("\n[Collect] 手动中断")
            finally:
                save_json(json_path, records)
                print(f"[Collect] 完成, 共 {len(records)} 张 -> {save_dir}")
    finally:
        close_arm(arm)


if __name__ == "__main__":
    main()
