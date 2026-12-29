#!/usr/bin/env python3
"""眼在手上 (eye-in-hand) 手眼标定 —— 第 2 步: 离线求解.

移植自 woosh 的 handeye_calibration.py, 单位改成米 (与 grasp 项目一致), 输出直接是
grasp.transforms.load_matrix 能读的格式: {"T_flange_cam": 4x4 (m)}.

输入: calib/handeye_data_<arm>/poses.json (tools/handeye_collect.py 的输出, T 单位 m)
      + 同目录的棋盘格图片.
求解: cv2.calibrateCamera 估内参 -> 5 种 cv2.calibrateHandEye 方法 -> 按一致性残差选最优;
      不达标时启动 180° 翻转枚举 + 尺度搜索自诊断 (同 woosh 版本).

用法 (笔记本 / 机器人上都能跑, 只需 numpy + opencv):
  bash run.sh tools/handeye_solve.py --arm left
  python3 tools/handeye_solve.py --arm left --data calib/handeye_data_left --out calib/hand_eye_left.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from grasp.transforms import save_transform

ROOT = Path(__file__).resolve().parent.parent  # grasp_ws/ (不依赖 yaml)

GOOD_MEAN_MM = 5.0

METHODS = {"TSAI": cv2.CALIB_HAND_EYE_TSAI, "PARK": cv2.CALIB_HAND_EYE_PARK,
           "HORAUD": cv2.CALIB_HAND_EYE_HORAUD, "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
           "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS}

REF_DIR = None  # 角点方向参考 (第一帧建立, 贯穿全部帧)


def rot_ang_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def load_data(data_dir):
    """读 poses.json 里的 T (4x4, m)。无 T 记录 / 图片不存在的帧跳过。"""
    json_T = {}
    jp = os.path.join(data_dir, "poses.json")
    if os.path.exists(jp):
        for rec in json.load(open(jp)):
            if rec.get("T") is not None:
                T = np.array(rec["T"], float)
                if T.shape == (4, 4) and np.isfinite(T).all():
                    json_T[rec["image"]] = T
    print("\n[位姿审计] 位姿来源: poses.json T 矩阵 (base<-flange, m)")
    items = []
    for fname in sorted(os.listdir(data_dir)):
        if not fname.lower().endswith((".png", ".jpg", ".bmp")):
            continue
        T = json_T.get(fname)
        if T is None:
            print("   %-52s [!!无T记录, 跳过]" % fname[:52])
            continue
        print("   %-52s [ok] 平移 %s mm" % (fname[:52], np.round(T[:3, 3] * 1000, 1)))
        items.append((fname, T))
    return items


def find_corners(gray, pattern):
    """检测+亚像素精化+顺序归一化: 所有帧角点起点对齐同一物理角。"""
    global REF_DIR
    ok, c = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3))
    p = c.reshape(-1, 2)
    row_vec = p[pattern[0] + 1] - p[0]  # 与 woosh 版 p[7]-p[0] 一致 (pattern=(6,8))
    if REF_DIR is None:
        REF_DIR = row_vec
    if float(np.dot(row_vec, REF_DIR)) < 0:
        p = p.reshape(pattern[1], pattern[0], 2)[::-1, ::-1, :].reshape(-1, 2)
    return p.reshape(-1, 1, 2).astype(np.float32)


def consistency(T_bg_list, T_ct_list, T_fc):
    T_bt = [g @ T_fc @ c for g, c in zip(T_bg_list, T_ct_list)]
    P = np.stack([T[:3, 3] for T in T_bt])
    Rs = np.stack([T[:3, :3] for T in T_bt])
    pos = np.linalg.norm(P - P.mean(0), axis=1)
    try:
        U, _, Vt = np.linalg.svd(Rs.mean(0))
        Rm = U @ Vt
        ang = np.array([rot_ang_deg(R @ Rm.T) for R in Rs])
    except np.linalg.LinAlgError:
        ang = np.full(len(Rs), np.nan)
    return pos, ang


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.]])


def mod_rod(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return 2 * np.sin(th / 2) * v / (2 * np.sin(th))


def rotvec_to_R(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def invT(T):
    O = np.eye(4)
    O[:3, :3] = T[:3, :3].T
    O[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return O


def tsai(Tg, Tc):
    n = len(Tg)
    pairs = []
    M = []
    y = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            A = invT(Tg[j]) @ Tg[i]
            B = Tc[j] @ invT(Tc[i])
            pairs.append((A, B))
            M.append(skew(mod_rod(A[:3, :3]) + mod_rod(B[:3, :3])))
            y.append(mod_rod(B[:3, :3]) - mod_rod(A[:3, :3]))
    P, *_ = np.linalg.lstsq(np.vstack(M), np.concatenate(y), rcond=None)
    s = np.linalg.norm(P)
    Rx = np.eye(3) if s < 1e-9 else rotvec_to_R(P / s * (2 * np.arcsin(min(s / 2, 1))))
    Tm = []
    ty = []
    for A, B in pairs:
        Tm.append(A[:3, :3] - np.eye(3))
        ty.append(Rx @ B[:3, 3] - A[:3, 3])
    tx, *_ = np.linalg.lstsq(np.vstack(Tm), np.concatenate(ty), rcond=None)
    X = np.eye(4)
    X[:3, :3] = Rx
    X[:3, 3] = tx
    return X


def make_S_flip(pattern, square_size):
    return np.array([[-1, 0, 0, (pattern[0] - 1) * square_size],
                     [0, -1, 0, (pattern[1] - 1) * square_size],
                     [0, 0, 1, 0], [0, 0, 0, 1]])


def flip_apply(Tc, flips, s, S_FLIP):
    out = []
    for T, f in zip(Tc, flips):
        T2 = T @ S_FLIP if f else T
        M = np.eye(4)
        M[:3, :3] = T2[:3, :3]
        M[:3, 3] = s * T2[:3, 3]
        out.append(M)
    return out


def solve_dev(Tg, Tc, flips, s, S_FLIP):
    Tc2 = flip_apply(Tc, flips, s, S_FLIP)
    X = tsai(Tg, Tc2)
    P = np.stack([(g @ X @ c)[:3, 3] for g, c in zip(Tg, Tc2)])
    dev = np.linalg.norm(P - P.mean(0), axis=1)
    return X, float(dev.mean()), float(dev.max()), dev


def self_diagnose(T_bg_list, T_ct_list, names, S_FLIP):
    n = len(T_bg_list)
    rank = []
    if n <= 12:
        for m in range(1 << n):
            flips = [(m >> i) & 1 for i in range(n)]
            _, mm, _, _ = solve_dev(T_bg_list, T_ct_list, flips, 1.0, S_FLIP)
            rank.append((mm, m))
        rank.sort()
        cands = [f for _, m in rank[:8] for f in [[(m >> i) & 1 for i in range(n)]]]
        print("   最优5组合:", ["%s(%.0fmm)" % (format(m, "0%db" % n), mm * 1000) for mm, m in rank[:5]])
    else:
        flips = [0] * n
        for _ in range(3):
            for i in range(n):
                f2 = flips[:]
                f2[i] ^= 1
                if solve_dev(T_bg_list, T_ct_list, f2, 1.0, S_FLIP)[1] < \
                        solve_dev(T_bg_list, T_ct_list, flips, 1.0, S_FLIP)[1]:
                    flips = f2
        cands = [flips]
    best = (1e18, None, 1.0, None)
    for f in cands:
        for s in np.arange(0.90, 1.101, 0.01):
            X, mm, _, _ = solve_dev(T_bg_list, T_ct_list, f, float(s), S_FLIP)
            if mm < best[0]:
                best = (mm, f, float(s), X)
    mm, f, s, X = best
    _, _, mx, dev = solve_dev(T_bg_list, T_ct_list, f, s, S_FLIP)
    print("   翻转帧:", [names[i] for i in range(n) if f[i]] or "无")
    print("   尺度 s=%.3f | 残差 mean=%.2f/max=%.2f mm | |t|=%.0f mm"
          % (s, mm * 1000, mx * 1000, np.linalg.norm(X[:3, 3]) * 1000))
    for nm, d in zip(names, dev):
        print("      %-52s %6.1f mm" % (nm[:52], d * 1000))
    return X, mm, s


def main():
    global REF_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["left", "right"], default=None, help="左/右臂, 决定默认 --data/--out")
    ap.add_argument("--data", default=None, help="数据目录, 默认 calib/handeye_data_<arm>")
    ap.add_argument("--out", default=None, help="输出 json, 默认 calib/hand_eye_<arm>.json")
    ap.add_argument("--square-mm", type=float, default=25.0, help="棋盘格方格边长 (mm), 默认 25")
    ap.add_argument("--pattern", default="6x8", help="棋盘格内角点 宽x高, 默认 6x8")
    args = ap.parse_args()

    if args.data is None or args.out is None:
        if args.arm is None:
            raise SystemExit("--data/--out 没给时要用 --arm 推默认路径")
    data_dir = str(args.data or ROOT / f"calib/handeye_data_{args.arm}")
    out_json = args.out or str(ROOT / f"calib/hand_eye_{args.arm}.json")
    pattern = tuple(int(v) for v in args.pattern.lower().split("x"))
    square_size = args.square_mm / 1000.0  # m, 与 T_bg 同单位
    S_FLIP = make_S_flip(pattern, square_size)

    items = load_data(data_dir)
    print("[HandEye] 带位姿图片 %d 张" % len(items))
    if len(items) < 3:
        raise SystemExit("有效图片太少 (<3), 先跑 tools/handeye_collect.py 多拍几组不同姿态")

    objpoints, imgpoints, T_bg_list, sizes, names = [], [], [], [], []
    for fname, T in items:
        img = cv2.imread(os.path.join(data_dir, fname))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        c = find_corners(gray, pattern)
        if c is None:
            print("[Skip] 未检测到棋盘格:", fname)
            continue
        objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_size
        objpoints.append(objp)
        imgpoints.append(c)
        T_bg_list.append(T)
        sizes.append(gray.shape[::-1])
        names.append(fname)
    n = len(objpoints)
    print("[HandEye] 有效 %d 张, 方格 %.1fmm" % (n, args.square_mm))
    if n < 3:
        raise SystemExit("能检出棋盘格的图片太少 (<3)")

    rms, K, dist, rvs, tvs = cv2.calibrateCamera(objpoints, imgpoints, sizes[0], None, None)
    print("[HandEye] RMS=%.4f px | fx=%.1f fy=%.1f" % (rms, K[0, 0], K[1, 1]))
    T_ct_list = []
    for r, t in zip(rvs, tvs):
        M = np.eye(4)
        M[:3, :3] = cv2.Rodrigues(r)[0]
        M[:3, 3] = np.asarray(t).flatten()
        T_ct_list.append(M)

    results = {}
    for name, flag in METHODS.items():
        try:
            R_fc, t_fc = cv2.calibrateHandEye(
                [T[:3, :3] for T in T_bg_list], [T[:3, 3].reshape(3, 1) for T in T_bg_list],
                [T[:3, :3] for T in T_ct_list], [T[:3, 3].reshape(3, 1) for T in T_ct_list],
                method=flag)
        except Exception as e:
            print("[%s] 求解失败: %s" % (name, e))
            continue
        T_fc = np.eye(4)
        T_fc[:3, :3] = R_fc
        T_fc[:3, 3] = np.asarray(t_fc).flatten()
        if not np.isfinite(T_fc).all():
            print("[%10s] 发散(NaN), 跳过" % name)
            continue
        pos, ang = consistency(T_bg_list, T_ct_list, T_fc)
        results[name] = {"T_fc": T_fc, "pm": float(pos.mean()), "px": float(pos.max()),
                         "am": float(np.nanmean(ang))}
        print("[%10s] 位置 mean=%.2f/max=%.2f mm | 角度 mean=%.3f°"
              % (name, results[name]["pm"] * 1000, results[name]["px"] * 1000, results[name]["am"]))

    T_fc, method, pm = None, "-", 1e18
    if results:
        best = min(results, key=lambda k: results[k]["pm"])
        T_fc, method, pm = results[best]["T_fc"], best, results[best]["pm"]
    if T_fc is None or pm * 1000 > GOOD_MEAN_MM:
        print("\n[自诊断] 常规求解未达标(mean=%.1fmm), 启动180°翻转枚举+尺度搜索" % (pm * 1000))
        X, mm, s = self_diagnose(T_bg_list, T_ct_list, names, S_FLIP)
        if mm < pm:
            T_fc, method, pm = X, "TSAI+翻转修正(s=%.2f)" % s, mm

    quality = "PASS" if pm * 1000 <= GOOD_MEAN_MM else "FAIL(数据仍矛盾, 勿直接使用)"
    print("\n========== 结果 [%s] 方法=%s ==========" % (quality, method))
    print("T_flange_cam (m)=\n", np.round(T_fc, 6))
    print("安装平移 (mm):", np.round(T_fc[:3, 3] * 1000, 1), "| |t|=%.0f mm" % (np.linalg.norm(T_fc[:3, 3]) * 1000))

    out = {
        "T_flange_cam": T_fc.tolist(),  # 4x4, m, cam -> flange (grasp.transforms.load_matrix 直接读)
        "method": method,
        "quality": quality,
        "pos_mean_mm": pm * 1000,
        "pose_source": "moz1_sdk_cart_state",
        "square_mm": args.square_mm,
        "pattern": list(pattern),
        "K": K.tolist(),
        "dist": np.asarray(dist).flatten().tolist(),
        "num_images": n,
        "rms_px": float(rms),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print("[HandEye] 已保存:", out_json)

    # 同名 .npy/.txt 便于人读和后续直接 np.load
    npy_path = (out_json[:-5] if out_json.endswith(".json") else out_json) + ".npy"
    save_transform(npy_path, T_fc, title=f"T_flange_cam ({args.arm or ''}, 手眼标定 {method}, {quality})")


if __name__ == "__main__":
    main()
