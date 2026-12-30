#!/usr/bin/env python3
"""拍一帧, 存彩色图和深度图: 采集标定图之前先跑一下, 确认相机能出图.

不动机器人, 不需要控制权 (平板连着也能跑). 走的是和 template / teach / run 相同的相机代码.

存到 --out 目录 (默认 snapshots/), 文件名带时间戳:
  *_rgb.png        彩色, 相机原始朝向 (相机上下颠倒安装时看起来是倒的)
  *_depth.png      深度, 16-bit, 单位 0.1 mm, 0 = 无效, 已对齐到彩色
  *_depth_vis.png  深度的彩色预览 (近处蓝, 远处红)
  *_cloud.ply      SDK 点云里的有效点, 相机系, 单位米, 和 template.ply 同格式

用法 (机器人上):  bash run.sh tools/camera_snap.py [--out snapshots]
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from grasp.cloud_from_mask import mask_select_pointcloud
from grasp.config import ROOT, load_config
from grasp.flows import make_camera


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """深度 (H, W) uint16, 0.1 mm -> BGR 伪彩图, 无效处为黑. 归一化方式同 pipeline.save_debug_frame."""
    valid = depth[depth > 0]
    if not valid.size:
        return np.zeros(depth.shape + (3,), np.uint8)
    lo, hi = np.percentile(valid, [1, 99])
    norm = np.clip((depth.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
    vis = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[depth == 0] = 0   # 色标最底端是深紫不是黑, 无效处要单独置黑
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="snapshots", help="保存目录, 相对 grasp_ws/, 默认 snapshots")
    args = ap.parse_args()

    cfg = load_config()
    t0 = time.time()
    try:
        with make_camera(cfg) as cam:
            t_open = time.time() - t0
            t1 = time.time()
            frame = cam.capture()
            t_cap = time.time() - t1
    except RuntimeError as e:
        raise SystemExit(f"[snap] 拍照失败: {e}")
    h, w = frame.rgb.shape[:2]

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / time.strftime("snap_%Y%m%d_%H%M%S")
    cv2.imwrite(str(prefix) + "_rgb.png", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(prefix) + "_depth.png", frame.depth)
    cv2.imwrite(str(prefix) + "_depth_vis.png", colorize_depth(frame.depth))
    t2 = time.time()
    cloud = mask_select_pointcloud(np.full((h, w), 255, np.uint8), frame.cloud_hwc,
                                   save_path=str(prefix) + "_cloud.ply")

    d = frame.depth
    valid = d[d > 0]
    print(f"[snap] 打开相机 {t_open:.1f} s, 拍照 {t_cap * 1000:.0f} ms")
    print(f"[snap] 彩色 {w}x{h}          -> {prefix}_rgb.png")
    print(f"[snap] 深度 {w}x{h} 16-bit   -> {prefix}_depth.png (0.1 mm, 0 = 无效)")
    print(f"[snap] 深度彩色预览           -> {prefix}_depth_vis.png")
    print(f"[snap] 点云 {len(cloud)} 点 ({time.time() - t2:.1f} s)      -> {prefix}_cloud.ply (相机系, 米, 已去掉无效点)")
    if valid.size:
        center = d[h // 2 - 20:h // 2 + 20, w // 2 - 20:w // 2 + 20]
        center = center[center > 0]
        print(f"[snap] 深度有效像素 {100 * valid.size / d.size:.1f}%, 范围 {valid.min() / 10:.0f}~{valid.max() / 10:.0f} mm, "
              "画面中心 " + (f"{np.median(center) / 10:.0f} mm" if center.size else "没有有效深度"))
    else:
        print("[snap] 这一帧没有有效深度 (太近 / 太远 / 表面反光?)")
    if cfg.camera.flip180:
        print("[snap] 相机上下颠倒安装 (camera.flip180=true): 存的是相机原始朝向, 图看起来是倒的")


if __name__ == "__main__":
    main()
