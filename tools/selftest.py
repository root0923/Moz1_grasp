#!/usr/bin/env python3
"""机器人上的环境自检, 不产生任何运动: 依赖版本 / GPU / open3d 配准 / SAM3 推理 / Orbbec 枚举.

用法 (机器人上, SDK venv 的 python):
  ~/jezetek_ws/envs/mozsdk/bin/python3 tools/selftest.py
"""
from __future__ import annotations

import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SAMPLE = ROOT / "tests" / "data" / "air_switch.jpg"

RESULTS = {}


def report(name, ok, detail=""):
    RESULTS[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def check_versions():
    import importlib

    missing = []
    print(f"python {sys.version.split()[0]}")
    for name in ("numpy", "scipy", "cv2", "torch", "torchvision", "open3d", "pyorbbecsdk", "sam3",
                 "timm", "hydra", "pkg_resources", "mozrobot"):
        try:
            mod = importlib.import_module(name)
            print(f"  {name:12s} {getattr(mod, '__version__', '')}")
        except Exception as e:
            print(f"  {name:12s} 导入失败: {type(e).__name__}: {e}")
            missing.append(name)
    return not missing, ("全部可导入" if not missing else f"缺 {missing}")


def check_torch():
    import torch

    detail = (f"torch {torch.__version__}, cuda {torch.version.cuda}, "
              f"arch {torch.cuda.get_arch_list()}")
    if not torch.cuda.is_available():
        return False, detail + ", CUDA 不可用"
    mat = torch.randn(2048, 2048, device="cuda")
    (mat @ mat).sum().item()
    return True, (detail + f", {torch.cuda.get_device_name(0)}, "
                  f"capability {torch.cuda.get_device_capability(0)}, GPU 矩阵乘法 OK")


def _box_points(rng, size, n, offset=(0.0, 0.0, 0.0)):
    size, offset = np.asarray(size), np.asarray(offset)
    faces = []
    for axis in range(3):
        for side in (0.0, 1.0):
            p = rng.random((n, 3))
            p[:, axis] = side
            faces.append(p * size + offset)
    return np.vstack(faces)


def check_open3d():
    """非对称的长方体 + 凸块做配准, 与已知的真值变换比."""
    from grasp.icp_pose import register_template_to_scene
    from grasp.preprocess import voxel_downsample

    rng = np.random.default_rng(0)
    template = voxel_downsample(np.vstack([
        _box_points(rng, (0.040, 0.025, 0.012), 4000),
        _box_points(rng, (0.010, 0.010, 0.008), 1500, (0.004, 0.004, 0.012)),
    ]), leaf_size=0.0025)
    template = template - template.mean(axis=0)
    T_true = np.eye(4)
    T_true[:3, :3] = Rotation.from_euler("xyz", [12, -20, 35], degrees=True).as_matrix()
    T_true[:3, 3] = [0.05, -0.03, 0.30]
    scene = (T_true[:3, :3] @ template.T).T + T_true[:3, 3] + rng.normal(0, 0.0003, template.shape)

    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        T = register_template_to_scene(template, scene, voxel_size=0.005)
    elapsed = time.time() - t0
    dpos = np.linalg.norm(T[:3, 3] - T_true[:3, 3]) * 1000
    dang = np.degrees((Rotation.from_matrix(T[:3, :3]) * Rotation.from_matrix(T_true[:3, :3]).inv()).magnitude())
    return dpos < 3.0 and dang < 5.0, f"{template.shape[0]} 点, 误差 {dpos:.2f} mm / {dang:.2f} deg, 用时 {elapsed:.1f}s"


def check_sam3():
    import cv2
    from grasp.config import load_config
    from grasp.segment import Sam3Segmenter

    ckpt = (ROOT / load_config().sam3.ckpt).resolve()
    if not ckpt.exists():
        return False, f"权重不存在 {ckpt}"
    t0 = time.time()
    seg = Sam3Segmenter(ckpt, conf=0.5)
    load_time = time.time() - t0
    rgb = cv2.cvtColor(cv2.imread(str(SAMPLE)), cv2.COLOR_BGR2RGB)
    seg.inference(rgb, "circuit breaker")  # 预热
    t0 = time.time()
    res = seg.inference(rgb, "circuit breaker")
    detail = (f"{seg.device}, 加载 {load_time:.1f}s, 1920x1200 一帧 {1000 * (time.time() - t0):.0f} ms, "
              f"检测到 {len(res.scores)} 个 circuit breaker, scores={np.round(res.scores, 2).tolist()}")
    return len(res.scores) >= 2 and float(res.scores.max()) > 0.5, detail


def check_orbbec():
    import pyorbbecsdk as ob

    devices = ob.Context().query_devices()
    names = [devices.get_device_name_by_index(i) for i in range(devices.get_count())]
    return True, f"pyorbbecsdk 可用, 当前接到 {devices.get_count()} 台相机 {names}" + ("" if names else " (还没接)")


def main():
    checks = [
        ("依赖导入", check_versions),
        ("torch / GPU", check_torch),
        ("open3d 配准", check_open3d),
        ("SAM3 推理", check_sam3),
        ("Orbbec SDK", check_orbbec),
    ]
    for name, fn in checks:
        print(f"\n===== {name} =====", flush=True)
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        report(name, ok, detail)

    failed = [k for k, v in RESULTS.items() if not v]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} 项通过" + (f", 失败: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
