"""分割服务实测 (机器人上, 先起服务 `bash run.sh serve &`): 走服务 vs 进程内加载, 结果要一致, 并比较耗时.

用法:  bash run.sh tests/bench_server.py
"""
import time

import cv2
import numpy as np

from grasp.config import load_config, load_task
from grasp.pipeline import segment_target
from grasp.segment import STATUS_OK, Sam3Segmenter, server_status


def timed(label, fn):
    t0 = time.time()
    out = fn()
    print(f"  {label:34s} {time.time() - t0:6.2f} s", flush=True)
    return out


def main():
    cfg = load_config()
    task = load_task("pen_demo", cfg)
    ref_rgb, _ = task.exemplar.load()
    rgb = cv2.cvtColor(cv2.imread("tests/data/air_switch.jpg"), cv2.COLOR_BGR2RGB)   # 1920x1200

    if server_status() != STATUS_OK:
        raise SystemExit("分割服务没在跑或没就绪. 先启动: bash run.sh serve &")

    def run_both(seg, label):
        """每种分割调两次, 报第 2 次的耗时: 第 1 次含 CUDA 冷启动 (~1 s), 不代表稳态速度."""
        segment_target(seg, ref_rgb, task)                       # 示例图: 标注图自己当目标图, 应检出 2 个
        exemplar = timed(f"{label}示例图分割 (稳态)", lambda: segment_target(seg, ref_rgb, task))
        seg.inference(rgb, "circuit breaker")
        text = timed(f"{label}文本分割   (稳态)", lambda: seg.inference(rgb, "circuit breaker"))
        return exemplar, text

    print("== 走服务 (模型已在内存里)")
    from grasp.flows import make_segmenter

    remote = timed("拿到分割器 (连服务)        ", lambda: make_segmenter(cfg))
    remote_result, remote_text = run_both(remote, "         ")

    print("\n== 进程内加载 (对照组)")
    local = timed("拿到分割器 (加载模型)        ", lambda: Sam3Segmenter(cfg.sam3.ckpt, cfg.sam3.conf))
    local_result, local_text = run_both(local, "         ")

    print("\n== 两种方式的结果对比")
    ok = True
    for name, a, b in (("示例图", remote_result, local_result), ("文本", remote_text, local_text)):
        same = (a.scores.shape == b.scores.shape and np.array_equal(a.boxes, b.boxes)
                and np.allclose(a.scores, b.scores, atol=1e-5) and a.masks.shape == b.masks.shape
                and np.array_equal(a.masks, b.masks))
        ok &= same
        print(f"  {name}: {'完全一致' if same else '不一致 !!!'}  ({len(a.scores)} 个, scores={np.round(a.scores, 3).tolist()})")
    print(f"\n[{'PASS' if ok else 'FAIL'}] 走服务的结果与进程内加载一致")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
