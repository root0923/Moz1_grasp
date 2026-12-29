"""示例图分割自检 (机器人上, 不产生运动): 标注图自己当目标图, 目标侧应检出标注框里的物体.

走和 template/teach/run 相同的入口 (flows.make_segmenter): 常驻服务在跑就连服务, 否则进程内加载模型.

用法:  bash run.sh tests/test_exemplar.py
"""
import time

import numpy as np

from grasp.config import load_config, load_task
from grasp.flows import make_segmenter
from grasp.pipeline import segment_target


def main():
    cfg = load_config()
    task = load_task("pen_demo", cfg)
    ref_rgb, box = task.exemplar.load()
    print(f"任务 {task.name}: 标注图 {ref_rgb.shape[1]}x{ref_rgb.shape[0]}, 框 {box}")

    seg = make_segmenter(cfg)
    t0 = time.time()
    result = segment_target(seg, ref_rgb, task)
    elapsed = time.time() - t0

    print(f"目标侧检出 {len(result.scores)} 个, scores={np.round(result.scores, 2).tolist()}, 用时 {elapsed * 1000:.0f} ms")
    ok = len(result.scores) > 0 and result.masks.shape[1:] == ref_rgb.shape[:2]
    if len(result.scores):
        x, y, w, h = box
        i = int(np.argmax(result.scores))
        # 标注框是矩形, 物体是细长的, 所以看 "mask 有多少落在框内", 而不是 "框里有多少是 mask"
        m = result.masks[i]
        inside = m[y:y + h, x:x + w].sum() / max(m.sum(), 1)
        bx0, by0, bx1, by1 = result.boxes[i]
        box_gap = max(abs(bx0 - x), abs(by0 - y), abs(bx1 - (x + w)), abs(by1 - (y + h)))
        print(f"最高分 box (目标图坐标): {result.boxes[i].tolist()}, 标注框 {box}")
        print(f"mask 落在标注框内的比例 {inside:.2f}, box 与标注框最大偏差 {box_gap:.0f} px")
        ok &= inside > 0.9 and box_gap <= 8
    print(f"[{'PASS' if ok else 'FAIL'}] 示例图分割")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
