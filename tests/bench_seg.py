"""分段计时: 模型加载 / 读标注图 / 首次推理(预热) / 稳定推理, 文本 vs 示例图."""
import time, cv2, numpy as np
from grasp.config import load_config, load_task
from grasp.segment import Sam3Segmenter
from grasp.pipeline import segment_target

cfg = load_config(); task = load_task("pen_demo", cfg)
t0 = time.time(); seg = Sam3Segmenter(cfg.sam3.ckpt, conf=cfg.sam3.conf); print(f"模型加载      : {time.time()-t0:7.2f} s")

ref, box = task.exemplar.load()
t0 = time.time()
for _ in range(20): task.exemplar.load()
print(f"读标注图(均)  : {(time.time()-t0)/20*1000:7.0f} ms")

tgt = cv2.cvtColor(cv2.imread("tests/data/air_switch.jpg"), cv2.COLOR_BGR2RGB)
print(f"目标图尺寸    : {tgt.shape[1]}x{tgt.shape[0]}, 拼接后 {ref.shape[1]+8+tgt.shape[1]}x{max(ref.shape[0], tgt.shape[0])}")

def bench(label, fn, n=10):
    ts = []
    for k in range(n):
        t0 = time.time(); fn(); ts.append(time.time() - t0)
        if k == 0: first = ts[0]
    print(f"{label}: 首次 {first*1000:6.0f} ms, 之后中位 {np.median(ts[1:])*1000:6.0f} ms, 最小 {min(ts[1:])*1000:6.0f} ms")

bench("文本提示  ", lambda: seg.inference(tgt, "circuit breaker"))
bench("示例图提示", lambda: segment_target(seg, tgt, task))
big = cv2.resize(tgt, None, fx=2.26, fy=2.26, interpolation=cv2.INTER_LINEAR)   # ~1920x1200 级别
bench("文本提示 大图", lambda: seg.inference(big, "circuit breaker"))
