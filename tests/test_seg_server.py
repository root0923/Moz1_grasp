"""分割服务的协议测试 (笔记本或机器人上都能跑, 不加载真模型, 用假模型代替).

覆盖: 加载中 / 就绪 / 出错三种状态的应答, 文本与示例图两种请求, 中文 prompt, 大图传输,
返回值独立拷贝, 多客户端并发, 服务内部出错时客户端能拿到 traceback, 服务不在跑时的探测.

用法:  PYTHONPATH=. python tests/test_seg_server.py
"""
import socket
import struct
import sys
import threading
import time

import numpy as np

from grasp import seg_server
from grasp import segment as proto

PORT = 29999   # 测试用端口, 不碰真实的 SERVER_PORT


class FakeModel:
    """不跑网络. prompt 当序号, 原样放进 scores, 这样每个请求的结果可以区分."""

    calls = []

    def inference(self, rgb, prompt):
        FakeModel.calls.append(("text", rgb.shape, prompt))
        k = float(prompt) if prompt.isdigit() else -1.0
        h, w = rgb.shape[:2]
        masks = np.zeros((2, h, w), bool)
        masks[0, :10, :10] = True
        masks[1, h - 5:, w - 5:] = True
        return proto.SegResult(masks, np.array([[0, 0, 10, 10], [w - 5, h - 5, w, h]]), np.array([k, k], np.float32))

    def inference_exemplar(self, target, ref, box):
        FakeModel.calls.append(("exemplar", target.shape, ref.shape, [float(v) for v in box]))
        h, w = target.shape[:2]
        return proto.SegResult(np.zeros((0, h, w), bool), np.zeros((0, 4), int), np.zeros((0,), np.float32))


RESULTS = {}


def check(name, cond, detail=""):
    RESULTS[name] = bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}", flush=True)


def start_server(load_gate):
    gate = load_gate

    def fake_load(self, ckpt, conf):
        gate.wait(10)
        self.model = FakeModel()
        self._ready.set()

    seg_server.SegmentServer._load = fake_load
    srv = seg_server.SegmentServer("fake", 0.5, port=PORT)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for _ in range(50):
        if proto.server_status(port=PORT) == proto.STATUS_LOADING:
            return srv
        time.sleep(0.05)
    raise RuntimeError("测试服务没起来")


def main():
    rgb = np.random.randint(0, 255, (1200, 1920, 3), dtype=np.uint8)   # 6.9 MB, 相机一帧的大小
    client = proto.RemoteSegmenter(port=PORT)

    check("没服务时探测为 None", proto.server_status(port=PORT) is None)

    gate = threading.Event()
    srv = start_server(gate)
    try:
        check("加载中: 状态查询", proto.server_status(port=PORT) == proto.STATUS_LOADING)
        try:
            client.inference(rgb, "1")
            check("加载中: 发大图应报 LoadingError", False, "没报错")
        except proto.LoadingError as e:
            check("加载中: 发大图应报 LoadingError", True, f"({e})")
        except Exception as e:   # 这里最容易出现"连接被重置"之类的含糊错误
            check("加载中: 发大图应报 LoadingError", False, f"错误的异常类型 {type(e).__name__}: {e}")

        gate.set()
        for _ in range(100):
            if proto.server_status(port=PORT) == proto.STATUS_OK:
                break
            time.sleep(0.05)
        check("就绪: 状态查询", proto.server_status(port=PORT) == proto.STATUS_OK)

        r = client.inference(rgb, "电路断路器")
        check("文本提示: 数组往返",
              r.masks.dtype == bool and r.masks.shape == (2, 1200, 1920)
              and r.boxes.tolist() == [[0, 0, 10, 10], [1915, 1195, 1920, 1200]]
              and r.masks[0, :10, :10].all() and not r.masks[0, 10:].any()
              and r.masks[1, 1195:, 1915:].all() and not r.masks[1, :1195].any(),
              f"masks {r.masks.shape}, boxes {r.boxes.tolist()}")
        check("文本提示: 中文 prompt 不乱码", FakeModel.calls[-1][2] == "电路断路器")

        r = client.inference_exemplar(rgb[:500, :502], rgb[:500, :500], [132, 91, 204, 266])
        call = FakeModel.calls[-1]
        check("示例图提示: 空结果",
              r.masks.shape == (0, 500, 502) and r.boxes.shape == (0, 4) and r.scores.shape == (0,))
        check("示例图提示: 参数原样到达",
              call[0] == "exemplar" and call[1] == (500, 502, 3) and call[2] == (500, 500, 3)
              and call[3] == [132.0, 91.0, 204.0, 266.0], str(call[1:]))

        r.masks = None   # 改上一次的返回值不应影响下一次
        check("每次返回独立拷贝", client.inference(rgb, "2").masks is not None)

        bad = []
        threads = [threading.Thread(target=lambda k=k: bad.append(k)
                                    if not (proto.RemoteSegmenter(port=PORT).inference(rgb, str(k)).scores == k).all()
                                    else None) for k in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        check("20 个客户端并发, 结果不串包", not bad and not any(t.is_alive() for t in threads), f"错的: {bad}")

        def boom(rgb_, prompt_):
            raise ValueError("模拟模型内部出错")

        srv.model.inference = boom
        try:
            client.inference(rgb, "3")
            check("模型出错: 客户端收到 traceback", False, "没报错")
        except RuntimeError as e:
            check("模型出错: 客户端收到 traceback", "模拟模型内部出错" in str(e))

        with socket.create_connection(("127.0.0.1", PORT), timeout=5) as s:
            s.sendall(struct.pack("<B", 99))   # 不存在的请求类型
            status = s.recv(1)
        check("未知请求类型 -> 回出错状态", status == struct.pack("<B", proto.STATUS_ERROR))
    finally:
        srv.sock.close()

    failed = [k for k, v in RESULTS.items() if not v]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} 项通过" + (f", 失败: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
