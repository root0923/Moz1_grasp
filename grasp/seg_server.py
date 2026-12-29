"""SAM3 常驻分割服务: 加载一次模型, 常驻内存, 之后每条命令直接连它推理.

启动 (机器人上, 手动):  bash run.sh serve          加载模型约 16 s, 看到 "就绪" 后可用; Ctrl+C 停止
客户端见 segment.RemoteSegmenter; 协议见 segment.py 顶部. 入口是 flows.cmd_serve.

一次只处理一个请求 (串行), 多个客户端同时来就排队, 不会把显存撑爆.
只监听本机 127.0.0.1, 不对外网开放.
"""
from __future__ import annotations

import socket
import struct
import threading
import time
import traceback

import numpy as np

from grasp import segment as proto


class SegmentServer:
    def __init__(self, ckpt, conf: float, host: str = proto.SERVER_HOST, port: int = proto.SERVER_PORT):
        self.model = None
        self.load_error = None
        self._lock = threading.Lock()   # 推理串行: 模型不是线程安全的
        self._ready = threading.Event()

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.listen(8)
        self.sock.settimeout(0.5)
        self.addr = f"{host}:{port}"

        threading.Thread(target=self._load, args=(ckpt, conf), daemon=True).start()

    def _load(self, ckpt, conf):
        t0 = time.time()
        try:
            self.model = proto.Sam3Segmenter(ckpt, conf)
            self._warm_up()
        except Exception:
            self.load_error = traceback.format_exc()
            print(f"[seg-server] 模型加载失败:\n{self.load_error}", flush=True)
        finally:
            print(f"[seg-server] 加载 + 热身完成, 共 {time.time() - t0:.1f} s", flush=True)
            self._ready.set()   # 热身之后才算就绪: 客户端看到"就绪"时, 第一次请求就是稳态耗时

    def _warm_up(self):
        """加载后先推理一次. 模型加载后的第一次推理要 ~1 s (CUDA kernel 首次加载), 之后 ~0.25 s.

        这份开销和图像内容、尺寸都无关 (实测: 用 640x480 热身后, 1920x1200 / 2428x1200 / 示例图提示
        的第一次都是稳态), 所以用一张小的合成图跑一次文本提示就够, 不依赖任何任务文件.
        """
        t0 = time.time()
        self.model.inference(np.full((480, 640, 3), 128, dtype=np.uint8), "object")
        print(f"[seg-server] 热身完成, 用时 {time.time() - t0:.1f} s", flush=True)

    def _handle(self, conn: socket.socket):
        with conn:
            conn.settimeout(proto.REQUEST_TIMEOUT)
            try:
                (kind,) = struct.unpack("<B", proto.recv_exact(conn, 1))
                if kind == proto.KIND_PING:
                    state = (proto.STATUS_LOADING if not self._ready.is_set()
                             else proto.STATUS_OK if self.model is not None else proto.STATUS_ERROR)
                    conn.sendall(struct.pack("<B", state))
                    return
                if kind not in (proto.KIND_TEXT, proto.KIND_EXEMPLAR):
                    # 必须在读数组之前判断: 坏请求后面没有数组可读, 先去读就会一直等到超时
                    raise ValueError(f"未知的请求类型 {kind}")
                # 加载状态在"读完请求数据之后"才回复: 客户端发的是几 MB 的图, 不读完就关连接,
                # 内核会发 RST, 客户端只看到"连接被重置"而不是这里想告诉它的"还在加载"
                ready = self._ready.is_set()
                arrays = proto.recv_arrays(conn)
                if not ready:
                    raise proto.LoadingError("分割服务还在加载模型, 请稍等 (看到 '就绪' 后再发命令)")
                if self.model is None:
                    raise RuntimeError(f"分割服务的模型没加载成功:\n{self.load_error}")
                with self._lock:
                    t0 = time.time()
                    if kind == proto.KIND_TEXT:
                        result = self.model.inference(arrays[0], proto._prompt_text(arrays[1]))
                    else:
                        result = self.model.inference_exemplar(arrays[0], arrays[1], arrays[2])
                dt = time.time() - t0
            except proto.LoadingError as e:
                self._reply_and_close(conn, proto.STATUS_LOADING, str(e))
                return
            except Exception:
                self._reply_and_close(conn, proto.STATUS_ERROR, traceback.format_exc())
                print(f"[seg-server] 请求出错:\n{traceback.format_exc()}", flush=True)
                return
            conn.sendall(struct.pack("<B", proto.STATUS_OK))
            proto.send_arrays(conn, [result.masks, result.boxes.astype(np.int64), result.scores.astype(np.float32)])
            print(f"[seg-server] {'文本' if kind == proto.KIND_TEXT else '示例图'} 推理 "
                  f"{arrays[0].shape[1]}x{arrays[0].shape[0]} -> {len(result.scores)} 个, {dt * 1000:.0f} ms", flush=True)

    @staticmethod
    def _reply_and_close(conn: socket.socket, status: int, message: str):
        """回复一个状态 + 报错文本. 调用前必须已经把请求的数据读完, 原因见 _handle 里的注释.

        数据没读完时关连接, 内核发的是 RST 而不是正常挥手, 客户端会把这次请求看成"连接被重置".
        """
        try:
            conn.sendall(struct.pack("<B", status))
            proto.send_arrays(conn, [np.frombuffer(message.encode("utf-8"), dtype=np.uint8)])
        except OSError:
            pass

    def serve_forever(self):
        print(f"[seg-server] 监听 {self.addr}, 正在加载模型 ...", flush=True)
        while not self._ready.wait(0.2):   # 加载期间也要能应答状态查询
            self._accept()
        print("[seg-server] 就绪" if self.model is not None else "[seg-server] 模型没加载成功, 推理请求会报错",
              flush=True)
        while True:
            self._accept()

    def _accept(self):
        try:
            conn, _ = self.sock.accept()
        except socket.timeout:
            return
        threading.Thread(target=self._handle, args=(conn,), daemon=True).start()
