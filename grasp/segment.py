"""SAM3 分割: 文本提示 (同 /home/jzai/code/sam3/test/test_sam3_local.py),
或示例图提示 (同 test_sam3_boxprompt.py: 标注图 + 目标图拼成一张, 用标注框做视觉提示).

模型加载要十几秒, 所以可以起一个常驻服务 (seg_server.py, `bash run.sh serve`),
之后每条命令直接连服务推理, 不再各自加载模型. 服务没起时自动退回进程内加载, 用法不变.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass

import cv2
import numpy as np

EXEMPLAR_GAP = 8  # 拼接图里参考图和目标图之间的白色隔条 (像素), 与 test_sam3_boxprompt.py 一致

# 常驻分割服务的地址 (只听本机). 8765 / 18765 在机器人上已被别的程序占用
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 28765
CONNECT_TIMEOUT = 0.5   # 判断服务在不在的时间; 超时即认为没起
REQUEST_TIMEOUT = 60.0  # 单次推理的上限

# 线上协议 (segment.py 的客户端和 seg_server.py 的服务端共用):
#   请求 = 1 字节类型 (0 文本, 1 示例图, 2 只查状态不带数据) + 若干数组
#   响应 = 1 字节状态 (0 成功并跟 3 个数组; 1 出错 / 2 还在加载, 各跟 1 个 utf-8 数组的说明)
#   数组串 = 4 字节个数, 然后每个数组依次是: 头 (ndim, dtype 编号, shape, 字节数) 紧跟它的数据.
#   头和数据是交错的, 收发两端都按这个顺序走. 全部小端
KIND_TEXT, KIND_EXEMPLAR, KIND_PING = 0, 1, 2
STATUS_OK, STATUS_ERROR, STATUS_LOADING = 0, 1, 2
_DTYPES = [np.dtype("uint8"), np.dtype("int64"), np.dtype("float32"), np.dtype("bool")]


class LoadingError(RuntimeError):
    """服务已启动但模型还没加载完."""


@dataclass
class SegResult:
    masks: np.ndarray   # (N, H, W) bool
    boxes: np.ndarray   # (N, 4) int, xyxy
    scores: np.ndarray  # (N,)


# ---------- 进程内推理 ----------

class Sam3Segmenter:
    def __init__(self, ckpt, conf: float = 0.5):
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model = build_sam3_image_model(checkpoint_path=str(ckpt), load_from_HF=False, device=self.device)
        self.processor = Sam3Processor(model, device=self.device, confidence_threshold=conf)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"[sam3] 模型已加载 ({self.device}), conf={conf}")

    def inference(self, rgb: np.ndarray, prompt: str) -> SegResult:
        """rgb: (H, W, 3) uint8 RGB."""
        from PIL import Image

        with self.torch.autocast(self.device, dtype=self.torch.bfloat16):
            state = self.processor.set_image(Image.fromarray(np.ascontiguousarray(rgb)))
            state = self.processor.set_text_prompt(prompt, state)
        return _to_result(state)

    def inference_exemplar(self, target_rgb: np.ndarray, ref_rgb: np.ndarray, box_xywh) -> SegResult:
        """示例图提示: 在 target_rgb 里找出和 ref_rgb 中标注框内同类 (或同一) 物体.

        做法同 test_sam3_boxprompt.py: 参考图 | 白隔条 | 目标图 横向拼成一张, 标注框归一化后作为
        视觉提示加在参考图一侧; 只保留中心落在目标侧的检测结果, mask 裁回目标图坐标.

        ref_rgb / target_rgb: (H, W, 3) uint8 RGB. box_xywh: 参考图里的 [x, y, w, h] 像素.
        返回的 SegResult 与 inference() 同构 (坐标相对 target_rgb), 下游处理不变.
        """
        from PIL import Image
        from sam3.model.box_ops import box_xywh_to_cxcywh

        th, tw = target_rgb.shape[:2]
        rh, rw = ref_rgb.shape[:2]
        h, w = max(rh, th), rw + EXEMPLAR_GAP + tw
        composite = np.full((h, w, 3), 255, dtype=np.uint8)
        composite[:rh, :rw] = ref_rgb
        composite[:th, rw + EXEMPLAR_GAP:] = target_rgb
        boundary = rw + EXEMPLAR_GAP  # 目标侧的起始 x

        box = box_xywh_to_cxcywh(self.torch.from_numpy(np.asarray(box_xywh, dtype=np.float32))).tolist()
        norm_box = [box[0] / w, box[1] / h, box[2] / w, box[3] / h]

        # 模型要 RGB 的 PIL 图; 直接喂 BGR 的 numpy 不会报错, 但结果是错的
        with self.torch.autocast(self.device, dtype=self.torch.bfloat16):
            state = self.processor.reset_all_prompts({})
            state = self.processor.set_image(Image.fromarray(np.ascontiguousarray(composite)), state)
            state = self.processor.add_geometric_prompt(box=norm_box, label=True, state=state)
        masks = state["masks"].squeeze(1).cpu().numpy().astype(bool)
        boxes = state["boxes"].float().cpu().numpy()
        scores = state["scores"].float().cpu().numpy()

        centers = (boxes[:, 0] + boxes[:, 2]) / 2
        keep = np.where(centers >= boundary)[0]
        if len(keep) == 0:
            return SegResult(masks=np.zeros((0, th, tw), dtype=bool),
                             boxes=np.zeros((0, 4), dtype=int), scores=np.zeros((0,)))
        boxes = boxes[keep].astype(int)
        boxes[:, [0, 2]] -= boundary
        return SegResult(masks=masks[keep][:, :th, boundary:][:, :tw], boxes=boxes, scores=scores[keep])


def _to_result(state) -> SegResult:
    masks = state["masks"].squeeze(1).cpu().numpy().astype(bool)
    boxes = state["boxes"].float().cpu().numpy().astype(int)
    scores = state["scores"].float().cpu().numpy()
    return SegResult(masks=masks, boxes=boxes, scores=scores)


# ---------- 线上协议 ----------

def send_arrays(sock: socket.socket, arrays) -> None:
    """按 recv_arrays 的读取顺序写: 个数, 然后每个数组 (头, 紧跟它的数据).

    布局必须和接收端一致 —— 头和数据交错, 不能"先发全部头再发全部数据".
    """
    sock.sendall(struct.pack("<I", len(arrays)))
    for a in arrays:
        a = np.ascontiguousarray(a)
        sock.sendall(struct.pack("<II", a.ndim, _DTYPES.index(a.dtype))
                     + struct.pack(f"<{a.ndim}q", *a.shape)
                     + struct.pack("<Q", a.nbytes))
        sock.sendall(a.tobytes())


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("分割服务断开了连接 (可能还在加载模型, 或已崩溃退出)")
        buf += chunk
    return bytes(buf)


def recv_arrays(sock: socket.socket) -> list:
    (count,) = struct.unpack("<I", recv_exact(sock, 4))
    arrays = []
    for _ in range(count):
        ndim, code = struct.unpack("<II", recv_exact(sock, 8))
        shape = struct.unpack(f"<{ndim}q", recv_exact(sock, 8 * ndim))
        (nbytes,) = struct.unpack("<Q", recv_exact(sock, 8))
        raw = recv_exact(sock, nbytes)
        arrays.append(np.frombuffer(raw, dtype=_DTYPES[code].newbyteorder("<")).reshape(shape))
    return arrays


def _prompt_bytes(prompt: str) -> np.ndarray:
    return np.frombuffer(prompt.encode("utf-8"), dtype=np.uint8)


def _prompt_text(arr: np.ndarray) -> str:
    return arr.tobytes().decode("utf-8")


class RemoteSegmenter:
    """常驻分割服务的客户端. 接口和 Sam3Segmenter 相同, 每次请求新建一条连接."""

    def __init__(self, host: str = SERVER_HOST, port: int = SERVER_PORT):
        self._addr = (host, port)

    def inference(self, rgb: np.ndarray, prompt: str) -> SegResult:
        with socket.create_connection(self._addr, timeout=REQUEST_TIMEOUT) as sock:
            sock.sendall(struct.pack("<B", KIND_TEXT))
            send_arrays(sock, [rgb, _prompt_bytes(prompt)])
            return self._read(sock)

    def inference_exemplar(self, target_rgb: np.ndarray, ref_rgb: np.ndarray, box_xywh) -> SegResult:
        with socket.create_connection(self._addr, timeout=REQUEST_TIMEOUT) as sock:
            sock.sendall(struct.pack("<B", KIND_EXEMPLAR))
            send_arrays(sock, [target_rgb, ref_rgb, np.asarray(box_xywh, dtype=np.float32)])
            return self._read(sock)

    @staticmethod
    def _read(sock: socket.socket) -> SegResult:
        (status,) = struct.unpack("<B", recv_exact(sock, 1))
        arrays = recv_arrays(sock)
        if status == STATUS_LOADING:
            raise LoadingError(_prompt_text(arrays[0]))
        if status != STATUS_OK:
            raise RuntimeError(_prompt_text(arrays[0]))
        masks, boxes, scores = arrays
        return SegResult(masks=masks.copy(), boxes=boxes.copy(), scores=scores.copy())


def _rot180(rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(rgb[::-1, ::-1])


def _unrot180(result: SegResult) -> SegResult:
    h, w = result.masks.shape[1:]
    x0, y0, x1, y1 = (result.boxes[:, i].copy() for i in range(4))
    boxes = np.column_stack([w - 1 - x1, h - 1 - y1, w - 1 - x0, h - 1 - y0])
    return SegResult(masks=np.ascontiguousarray(result.masks[:, ::-1, ::-1]),
                     boxes=boxes.astype(result.boxes.dtype), scores=result.scores)


class Flip180Segmenter:
    """相机上下颠倒安装时用: 目标图转 180° 再分割, 结果转回原图坐标, 下游不用改."""

    def __init__(self, seg):
        self._seg = seg

    def inference(self, rgb: np.ndarray, prompt: str) -> SegResult:
        return _unrot180(self._seg.inference(_rot180(rgb), prompt))

    def inference_exemplar(self, target_rgb: np.ndarray, ref_rgb: np.ndarray, box_xywh) -> SegResult:
        return _unrot180(self._seg.inference_exemplar(_rot180(target_rgb), ref_rgb, box_xywh))


def server_status(host: str = SERVER_HOST, port: int = SERVER_PORT):
    """分割服务的状态: None 没在跑; STATUS_LOADING 正在加载模型; STATUS_OK 就绪; STATUS_ERROR 模型加载失败."""
    try:
        with socket.create_connection((host, port), timeout=CONNECT_TIMEOUT) as sock:
            sock.sendall(struct.pack("<B", KIND_PING))
            return struct.unpack("<B", recv_exact(sock, 1))[0]
    except OSError:
        return None


def segment(seg, rgb: np.ndarray, prompt: str | None, exemplar=None) -> SegResult:
    """任务统一入口: 有 exemplar (参考图 RGB + 标注框) 就用示例图提示, 否则用文本提示."""
    if exemplar is not None:
        ref_rgb, box_xywh = exemplar
        return seg.inference_exemplar(rgb, ref_rgb, box_xywh)
    return seg.inference(rgb, prompt)


def pick_instance(seg: SegResult, instance_idx: int | None = None, dilate_px: int = 0):
    """选一个实例, 返回 ((H, W) uint8 mask, 255 = 前景, 选中实例的信息).

    instance_idx 为 None 时取置信度最高的; dilate_px > 0 时把 mask 向外膨胀, 补回边缘少的深度点.
    """
    n = len(seg.scores)
    if n == 0:
        raise RuntimeError("SAM3 没有分割出任何目标")
    for i in range(n):
        print(f"[seg] 候选 {i}: score={seg.scores[i]:.3f} bbox={seg.boxes[i].tolist()}")
    if instance_idx is None:
        chosen_idx = int(np.argmax(seg.scores))
    elif 0 <= instance_idx < n:
        chosen_idx = instance_idx
    else:
        raise RuntimeError(f"instance_idx={instance_idx} 越界, 候选数={n}")

    mask = np.zeros(seg.masks.shape[1:], dtype=np.uint8)
    mask[seg.masks[chosen_idx]] = 255
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, kernel)
    chosen = {"index": chosen_idx, "count": n, "score": float(seg.scores[chosen_idx]),
              "bbox": seg.boxes[chosen_idx].tolist()}
    print(f"[seg] 选中实例 {chosen_idx}/{n}: score={chosen['score']:.3f} "
          f"前景像素={int(np.count_nonzero(mask))}")
    return mask, chosen


def visualize(rgb: np.ndarray, seg: SegResult, chosen_idx: int) -> np.ndarray:
    """BGR 调试图: 所有候选画框, 选中实例叠色."""
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for i in range(len(seg.scores)):
        x0, y0, x1, y1 = [int(v) for v in seg.boxes[i]]
        color = (60, 180, 75) if i == chosen_idx else (0, 200, 200)
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
        cv2.putText(vis, f"{i}: {seg.scores[i]:.2f}", (x0, max(y0 - 6, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    chosen = seg.masks[chosen_idx]
    vis[chosen] = (0.45 * np.array((60, 180, 75)) + 0.55 * vis[chosen]).astype(np.uint8)
    return vis
