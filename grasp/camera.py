"""Orbbec Gemini 335LE 相机层 (OrbbecSDK v2 的 Python 包 pyorbbecsdk2).

一帧 (CameraFrame) 给出 RGB、深度、逐像素点云, 三者都按彩色图像的像素网格对齐:
深度用 SDK 的 AlignFilter 对齐到彩色, 点云用 SDK 的 PointCloudFilter 生成 (含畸变校正).
坐标系是彩色相机的光学系: x 向右, y 向下, z 向前.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from grasp.types import CameraIntrinsics

UDEV_HINT = (
    "检查相机 USB 是否接好. 首次使用要在机器人上装一次 udev 规则 (需要 sudo):\n"
    "  python3 $(python3 -c 'import pyorbbecsdk, os; print(os.path.dirname(pyorbbecsdk.__file__))')"
    "/shared/setup_env.py"
)


@dataclass
class CameraFrame:
    rgb: np.ndarray         # (H, W, 3) uint8, RGB
    depth: np.ndarray       # (H, W) uint16, 单位 0.1 mm (和 manip_ws 约定一致), 0 = 无效
    cloud_hwc: np.ndarray   # (H, W, 3) float32, 相机系, 单位 mm, 无效点为 (0, 0, 0)
    intrinsics: CameraIntrinsics


class OrbbecCamera:
    """用法: with OrbbecCamera(...) as cam: frame = cam.capture()"""

    def __init__(self, serial: str | None = None, width: int = 0, height: int = 0, fps: int = 0,
                 warmup_frames: int = 30, timeout_ms: int = 1000):
        self.serial = serial
        self.width, self.height, self.fps = width, height, fps
        self.warmup_frames = warmup_frames
        self.timeout_ms = timeout_ms
        self.pipeline = None

    def open(self):
        import pyorbbecsdk as ob

        self._ob = ob
        try:
            ctx = ob.Context()
            device = ctx.get_device_by_serial_number(self.serial) if self.serial else None
            self.pipeline = ob.Pipeline(device) if device is not None else ob.Pipeline()

            color_list = self.pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
            color_profile = color_list.get_video_stream_profile(self.width, self.height, ob.OBFormat.RGB, self.fps)
            depth_profile = (
                self.pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
                .get_default_video_stream_profile()
            )
            config = ob.Config()
            config.enable_stream(color_profile)
            config.enable_stream(depth_profile)
            config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            self.pipeline.enable_frame_sync()
            self.pipeline.start(config)
        except Exception as e:
            self.pipeline = None
            raise RuntimeError(f"Orbbec 相机启动失败: {e}\n{UDEV_HINT}") from e

        self.align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        self.points = ob.PointCloudFilter()
        self.points.set_create_point_format(ob.OBFormat.POINT)

        info = self.pipeline.get_device().get_device_info()
        print(f"[camera] {info.get_name()} (serial {info.get_serial_number()})")
        print(f"[camera] 彩色 {color_profile.get_width()}x{color_profile.get_height()}"
              f"@{color_profile.get_fps()}fps, 深度 {depth_profile.get_width()}x{depth_profile.get_height()}"
              f"@{depth_profile.get_fps()}fps")
        for _ in range(self.warmup_frames):  # 等自动曝光稳定
            self._wait_frames()

    def close(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()

    def _wait_frames(self):
        frames = self.pipeline.wait_for_frames(self.timeout_ms)
        if frames is None:
            raise RuntimeError(f"相机 {self.timeout_ms} ms 内没有给出完整的彩色 + 深度帧")
        return frames

    def capture(self) -> CameraFrame:
        frames = self.align.process(self._wait_frames())
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        if color is None or depth is None:
            raise RuntimeError("对齐后的帧里缺彩色或深度")

        h, w = color.get_height(), color.get_width()
        rgb = np.frombuffer(color.get_data(), dtype=np.uint8).reshape(h, w, 3).copy()
        depth_mm = (np.frombuffer(depth.get_data(), dtype=np.uint16)
                    .reshape(depth.get_height(), depth.get_width())
                    .astype(np.float32) * depth.get_depth_scale())
        depth_01mm = np.minimum(np.rint(depth_mm * 10.0), 65535.0).astype(np.uint16)

        points = self.points.process(frames).as_points_frame()
        cloud_hwc = np.frombuffer(points.get_data(), dtype=np.float32).reshape(
            points.get_height(), points.get_width(), 3
        )
        if depth_01mm.shape != (h, w) or cloud_hwc.shape != (h, w, 3):
            raise RuntimeError(
                f"深度 {depth_01mm.shape} / 点云 {cloud_hwc.shape} 没对齐到彩色分辨率 {(h, w)}"
            )

        intr = color.get_stream_profile().get_intrinsic()
        return CameraFrame(
            rgb=rgb,
            depth=depth_01mm,
            cloud_hwc=cloud_hwc,
            intrinsics=CameraIntrinsics(fx=intr.fx, fy=intr.fy, cx=intr.cx, cy=intr.cy),
        )
