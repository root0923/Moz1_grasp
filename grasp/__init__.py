"""Moz1 视觉抓取: Orbbec 深度相机 + SAM3 分割 + 点云 ICP 配准 + SDK 流式控制.

移植自 manip_ws (RealMan + Xema + YOLOSeg 版). 约定:
  - depth: (H, W) uint16, 单位 0.1 mm, 0 = 无效
  - mask: (H, W) uint8, 255 = 前景
  - 相机系: 光学系 (x 右, y 下, z 前)
  - 位姿: Moz1 末端位姿 [x, y, z, rx, ry, rz] = m + 旋转向量 (rad)
"""
