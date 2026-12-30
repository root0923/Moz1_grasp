"""配置: config/default.yaml (全局) + tasks/<name>/task.yaml (单个任务).

一个任务只用一条臂; 手眼标定文件按臂放在 calib/hand_eye_<arm>.json.
"""
from __future__ import annotations

import json
import types
from dataclasses import dataclass
from pathlib import Path

import yaml

from grasp.robot import GRIPPER_MAX, GRIPPER_MIN

ROOT = Path(__file__).resolve().parent.parent  # grasp_ws/
TASKS_DIR = ROOT / "tasks"
CONFIG_PATH = ROOT / "config" / "default.yaml"

@dataclass
class Exemplar:
    """示例图提示: 标注图 + 图中框住的物体, 用 "找同类" 的方式分割 (prompt 分割不出来时用)."""
    image_path: Path   # 标注图, 相对任务目录
    box_xywh: list     # 标注图里的 [x, y, w, h] 像素

    def load(self):
        """(参考图 RGB, box_xywh)."""
        import cv2

        img = cv2.imread(str(self.image_path))
        if img is None:
            raise SystemExit(f"示例图读不出来: {self.image_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), list(self.box_xywh)


def _load_exemplar(data: dict, task_dir: Path, path: Path) -> Exemplar | None:
    if "exemplar" not in data:
        return None
    ex = data["exemplar"] or {}
    if not ex.get("image"):
        raise SystemExit(f"{path}: exemplar 需要写 image (标注图, 相对任务目录)")
    image_path = task_dir / ex["image"]
    if not image_path.exists():
        raise SystemExit(f"{path}: 示例图不存在 {image_path}")
    if ex.get("annotation"):  # tools/annotate_box.py (draw_box.py) 输出的 JSON, 框在里面
        anno = json.loads((task_dir / ex["annotation"]).read_text())
        box_xywh = anno["box_xywh"]
    elif ex.get("box_xywh"):
        box_xywh = [int(v) for v in ex["box_xywh"]]
    else:
        raise SystemExit(f"{path}: exemplar 需要写 box_xywh, 或 annotation (标注工具输出的 JSON)")
    if len(box_xywh) != 4 or box_xywh[2] <= 0 or box_xywh[3] <= 0:
        raise SystemExit(f"{path}: box_xywh 应为 [x, y, w, h] 且 w/h > 0, 实际 {box_xywh}")
    return Exemplar(image_path=image_path, box_xywh=box_xywh)


TASK_EXAMPLE = (
    'arm: left              # left | right, 这个任务用哪条臂\n'
    'prompt: "bottle"       # SAM3 文本提示词\n'
)
EXEMPLAR_EXAMPLE = (
    '# prompt 分割不出来时, 改用标注图做视觉示例 (写 exemplar 就不用写 prompt):\n'
    'exemplar:\n'
    '  image: ref.jpg          # 标注图, 相对任务目录\n'
    '  annotation: ref.json    # tools/annotate_box.py 的输出 (框在里面); 或直接写 box_xywh: [x, y, w, h]\n'
)


def load_config(path: Path = CONFIG_PATH):
    """读全局 yaml, 二级 dict 转成属性访问 (cfg.motion.max_lin_speed)."""
    data = yaml.safe_load(Path(path).read_text())
    return types.SimpleNamespace(
        **{k: types.SimpleNamespace(**v) if isinstance(v, dict) else v for k, v in data.items()}
    )


@dataclass
class Task:
    name: str
    arm: str
    prompt: str | None      # 文本提示词; 用 exemplar 时为 None
    exemplar: Exemplar | None  # 示例图提示; 用 prompt 时为 None
    instance_idx: int | None
    mask_dilate_px: int
    icp_voxel_size: float
    voxel_leaf_size: float
    hand_eye_path: Path
    template: Path
    correction: Path
    photo_joints: Path
    teach_dir: Path
    gripper_close: float | None  # 闭合夹爪到的开度 (m); None = run 流程里不闭合夹爪
    target_dy: float             # 目标末端位姿 y 的偏移 (base 系, m)
    target_dz: float             # 目标末端位姿 z 的偏移 (base 系, m)
    post_close_dz: float         # 闭合夹爪后沿 base 系 z 的移动量 (m); 0 = 不动


def load_task(name: str, cfg) -> Task:
    path = TASKS_DIR / name / "task.yaml"
    if not path.exists():
        raise SystemExit(f"缺少任务配置 {path}. 新建它, 内容示例:\n{TASK_EXAMPLE}")
    data = yaml.safe_load(path.read_text())
    arm = data.get("arm")
    if arm not in ("left", "right"):
        raise SystemExit(f"{path}: arm 必须写 left 或 right, 实际 {arm!r}")
    task_dir = path.parent
    exemplar = _load_exemplar(data, task_dir, path)
    prompt = data.get("prompt")
    if not prompt and exemplar is None:
        raise SystemExit(f"{path}: 必须写 prompt (SAM3 文本提示词), 或写 exemplar (示例图提示):\n{EXEMPLAR_EXAMPLE}")
    gripper_close = data.get("gripper_close")
    if gripper_close is not None:
        gripper_close = float(gripper_close)
        if not GRIPPER_MIN <= gripper_close <= GRIPPER_MAX:
            raise SystemExit(f"{path}: gripper_close (闭合夹爪到的开度, m) 应在 "
                             f"[{GRIPPER_MIN}, {GRIPPER_MAX}] 内, 实际 {gripper_close!r}")
    return Task(
        name=name,
        arm=arm,
        prompt=str(prompt) if prompt else None,
        exemplar=exemplar,
        instance_idx=data.get("instance_idx"),
        mask_dilate_px=int(data.get("mask_dilate_px") or 0),
        icp_voxel_size=float(data.get("icp_voxel_size") or cfg.cloud.icp_voxel_size),
        voxel_leaf_size=float(data.get("voxel_leaf_size") or cfg.cloud.voxel_leaf_size),
        hand_eye_path=ROOT / data.get("hand_eye", f"calib/hand_eye_{arm}.json"),
        template=task_dir / "template.ply",
        correction=task_dir / "04_grasp_correction.npy",
        photo_joints=task_dir / "photo_joints.npy",
        teach_dir=task_dir / "teach",
        gripper_close=gripper_close,
        target_dy=float(data.get("target_dy") or 0.0),
        target_dz=float(data.get("target_dz") or 0.0),
        post_close_dz=float(data.get("post_close_dz") or 0.0),
    )
