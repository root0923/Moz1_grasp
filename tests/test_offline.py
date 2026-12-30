"""笔记本上的离线测试 (不需要机器人和相机): 位姿工具 / 轨迹生成 / 点云配准 / 配置.

用带 open3d 的环境跑, 例如:
  PYTHONPATH=. /home/jzai/.miniconda/envs/unitree_sim_env/bin/python tests/test_offline.py

配准部分用 manip_ws 以前在 RealMan 上跑出来的中间结果做回归: 对比移植前后同一个场景点云
配准出来的 T_template_to_scene (RANSAC 带随机性, 只要求足够接近).
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import types
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from grasp import config as config_mod
from grasp.cloud_from_mask import mask_to_pointcloud, mask_select_pointcloud
from grasp.config import load_config, load_task
from grasp.icp_pose import register_template_to_scene
from grasp.pipeline import estimate_grasp_pose
from grasp.traj import cart_duration, cart_line, joint_duration, joint_line, pose_gap
from grasp.transforms import load_matrix, matrix_to_pose6, pose_delta, pose6_to_matrix, save_transform
from grasp.types import CameraIntrinsics

MANIP = Path("/home/jzai/code/manip_ws")
RUNS = MANIP / "run_pipeline"


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


def test_transforms():
    rng = np.random.default_rng(0)
    max_err = 0.0
    for _ in range(200):
        T = np.eye(4)
        T[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        T[:3, 3] = rng.uniform(-1, 1, 3)
        max_err = max(max_err, np.abs(pose6_to_matrix(matrix_to_pose6(T)) - T).max())
    ok = check("pose6 <-> matrix 往返", max_err < 1e-9, f"max err {max_err:.2e}")

    Ta = np.eye(4)
    Tb = Ta.copy()
    Tb[:3, 3] = [0.3, 0.0, 0.0]
    Tb[:3, :3] = Rotation.from_euler("x", 30, degrees=True).as_matrix()
    dpos, dang = pose_delta(Ta, Tb)
    ok &= check("pose_delta", abs(dpos - 0.3) < 1e-12 and abs(dang - 30) < 1e-9, f"{dpos:.4f} m {dang:.3f} deg")
    return ok


def test_traj():
    start6 = np.array([0.2, -0.1, 0.9, 0.1, -0.2, 0.3])
    target6 = np.array([0.25, -0.1, 0.85, -0.5, 0.4, 1.0])
    traj = cart_line(start6, target6, 240)
    end_err = np.abs(traj[-1] - target6).max()
    start_err = np.abs(traj[0] - start6).max()
    R = Rotation.from_rotvec(traj[:, 3:])
    rot_steps = np.degrees((R[1:] * R[:-1].inv()).magnitude())
    pos_steps = np.linalg.norm(np.diff(traj[:, :3], axis=0), axis=1)
    ok = check("cart_line 首末点", start_err < 1e-12 and end_err < 1e-9, f"首 {start_err:.1e} 末 {end_err:.1e}")
    ok &= check("cart_line 起止速度为 0 (min-jerk)", pos_steps[0] < 1e-5 and pos_steps[-1] < 1e-5
                and rot_steps[0] < 1e-3 and rot_steps[-1] < 1e-3,
                f"首步 {pos_steps[0]*1e6:.2f} um / {rot_steps[0]:.4f} deg, 末步 {pos_steps[-1]*1e6:.2f} um / {rot_steps[-1]:.4f} deg")
    ok &= check("位置走直线", np.all(np.diff(traj[:, 2]) <= 1e-15) and np.allclose(traj[:, 1], -0.1))

    jt = joint_line(np.zeros(7), np.ones(7), 100)
    ok &= check("joint_line 首末点", np.allclose(jt[0], 0) and np.allclose(jt[-1], 1))

    dpos, dang = pose_gap(start6, target6)
    dur = cart_duration(dpos, dang, 0.1, 45.0, 2.0)
    ok &= check("cart_duration", abs(dur - max(2.0, dpos / 0.1, dang / 45.0)) < 1e-12, f"{dur:.2f}s")
    ok &= check("joint_duration", joint_duration(1.0, 0.35, 2.0) > 2.0 and joint_duration(0.1, 0.35, 2.0) == 2.0)
    return ok


def test_matrix_files(tmp: Path):
    T = np.eye(4)
    T[:3, 3] = [0.1, 0.2, 0.3]
    T[:3, :3] = Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix()
    ok = check("save/load .npy", np.allclose(load_matrix(save_transform(tmp / "a.npy", T)), T))
    (tmp / "b.json").write_text(json.dumps({"T_flange_cam": T.tolist()}))
    ok &= check("load .json (T_flange_cam)", np.allclose(load_matrix(tmp / "b.json"), T))
    (tmp / "c.json").write_text(json.dumps({"calibration_result": {"transform": T.tolist()}}))
    ok &= check("load .json (manip_ws 标定工具格式)", np.allclose(load_matrix(tmp / "c.json"), T))
    ref = MANIP / "pose_estimate" / "calib" / "carlibration_0820.json"
    if ref.exists():
        Th = load_matrix(ref)
        R = Th[:3, :3]
        ok &= check("manip_ws 手眼文件", np.allclose(R @ R.T, np.eye(3), atol=1e-3)
                    and abs(np.linalg.det(R) - 1) < 1e-3, f"T_flange_cam=\n{np.round(Th, 4)}")
    return ok


def test_config(tmp: Path):
    cfg = load_config()
    ok = check("load_config", cfg.motion.max_lin_speed > 0 and cfg.sam3.ckpt.endswith(".pt"))
    task_dir = tmp / "tasks" / "demo"
    task_dir.mkdir(parents=True)
    (task_dir / "task.yaml").write_text('arm: right\nprompt: "cup"\ninstance_idx: 1\n')
    config_mod.TASKS_DIR = tmp / "tasks"
    task = load_task("demo", cfg)
    ok &= check("load_task", task.arm == "right" and task.instance_idx == 1
                and task.hand_eye_path.name == "hand_eye_right.json"
                and task.icp_voxel_size == cfg.cloud.icp_voxel_size
                and task.correction == task_dir / "04_grasp_correction.npy")
    ok &= check("load_task 不写 gripper_close = 不闭合夹爪", task.gripper_close is None)

    (task_dir / "task.yaml").write_text('arm: right\nprompt: "cup"\ngripper_close: 0.0581\n')
    task = load_task("demo", cfg)
    ok &= check("load_task gripper_close", task.gripper_close == 0.0581
                and task.target_dz == 0.0 and task.post_close_dz == 0.0)

    (task_dir / "task.yaml").write_text(
        'arm: right\nprompt: "cup"\ntarget_dy: -0.01\ntarget_dz: 0.02\npost_close_dz: -0.15\n')
    task = load_task("demo", cfg)
    ok &= check("load_task target_dy / target_dz / post_close_dz",
                task.target_dy == -0.01 and task.target_dz == 0.02 and task.post_close_dz == -0.15)

    (task_dir / "task.yaml").write_text('arm: right\nprompt: "cup"\ngripper_close: 0.581\n')
    try:
        load_task("demo", cfg)
        ok &= check("gripper_close 超出行程时报错", False, "没报错")
    except SystemExit as e:
        ok &= check("gripper_close 超出行程时报错", True, str(e).splitlines()[0][:70])
    return ok


def test_icp_regression(n_runs=5):
    """移植前后的配准实现必须等价: 调用 RANSAC 时的输入完全相同, 之后的手写 ICP 精修结果逐位一致.

    Open3D 的 RANSAC 带随机性, 全局种子也管不住它内部全部的随机状态, 所以这里把 RANSAC
    换成一个桩: 记录收到的参数, 并返回 "原保存解 + 小扰动" 作为固定初值, 再比较两个实现的
    记录和最终结果. 对称物体单次配准有三到五成概率落到对称分支, 那是 RANSAC 本身的行为,
    不在这条测试的范围内.
    """
    import open3d as o3d

    from grasp.icp_pose import DEFAULT_ICP_VOXEL_SIZE, load_ply_as_numpy

    try:
        from pose_estimate.icp_pose import register_template_to_scene as register_original
    except ImportError as e:
        print(f"[skip] manip_ws 的 pose_estimate 导入不了: {e}")
        return True

    reg = o3d.pipelines.registration
    real_ransac = reg.registration_ransac_based_on_feature_matching
    init = {"T": None}
    calls = []

    def stub(source, target, source_feature, target_feature, mutual_filter, max_correspondence_distance,
             estimation_method, ransac_n, checkers, criteria):
        calls.append({
            "points": (len(source.points), len(target.points)),
            "normals": (np.asarray(source.normals).copy(), np.asarray(target.normals).copy()),
            "features": (np.asarray(source_feature.data).copy(), np.asarray(target_feature.data).copy()),
            "args": (mutual_filter, max_correspondence_distance, type(estimation_method).__name__, ransac_n,
                     len(checkers), criteria.max_iteration, criteria.confidence),
        })
        return types.SimpleNamespace(transformation=init["T"])

    reg.registration_ransac_based_on_feature_matching = stub
    try:
        ok = True
        for obj in ("kongqikaiguan", "knob", "green_button"):
            template = RUNS / obj / "template.ply"
            runs = [d for d in sorted((RUNS / obj / "log").glob("run_*"))
                    if (d / "03_icp_transform.npy").exists() and (d / "02_cloud_processed.ply").stat().st_size > 600]
            if not template.exists() or not runs:
                print(f"[skip] {obj}: 没有模板或运行记录")
                continue
            tmpl = load_ply_as_numpy(template)
            for run in runs[-n_runs:]:
                scene = load_ply_as_numpy(run / "02_cloud_processed.ply")
                T_saved = np.load(run / "03_icp_transform.npy")
                init["T"] = T_saved.copy()
                init["T"][:3, :3] = T_saved[:3, :3] @ Rotation.from_rotvec([0.05, -0.04, 0.06]).as_matrix()
                init["T"][:3, 3] += [0.004, -0.003, 0.005]

                outputs = []
                for fn in (register_original, register_template_to_scene):
                    calls.clear()
                    with contextlib.redirect_stdout(io.StringIO()):
                        T = fn(tmpl, scene, voxel_size=DEFAULT_ICP_VOXEL_SIZE)
                    outputs.append((calls[0], T))

                (call_old, T_old), (call_new, T_new) = outputs
                same_call = (call_old["points"] == call_new["points"] and call_old["args"] == call_new["args"]
                             and all(np.array_equal(a, b) for a, b in zip(call_old["normals"] + call_old["features"],
                                                                         call_new["normals"] + call_new["features"])))
                same_T = np.array_equal(T_old, T_new)
                dpos, dang = _compare(T_new, T_saved)
                ok &= check(f"icp {obj}/{run.name}", same_call and same_T,
                            f"RANSAC 输入{'一致' if same_call else '不一致'}, "
                            f"精修结果{'逐位一致' if same_T else '不一致'}; "
                            f"精修解与原保存解差 {dpos:.2f} mm / {dang:.2f} deg")
        return ok
    finally:
        reg.registration_ransac_based_on_feature_matching = real_ransac


def _compare(Ta, Tb):
    dpos = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * 1000)
    dang = float(np.degrees(
        (Rotation.from_matrix(Ta[:3, :3]) * Rotation.from_matrix(Tb[:3, :3]).inv()).magnitude()
    ))
    return dpos, dang


def test_pipeline_from_saved_frame():
    """用保存的 mask + depth 核对针孔反投影路径, 再把它包成逐像素点云走一遍 'SDK 点云' 路径.

    两条路径给后续处理的点云应当一致; 整条 estimate_grasp_pose 能跑通且过配准质量门槛.
    """
    import cv2

    run = sorted(d for d in (RUNS / "kongqikaiguan" / "log").glob("run_*") if (d / "seg_debug").is_dir())[-1]
    masks = sorted((run / "seg_debug").glob("*_mask.png"))
    intr = CameraIntrinsics.from_json(MANIP / "pose_estimate" / "calib" / "camera_intrinsics.json")
    # 失败的运行会留下空的 depth.png, 挑最近一组 mask / depth 都读得出来且分辨率一致的
    for mask_path in sorted(masks, reverse=True):
        depth_path = mask_path.with_name(mask_path.name.replace("_mask.png", "_depth.png"))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH)
        if mask is not None and depth is not None and mask.shape == depth.shape:
            break
    else:
        print("[skip] 没有可用的 mask + depth")
        return True

    cloud_pinhole = mask_to_pointcloud(mask, depth, intr)
    h, w = depth.shape
    ys, xs = np.where(mask > 0)
    z = depth[ys, xs].astype(np.float64) / 10000.0
    keep = z > 0
    cloud_hwc = np.zeros((h, w, 3), dtype=np.float32)  # 逐像素点云, mm, 无效点为 0
    cloud_hwc[ys[keep], xs[keep], 0] = (xs[keep] - intr.cx) * z[keep] / intr.fx * 1000.0
    cloud_hwc[ys[keep], xs[keep], 1] = (ys[keep] - intr.cy) * z[keep] / intr.fy * 1000.0
    cloud_hwc[ys[keep], xs[keep], 2] = z[keep] * 1000.0
    cloud_sdk = mask_select_pointcloud(mask, cloud_hwc)

    ok = check("针孔反投影 与 逐像素点云选点 结果一致",
               cloud_sdk.shape == cloud_pinhole.shape and np.allclose(cloud_sdk, cloud_pinhole, atol=1e-6),
               f"{cloud_pinhole.shape[0]} 点, 最大差 {np.abs(cloud_sdk - cloud_pinhole).max():.2e} m")

    T_hand_eye = load_matrix(MANIP / "pose_estimate" / "calib" / "carlibration_0820.json")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        T = estimate_grasp_pose(mask, depth, intr, cloud_hwc=cloud_hwc, T_base_flange=np.eye(4),
                                T_flange_cam=T_hand_eye, template_path=RUNS / "kongqikaiguan" / "template.ply")
    quality = [line for line in log.getvalue().splitlines() if line.startswith("配准质量")]
    ok &= check("estimate_grasp_pose 整条流程 (SDK 点云路径)", T.shape == (4, 4) and bool(quality),
                quality[0] if quality else "")
    return ok


def test_exemplar_config(tmp: Path):
    """exemplar 配置: 两种写法 (annotation JSON / 直接 box_xywh), prompt 可省, 缺东西时报错."""
    ex_dir = tmp / "tasks" / "pen"
    ex_dir.mkdir(parents=True)
    (ex_dir / "ref.jpg").write_bytes(b"\xff\xd8\xff")  # 只查存在性, 不解码
    (ex_dir / "ref.json").write_text(json.dumps({"image": "wherever/test2.jpeg", "box_xywh": [132, 91, 204, 266]}))
    config_mod.TASKS_DIR = tmp / "tasks"

    (ex_dir / "task.yaml").write_text("arm: left\nexemplar:\n  image: ref.jpg\n  annotation: ref.json\n")
    task = load_task("pen", load_config())
    ok = check("exemplar + annotation", task.prompt is None and task.exemplar.box_xywh == [132, 91, 204, 266]
               and task.exemplar.image_path == ex_dir / "ref.jpg")

    (ex_dir / "task.yaml").write_text("arm: right\nexemplar:\n  image: ref.jpg\n  box_xywh: [10, 20, 30, 40]\n")
    task = load_task("pen", load_config())
    ok &= check("exemplar + box_xywh", task.arm == "right" and task.exemplar.box_xywh == [10, 20, 30, 40]
                and task.hand_eye_path.name == "hand_eye_right.json")

    for bad, why in (
        ("arm: left\n", "prompt 和 exemplar 都没写"),
        ("arm: left\nexemplar:\n  image: nope.jpg\n  box_xywh: [1, 2, 3, 4]\n", "示例图不存在"),
        ("arm: left\nexemplar:\n  image: ref.jpg\n", "没写框"),
        ("arm: left\nexemplar:\n  image: ref.jpg\n  box_xywh: [1, 2, 0, 4]\n", "框宽高为 0"),
    ):
        (ex_dir / "task.yaml").write_text(bad)
        try:
            load_task("pen", load_config())
            ok &= check(f"exemplar 配置报错: {why}", False, "没报错")
        except SystemExit as e:
            ok &= check(f"exemplar 配置报错: {why}", True, str(e).splitlines()[0][:70])
    return ok


def main():
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        results["transforms"] = test_transforms()
        results["traj"] = test_traj()
        results["matrix_files"] = test_matrix_files(Path(tmp))
        results["config"] = test_config(Path(tmp))
        results["exemplar_config"] = test_exemplar_config(Path(tmp))
    results["icp_regression"] = test_icp_regression()
    results["pipeline"] = test_pipeline_from_saved_frame()
    failed = [k for k, v in results.items() if not v]
    print(f"\n{len(results) - len(failed)}/{len(results)} 组通过" + (f", 失败: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
