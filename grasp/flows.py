"""流程: 做模板 / 示教 (两步) / 执行 / 读位姿 / 夹爪.

示教分两步, 因为平板和 SDK 不能同时持有控制权:
  teach         (SDK)  拍照 + 估物体位姿, 结束后释放控制权
  teach-record  (只读) 用平板把臂挪到抓取位姿后, 记录当前末端位姿, 算出 T_correction
"""
from __future__ import annotations

import datetime
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from grasp.config import ROOT, TASKS_DIR, load_task
from grasp.transforms import format_pose, load_matrix, pose_delta, save_transform


_NO_ENTER = False


def confirm(message: str) -> None:
    """运动前的确认: 回车继续, Ctrl+C 取消. run --no-enter 时不问, 直接继续."""
    if _NO_ENTER:
        print(f"[no-enter] {message} -> 继续", flush=True)
        return
    input(f"{message}  [回车继续, Ctrl+C 取消] ")


def make_camera(cfg):
    from grasp.camera import OrbbecCamera

    c = cfg.camera
    return OrbbecCamera(ip=c.ip, port=c.port, width=c.width, height=c.height, fps=c.fps,
                        warmup_frames=c.warmup_frames)


def make_segmenter(cfg):
    """分割器: 常驻服务就绪就连它 (省掉每次十几秒的模型加载), 否则在本进程里加载模型."""
    from grasp.segment import (
        STATUS_ERROR, STATUS_LOADING, STATUS_OK, Flip180Segmenter, RemoteSegmenter, Sam3Segmenter, SERVER_PORT,
        server_status,
    )

    ckpt = ROOT / cfg.sam3.ckpt
    if not ckpt.exists():
        raise SystemExit(f"SAM3 权重不存在: {ckpt}")

    status = server_status()
    if status == STATUS_OK:
        print(f"[sam3] 使用常驻服务 (127.0.0.1:{SERVER_PORT})")
        seg = RemoteSegmenter()
    else:
        why = {
            STATUS_LOADING: "常驻服务还在加载模型",
            STATUS_ERROR: "常驻服务的模型没加载成功 (看它的日志)",
        }.get(status, "没有常驻服务")
        hint = "稍等它就绪" if status == STATUS_LOADING else "可以先起: bash run.sh serve &"
        print(f"[sam3] {why}, 本次在本进程加载模型 ({hint})")
        seg = Sam3Segmenter(ckpt, cfg.sam3.conf)
    if cfg.camera.flip180:
        print("[seg] 相机上下颠倒安装: 送分割前把图转 180°, 结果转回原图坐标")
        return Flip180Segmenter(seg)
    return seg


def make_run_dir(task_dir: Path) -> Path:
    """tasks/<task>/run_YYYYMMDD_HHMMSS/, 同秒冲突自动加 _1/_2..."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = task_dir / f"run_{ts}"
    i = 1
    while run_dir.exists():
        run_dir = task_dir / f"run_{ts}_{i}"
        i += 1
    run_dir.mkdir(parents=True)
    return run_dir


def return_to_photo_pose(arm, task) -> None:
    """有记录过的拍照位就先回过去 (关节空间)."""
    if not task.photo_joints.exists():
        return
    q_photo = np.load(task.photo_joints)
    print(f"[move] 拍照位关节角 (deg): {np.round(np.degrees(q_photo), 1).tolist()}")
    confirm("回拍照位?")
    arm.move_joints(q_photo)


def cmd_serve(args, cfg):
    """SAM3 常驻分割服务, 前台运行, Ctrl+C 停止."""
    from grasp.seg_server import SegmentServer
    from grasp.segment import SERVER_HOST, SERVER_PORT, STATUS_OK, server_status

    if server_status() == STATUS_OK:
        raise SystemExit(f"分割服务已经在跑 ({SERVER_HOST}:{SERVER_PORT}), 不用重复启动")
    try:
        SegmentServer(ROOT / cfg.sam3.ckpt, cfg.sam3.conf).serve_forever()
    except KeyboardInterrupt:
        print("\n[seg-server] 已停止")


def cmd_template(args, cfg):
    """拍一帧 -> SAM3 分割 -> 选点 -> 质心置零 -> tasks/<task>/template.ply.

    模板存的是原始选点云, 不在这里做预处理: 运行时模板和场景走同一套
    preprocess_cloud (见 icp_pose.estimate_T_base_grasp), 保证两边处理一致.
    """
    from grasp.cloud_from_mask import mask_select_pointcloud
    from grasp.pipeline import save_debug_frame, segment_target
    from grasp.segment import pick_instance, visualize
    from grasp.viz import save_ply

    task = load_task(args.task, cfg)
    task_dir = TASKS_DIR / task.name
    task_dir.mkdir(parents=True, exist_ok=True)
    how = f"示例图 {task.exemplar.image_path.name} 框 {task.exemplar.box_xywh}" if task.exemplar else repr(task.prompt)
    print(f"[template] 任务 {task.name}: 分割方式={how}, 输出 {task.template}")

    seg = make_segmenter(cfg)
    with make_camera(cfg) as cam:
        frame = cam.capture()
    print(f"[capture] rgb={frame.rgb.shape} depth={frame.depth.shape} cloud={frame.cloud_hwc.shape}")

    result = segment_target(seg, frame.rgb, task)
    mask, chosen = pick_instance(result, task.instance_idx, task.mask_dilate_px)
    save_debug_frame(task_dir / "template_debug", time.strftime("%Y%m%d_%H%M%S"), frame, mask,
                     visualize(frame.rgb, result, chosen["index"]))

    cloud = mask_select_pointcloud(mask, frame.cloud_hwc)
    print(f"[cloud] {cloud.shape[0]} pts (原始选点)")
    if cloud.shape[0] < 100:
        raise RuntimeError(f"选点过少 ({cloud.shape[0]}), 检查 mask/深度是否对齐")

    cloud = cloud - cloud.mean(axis=0)  # 原点挪到物体质心
    save_ply(cloud, task.template)
    print(f"[saved] 模板 (原始选点, 质心置零) -> {task.template}")
    extent = (cloud.max(axis=0) - cloud.min(axis=0)) * 1000
    print(f"  bbox 尺寸 [mm]: {np.round(extent, 1).tolist()}   点数: {cloud.shape[0]}")


def cmd_teach(args, cfg):
    """示教第 1 步: 拍照 + 估物体位姿, 存为 teach/04_grasp_target.npy; 同时记下拍照位的关节角."""
    from grasp.pipeline import perceive_target
    from grasp.robot import close_arm, open_arm

    task = load_task(args.task, cfg)
    if not task.template.exists():
        raise SystemExit(f"模板文件不存在: {task.template}\n先跑: bash run.sh template --task {task.name}")
    T_flange_cam = load_matrix(task.hand_eye_path)
    print(f"[hand-eye] {task.hand_eye_path}")
    seg = make_segmenter(cfg)

    arm = open_arm(task.arm, cfg.motion)
    try:
        return_to_photo_pose(arm, task)
        with make_camera(cfg) as cam:
            T_base_flange = arm.flange_pose()
            T_base_grasp, _ = perceive_target(cam, seg, task, T_base_flange, T_flange_cam,
                                              save_dir=task.teach_dir)
        np.save(task.photo_joints, arm.joint_pos())
        save_transform(task.teach_dir / "04_photo_flange.npy", T_base_flange, title="拍照时刻法兰位姿 (base 系)")
        print(f"[saved] 拍照位关节角 -> {task.photo_joints}")
    finally:
        close_arm(arm)

    print("\n========== 示教第 1 步完成 ==========")
    print(f"物体位姿 T_base_grasp: {format_pose(T_base_grasp)}")
    print(f"已存到 {task.teach_dir / '04_grasp_target.npy'}")
    print("下一步 (用平板, 物体和底盘都不要动):")
    print("  1. 平板连接控制器 (SDK 控制权已释放)")
    print(f"  2. 把 {task.arm} 臂挪到抓取时想要的末端位姿")
    print(f"  3. 执行 (只读, 平板连着也行): bash run.sh teach-record --task {task.name}")


def cmd_teach_record(args, cfg):
    """示教第 2 步 (只读): 记录当前末端位姿, T_correction = inv(T_base_grasp) @ T_base_ee_taught."""
    from grasp.robot import RosReader

    task = load_task(args.task, cfg)
    grasp_path = task.teach_dir / "04_grasp_target.npy"
    if not grasp_path.exists():
        raise SystemExit(f"缺少 {grasp_path}\n先跑: bash run.sh teach --task {task.name}")
    T_base_grasp = load_matrix(grasp_path)

    with RosReader() as reader:
        T_base_ee = reader.flange_pose(task.arm)
    T_correction = np.linalg.inv(T_base_grasp) @ T_base_ee
    save_transform(task.teach_dir / "04_taught_ee.npy", T_base_ee, title="示教的末端位姿 (base 系)")
    save_transform(task.correction, T_correction,
                   title="T_correction = inv(T_base_grasp) @ T_base_ee_taught; 用法 T_target = T_base_grasp @ T_correction")

    print("\n========== 示教第 2 步完成 ==========")
    print(f"物体位姿 T_base_grasp: {format_pose(T_base_grasp)}")
    print(f"示教末端 T_base_ee   : {format_pose(T_base_ee)}")
    print(f"T_correction         : {format_pose(T_correction)}")
    print(f"[saved] {task.correction}")
    print(f"验证: 断开平板后执行 bash run.sh run --task {task.name}")


def cmd_run(args, cfg):
    """拍照 + 估物体位姿 + 应用 T_correction -> 移到目标末端位姿 -> 闭合夹爪 -> 回拍照点.

    只有 task.yaml 写了 gripper_close 时才闭合夹爪 (同样回车确认).
    target_dy / target_dz: 算出的目标位姿在 base 系下 y / z 加偏移; post_close_dz: 闭合夹爪后沿 base 系 z 再走一步.
    """
    from grasp.pipeline import perceive_target
    from grasp.robot import close_arm, open_arm

    global _NO_ENTER
    _NO_ENTER = bool(getattr(args, "no_enter", False))
    if _NO_ENTER:
        print("[run] --no-enter: 全程不再回车确认, 每一步直接执行 (Ctrl+C 仍可随时中止)")

    task = load_task(args.task, cfg)
    if not task.template.exists():
        raise SystemExit(f"模板文件不存在: {task.template}\n先跑: bash run.sh template --task {task.name}")
    if not task.correction.exists():
        raise SystemExit(f"T_correction 文件不存在: {task.correction}\n先跑: bash run.sh teach --task {task.name}")
    T_correction = load_matrix(task.correction)
    T_flange_cam = load_matrix(task.hand_eye_path)
    run_dir = make_run_dir(TASKS_DIR / task.name)
    print(f"[run] 任务 {task.name}, 臂 {task.arm}, 中间文件 -> {run_dir}")
    seg = make_segmenter(cfg)

    arm = open_arm(task.arm, cfg.motion)
    try:
        return_to_photo_pose(arm, task)
        with make_camera(cfg) as cam:
            T_base_flange = arm.flange_pose()
            T_base_grasp, T_target = perceive_target(cam, seg, task, T_base_flange, T_flange_cam,
                                                     save_dir=run_dir, T_correction=T_correction)
        save_transform(run_dir / "04_photo_flange.npy", T_base_flange, title="拍照时刻法兰位姿 (base 系)")

        if task.target_dy or task.target_dz:
            T_target = T_target.copy()
            T_target[1, 3] += task.target_dy
            T_target[2, 3] += task.target_dz
            print(f"[pose] 目标偏移 dy={task.target_dy:+.3f} dz={task.target_dz:+.3f} m -> {format_pose(T_target)}")

        dpos, dang = pose_delta(T_base_flange, T_target)
        print(f"\n目标末端位姿 {format_pose(T_target)}")
        print(f"相对拍照位: 平移 {dpos * 1000:.0f} mm, 旋转 {dang:.0f} deg")
        confirm("移动到目标末端位姿?")
        arm.move_cart(T_target)
        if task.gripper_close is not None:
            confirm(f"闭合夹爪到 {task.gripper_close} m?")
            arm.set_gripper(task.gripper_close)
        if task.post_close_dz:
            T_after = T_target.copy()
            T_after[2, 3] += task.post_close_dz
            confirm(f"沿 base 系 z 移动 {task.post_close_dz:+.2f} m?")
            arm.move_cart(T_after)
        confirm("已到目标位姿. 回拍照点?")
        arm.move_cart(T_base_flange)
    finally:
        close_arm(arm)
    print(f"\n[done] 中间文件 -> {run_dir}")


def cmd_pose(args, cfg):
    """打印当前末端位姿 (只读, 平板连着时也能用). 外部手眼标定时用它记录机器人位姿.

    --watch: 连续刷新, 用平板点动时实时看位姿变化, Ctrl+C 退出.
    """
    from grasp.robot import RosReader

    with RosReader() as reader:
        if args.watch:
            print(f"{args.arm} 臂末端位姿 (base 系), 每 {args.watch}s 刷新, Ctrl+C 退出:")
            try:
                while True:
                    T = reader.flange_pose(args.arm)
                    print(f"\r{format_pose(T)}   ", end="", flush=True)
                    time.sleep(args.watch)
            except KeyboardInterrupt:
                print("\n退出")
            return
        st = reader.status()
        T = reader.flange_pose(args.arm)
    print(f"motor_status={st['motor_status']} control_mode={st['control_mode']} task_mode={st['task_mode']}"
          "  (下标 2 = 左臂, 3 = 右臂)")
    print(f"{args.arm} 臂末端位姿 (base 系): {format_pose(T)}")
    print(np.array2string(T, precision=6, prefix="  "))
    if args.out:
        print(f"[saved] -> {save_transform(args.out, T, title=f'{args.arm} 臂末端位姿 (base 系)')}")


def cmd_move(args, cfg):
    """单步运动测试: 相对当前位姿平移/旋转 (base 系), 或绝对关节角 (度), 或绝对位姿文件.

    需要双臂上电 + 位置模式, 平板断开 (要申请控制权). 执行前打印目标并确认.
    """
    from grasp.robot import close_arm, open_arm

    if args.joints and args.to:
        raise SystemExit("--joints 和 --to 只能二选一")
    rel = (args.dx, args.dy, args.dz, args.drx, args.dry, args.drz)

    arm = open_arm(args.arm, cfg.motion)
    try:
        if args.joints:
            try:
                q_deg = [float(v) for v in args.joints.split(",")]
            except ValueError:
                raise SystemExit(f"--joints 应为 7 个逗号分隔的数字 (度), 实际 {args.joints!r}")
            if len(q_deg) != 7:
                raise SystemExit(f"--joints 需要 7 个关节角 (度), 实际 {len(q_deg)} 个")
            print(f"当前关节角 (deg): {np.round(np.degrees(arm.joint_pos()), 1).tolist()}")
            print(f"目标关节角 (deg): {q_deg}")
            confirm("关节运动?")
            arm.move_joints(np.deg2rad(q_deg))
            return

        T_now = arm.flange_pose()
        T_target = T_now.copy()
        if args.to:
            T_target = load_matrix(args.to)
        else:
            if all(v == 0.0 for v in rel):
                raise SystemExit("没有给任何运动量: 用 --dx/--dy/--dz/--drx/--dry/--drz, 或 --joints, 或 --to")
            R_delta = Rotation.from_rotvec(np.deg2rad(rel[3:]))
            T_target[:3, :3] = (R_delta * Rotation.from_matrix(T_now[:3, :3])).as_matrix()
            T_target[:3, 3] += rel[:3]
        dpos, dang = pose_delta(T_now, T_target)
        print(f"当前位姿: {format_pose(T_now)}")
        print(f"目标位姿: {format_pose(T_target)}")
        print(f"相对运动: 平移 {dpos * 1000:.1f} mm, 旋转 {dang:.1f} deg")
        confirm("运动?")
        arm.move_cart(T_target)
    finally:
        close_arm(arm)


def cmd_gripper(args, cfg):
    """设置夹爪开度. 未经实机验证."""
    from grasp.robot import close_arm, open_arm

    arm = open_arm(args.arm, cfg.motion)
    try:
        arm.set_gripper(args.pos, args.duration)
    finally:
        close_arm(arm)
