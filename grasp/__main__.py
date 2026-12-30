"""Moz1 视觉抓取流程的命令行入口. 机器人上用 run.sh <子命令>."""

import argparse


def _task_arg(p):
    p.add_argument("--task", required=True, help="任务名, 对应 tasks/<task>/task.yaml")
    return p


def _arm_arg(p):
    p.add_argument("--arm", choices=["left", "right"], required=True, help="用哪条臂")
    return p


def _pose_args(p):
    _arm_arg(p)
    p.add_argument("--out", default=None, help="保存位姿的 .npy 路径")
    p.add_argument("--watch", type=float, default=None, metavar="秒",
                   help="连续读取模式: 每 N 秒刷新一次位姿 (Ctrl+C 退出)")
    return p


def _gripper_args(p):
    _arm_arg(p)
    p.add_argument("--pos", type=float, required=True, help="开度, m")
    p.add_argument("--duration", type=float, default=None, help="持续下发的秒数, 默认取配置")
    return p


def _move_args(p):
    _arm_arg(p)
    for axis in ("dx", "dy", "dz"):
        p.add_argument(f"--{axis}", type=float, default=0.0, help="%s 方向平移量 (m, base 系)" % axis[-1].upper())
    for axis in ("drx", "dry", "drz"):
        p.add_argument(f"--{axis}", type=float, default=0.0, help="绕 base 系 %s 轴旋转 (度)" % axis[-1].upper())
    p.add_argument("--joints", default=None,
                   help="7 个关节角 (度), 逗号分隔, 绝对目标; 负数开头要用等号: --joints=-9,-50,...")
    p.add_argument("--to", default=None, help="绝对目标位姿, pose --out 存的 .npy 文件")
    return p


def _no_args(p):
    return p


def _run_args(p):
    _task_arg(p)
    p.add_argument("--no-enter", action="store_true",
                   help="全程不再回车确认, 自动连续执行到结束 (Ctrl+C 仍可中止)")
    return p


COMMANDS = {
    "template": (
        "拍一帧 + SAM3 分割 + 点云, 做 ICP 模板 tasks/<task>/template.ply",
        _task_arg,
    ),
    "teach": (
        "示教第 1 步 (SDK): 拍照 + 估物体位姿, 记拍照位关节角; 结束后释放控制权",
        _task_arg,
    ),
    "teach-record": (
        "示教第 2 步 (只读): 用平板把臂挪到抓取位姿后, 记录当前末端位姿, 算 T_correction",
        _task_arg,
    ),
    "run": (
        "拍照 + 估物体位姿 + 应用 T_correction, 移到目标末端位姿 (target_dy/target_dz 偏移), 闭合夹爪 (gripper_close), "
        "沿 z 再走 post_close_dz, 再回拍照点",
        _run_args,
    ),
    "move": (
        "单步运动测试: --dx/--dy/--dz/--drx/--dry/--drz 相对移动 (base 系), "
        "或 --joints 关节角 (度), 或 --to 位姿文件; 每次执行前确认",
        _move_args,
    ),
    "pose": (
        "打印当前末端位姿 (只读, 平板连着时也能用); --out 存成 .npy",
        _pose_args,
    ),
    "gripper": (
        "设置夹爪开度 (m, 0 闭合 ~ 0.097 张开); 另一只夹爪保持不动",
        _gripper_args,
    ),
    "serve": (
        "启动 SAM3 常驻分割服务 (加载模型一次, 约 16 s; Ctrl+C 停止). "
        "之后 template/teach/run 直接连它, 不再各自加载模型",
        _no_args,
    ),
}


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="grasp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="<子命令>")
    for name, (help_text, add_args) in COMMANDS.items():
        add_args(sub.add_parser(name, help=help_text, description=help_text))

    args = ap.parse_args(argv)
    from grasp import flows
    from grasp.config import load_config

    getattr(flows, f"cmd_{args.cmd.replace('-', '_')}")(args, load_config())


# SDK 初始化时会起子进程, 入口必须放在 __main__ 保护里
if __name__ == "__main__":
    main()
