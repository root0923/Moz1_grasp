#!/usr/bin/env python3
"""笔记本 -> Moz1 机器人的部署工具.

机器人上没有 sshpass / 免密登录, 这里用 ssh 的 askpass 机制喂密码, 所以 rsync、脚本都能直接走管道.

用法 (任意目录下执行):
  python3 tools/deploy.py push            代码 -> ~/jezetek_ws/src/grasp_ws
  python3 tools/deploy.py wheels          wheelhouse/ -> ~/jezetek_ws/wheelhouse/grasp/
  python3 tools/deploy.py model           sam3.pt -> ~/jezetek_ws/models/
  python3 tools/deploy.py install         机器人上离线安装到 envs/mozsdk (先备份), 装完自检
  python3 tools/deploy.py all             以上四步
  python3 tools/deploy.py sh '<命令>'     在机器人上执行一条命令

密码取环境变量 MOZ1_ROBOT_PW, 没有就提示输入.
"""
from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import tempfile
from pathlib import Path

HOST = "spirit-ai@10.42.0.1"
WS = "jez" + "e" + "tek_ws"
ROOT = Path(__file__).resolve().parent.parent  # grasp_ws/
REMOTE_SRC = f"{WS}/src/grasp_ws"
REMOTE_WHEELS = f"{WS}/wheelhouse/grasp"
MODEL_SRC = Path("/home/jzai/code/sam3/checkpoints/sam3/sam3.pt")

INSTALL_SCRIPT = r'''set -e
WS="$HOME/{ws}"
PY="$WS/envs/mozsdk/bin/python3"
WH="$WS/wheelhouse/grasp"
BAK="$WS/envs/mozsdk.bak_before_grasp"
REQ="$WS/src/grasp_ws/requirements/robot-aarch64.txt"
REQ_NODEPS="$WS/src/grasp_ws/requirements/robot-aarch64-nodeps.txt"
[ -d "$BAK" ] || cp -a "$WS/envs/mozsdk" "$BAK"
echo "[backup] SDK venv 备份在 $BAK (要还原就把它移回去覆盖 envs/mozsdk)"
"$PY" -m pip install --no-index --no-deps "$WH"/sam3-0.1.0-py3-none-any.whl
"$PY" -m pip install --no-index --no-deps --find-links "$WH" -r "$REQ_NODEPS"
"$PY" -m pip install --no-index --find-links "$WH" -r "$REQ"
# torch 只在 torch/lib 里找运行时库 (RUNPATH=$ORIGIN), 而 NVPL / cuDSS 装在各自的包目录下, 所以链过去.
# 用相对路径, 整个 venv 搬走也还有效.
SP="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
TL="$SP/torch/lib"
for lib in "$SP"/nvpl/lib/libnvpl_{{blas,lapack}}_{{core,lp64_gomp}}.so.0 "$SP"/nvidia/cu13/lib/libcudss.so.0; do
    ln -sfn "$(realpath --relative-to="$TL" "$lib")" "$TL/$(basename "$lib")"
done
if ! "$PY" -c "import torch, torchvision" 2>/dev/null; then
    echo "torch 仍然导入失败, 未解析的库:"; ldd "$TL/libtorch_cpu.so" "$TL/libtorch_python.so" | grep 'not found'; exit 1
fi
echo "[install] done"
'''.format(ws=WS)

SELFTEST_SCRIPT = r'''set -e
WS="$HOME/{ws}"
"$WS/envs/mozsdk/bin/python3" "$WS/src/grasp_ws/tools/selftest.py"
echo
echo "===== SDK 只读测试 (不产生运动) ====="
bash "$WS/scripts/run_readtest.sh" 2>&1 | tail -8
for arm in left right; do bash "$WS/src/grasp_ws/run.sh" pose --arm "$arm"; done
'''.format(ws=WS)


class Remote:
    def __init__(self):
        pw = os.environ.get("MOZ1_ROBOT_PW") or getpass.getpass(f"{HOST} 的密码: ")
        askpass = Path(tempfile.mkdtemp(prefix="grasp_askpass_")) / "ask.sh"
        askpass.write_text('#!/bin/sh\nprintf %s "$MOZ1_ROBOT_PW"\n')
        askpass.chmod(0o700)
        self.env = dict(
            os.environ,
            MOZ1_ROBOT_PW=pw,
            SSH_ASKPASS=str(askpass),
            SSH_ASKPASS_REQUIRE="force",
            DISPLAY=os.environ.get("DISPLAY", ":0"),
        )

    def sh(self, script: str) -> int:
        """在机器人上用 bash 执行 script (经 stdin 传入)."""
        proc = subprocess.run(["ssh", "-o", "StrictHostKeyChecking=no", HOST, "bash -s"],
                              input=script, text=True, env=self.env)
        return proc.returncode

    def rsync(self, src: str, dst: str, *opts: str) -> None:
        subprocess.run(
            ["rsync", "-a", "--info=progress2", "--info=name0", *opts,
             "-e", "ssh -o StrictHostKeyChecking=no", src, f"{HOST}:{dst}"],
            env=self.env, check=True,
        )


def push(r: Remote) -> None:
    """代码目录带 --delete (改名 / 删除的文件要同步过去); 配置和任务数据不带, 免得删掉机器人上的结果."""
    r.sh(f"mkdir -p {REMOTE_SRC}")
    r.rsync(f"{ROOT}/grasp/", f"{REMOTE_SRC}/grasp/", "--delete", "--exclude=__pycache__")
    for name in ("run.sh", "README.md", "config", "requirements", "tools", "tests", "tasks"):
        if (ROOT / name).exists():
            r.rsync(f"{ROOT}/{name}", f"{REMOTE_SRC}/", "--exclude=__pycache__")


def wheels(r: Remote) -> None:
    local = ROOT / "wheelhouse"
    wheels_needed = ["sam3-0.1.0-py3-none-any.whl",
                     "torch-2.10.0-cp312-cp312-linux_aarch64.whl",
                     "open3d-0.20.0-cp312-cp312-manylinux_2_35_aarch64.whl",
                     "pyorbbecsdk2-2.1.4-cp312-cp312-manylinux_2_27_aarch64.whl",
                     "nvidia_cudss_cu13-0.7.1.6-py3-none-manylinux_2_17_aarch64.whl"]
    missing = [w for w in wheels_needed if not (local / w).exists()]
    if missing:
        raise SystemExit(f"wheelhouse 里缺 {missing}, 先跑 bash tools/fetch_wheels.sh")
    r.sh(f"mkdir -p {REMOTE_WHEELS}")
    r.rsync(f"{local}/", f"{REMOTE_WHEELS}/")


def model(r: Remote) -> None:
    if not MODEL_SRC.exists():
        raise SystemExit(f"模型文件不存在: {MODEL_SRC}")
    r.sh(f"mkdir -p {WS}/models")
    r.rsync(str(MODEL_SRC), f"{WS}/models/", "--partial", "--append-verify")


def install(r: Remote) -> None:
    for script in (INSTALL_SCRIPT, SELFTEST_SCRIPT):
        if r.sh(script) != 0:
            raise SystemExit("机器人上的安装 / 自检失败, 看上面的输出")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["push", "wheels", "model", "install", "all", "sh"])
    ap.add_argument("rest", nargs="*", help="sh: 在机器人上执行的命令")
    args = ap.parse_args()

    remote = Remote()
    if args.cmd == "push":
        push(remote)
    elif args.cmd == "wheels":
        wheels(remote)
    elif args.cmd == "model":
        model(remote)
    elif args.cmd == "install":
        install(remote)
    elif args.cmd == "all":
        wheels(remote)
        push(remote)
        model(remote)
        install(remote)
    else:
        raise SystemExit(remote.sh(" ".join(args.rest)))


if __name__ == "__main__":
    main()
