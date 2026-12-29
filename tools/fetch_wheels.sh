#!/bin/bash
# 笔记本上执行: 下载机器人 (aarch64 / cp312) 需要的全部 wheel 到输出目录, 之后用 deploy.py 传到机器人.
#
# 用法:
#   bash tools/fetch_wheels.sh [输出目录]        # 默认 <grasp_ws>/wheelhouse
#   SAM3_SRC=/home/jzai/code/sam3 bash tools/fetch_wheels.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-$HERE/../wheelhouse}"
SAM3_SRC="${SAM3_SRC:-/home/jzai/code/sam3}"
IDX="https://pypi.jetson-ai-lab.io/sbsa/cu130"

mkdir -p "$OUT"
cd "$OUT"

# 已存在且字节数一致则跳过
fetch() {  # fetch <文件名> <字节数> <URL>
    if [ -f "$1" ] && [ "$(stat -c %s "$1")" -eq "$2" ]; then
        echo "skip $1 (已存在)"; return
    fi
    curl -L --fail -C - -o "$1" "$3"
}

echo "[1/4] torch / torchvision (jetson-ai-lab sbsa cu130)"
fetch torch-2.10.0-cp312-cp312-linux_aarch64.whl 343415688 \
    "$IDX/%2Bf/c59/7ddc0c1f8de6c/torch-2.10.0-cp312-cp312-linux_aarch64.whl"
fetch torchvision-0.25.0-cp312-cp312-linux_aarch64.whl 1985142 \
    "$IDX/%2Bf/62e/2fd4aaade43f3/torchvision-0.25.0-cp312-cp312-linux_aarch64.whl"

echo "[2/4] 本地构建只有源码包的纯 Python 依赖"
[ -e sam3-0.1.0-py3-none-any.whl ] \
    || python3 -m pip wheel --no-deps -w "$OUT" "$SAM3_SRC"
[ -e iopath-0.1.10-py3-none-any.whl ] \
    || python3 -m pip wheel --no-deps -w "$OUT" "iopath==0.1.10"
[ -e antlr4_python3_runtime-4.9.3-py3-none-any.whl ] \
    || python3 -m pip wheel --no-deps -w "$OUT" "antlr4-python3-runtime==4.9.3"

echo "[3/4] 其余依赖 (PyPI, 按 aarch64 / cp312 解析)"
# pip 26 的 --platform 只精确匹配所给标签, 不向下兼容低版本 manylinux,
# 所以把机器人 (Ubuntu 24.04, glibc 2.39) 能运行的标签全部显式列出.
# linux_aarch64 必须排第一: 同版本时 pip 按标签先后取舍, 这样才选本地目录里
# Jetson 专用的 torch 轮子, 而不是 PyPI 上同版本号的 CUDA 12 轮子.
PLATFORM_ARGS=(--platform linux_aarch64)
for glibc in $(seq 39 -1 5); do PLATFORM_ARGS+=(--platform "manylinux_2_${glibc}_aarch64"); done
PLATFORM_ARGS+=(--platform manylinux2014_aarch64 --platform manylinux2010_aarch64 --platform manylinux1_aarch64)
python3 -m pip download \
    -r "$HERE/../requirements/robot-aarch64.txt" \
    --dest "$OUT" --find-links "$OUT" --only-binary=:all: \
    "${PLATFORM_ARGS[@]}" --python-version 3.12 --implementation cp --abi cp312

echo "[4/4] 不带依赖安装的轮子"
python3 -m pip download \
    -r "$HERE/../requirements/robot-aarch64-nodeps.txt" --no-deps \
    --dest "$OUT" --only-binary=:all: \
    "${PLATFORM_ARGS[@]}" --python-version 3.12 --implementation cp --abi cp312

echo "done -> $OUT ($(du -sh "$OUT" | cut -f1))"
