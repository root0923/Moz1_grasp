#!/bin/bash
# Moz1 上的运行入口: source ROS 和 SDK venv 的环境, 再执行 python.
# 用法: bash run.sh <子命令> [参数]        例: bash run.sh pose --arm left
#       bash run.sh <脚本.py> [参数]       例: bash run.sh tests/test_robot_readonly.py
#       bash run.sh --help                 查看全部子命令
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source ~/ros_interface-v2.1.1.3/install/local_setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=33
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
PY="$HERE/../../envs/mozsdk/bin/python3"
if [ -f "$1" ]; then
    exec "$PY" "$@"
else
    exec "$PY" -m grasp "$@"
fi
