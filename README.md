# grasp_ws — Moz1 视觉抓取流程

做模板 → 示教 → 执行，
核心公式 `T_target = T_base_grasp @ T_correction`。

更新: SAM3输入prompts单帧分割, 对难分割的物体,可以用人工标注提示

手腕相机奥比中光Gemini 335Le, 相机sdk:https://gitee.com/orbbecdeveloper/OrbbecSDK_v2, 机器人上通过python库安装

相机是**网口版**: 地址 `172.16.1.10`（和机器人 `eth5 = 172.16.1.30` 同网段），在 `config/default.yaml` 的
`camera.ip` / `camera.port` 里配置。`camera.flip180: true` 表示相机上下颠倒安装：送分割前把图转 180°，
分割出的 mask / 框再转回原图坐标，后面的点云和位姿计算不用改；相机正过来装之后把它改成 `false`。



## 目录

```
grasp_ws/
├── run.sh                   入口
├── grasp/
│   ├── pipeline.py          分割 + 点云 + ICP -> T_base_grasp -> T_target
│   ├── icp_pose.py          FPFH + RANSAC 粗配准, 手写 ICP 精修        ┐
│   ├── preprocess.py        体素降采样 + SOR + 最大簇                  │ 算法层,
│   ├── cloud_from_mask.py   mask 选点 / 针孔反投影                     │ 从 manip_ws 原样移植
│   ├── viz.py  types.py     PLY 读写, 内参                            ┘
│   ├── camera.py            Orbbec 相机
│   ├── segment.py           SAM3: 文本提示 / 示例图提示 (标注图 + 目标图拼接)
│   ├── seg_server.py        SAM3 常驻服务 (bash run.sh serve), 模型只加载一次
│   ├── robot.py             机械臂层: SDK 流式控制 + 只读 ROS
│   ├── traj.py              min-jerk 轨迹生成
│   ├── transforms.py        位姿工具 (旋转向量 <-> 4x4)
│   ├── config.py  flows.py  __main__.py
├── config/default.yaml      全局参数 (模型路径, 相机, 运动速度 ...)
├── calib/                   手眼标定 hand_eye_left.json / hand_eye_right.json
├── tasks/<name>/            一个任务一个目录, 见下
├── tools/                   fetch_wheels.sh  deploy.py  selftest.py  annotate_box.py
├── requirements/            机器人离线依赖清单
└── tests/
```

`tasks/<name>/` 里：`task.yaml`（任务配置）、`template.ply`（ICP 模板）、`04_grasp_correction.npy`（示教结果）、
`photo_joints.npy`（拍照位关节角）、`teach/` 和 `run_*/`（中间文件和调试图）。

## 部署（笔记本上）

```bash
bash tools/fetch_wheels.sh       # 下载机器人要用的离线轮子, 只需一次
python3 tools/deploy.py push            代码 -> ~/jezetek_ws/src/grasp_ws
python3 tools/deploy.py wheels          wheelhouse/ -> ~/jezetek_ws/wheelhouse/grasp/
python3 tools/deploy.py model           sam3.pt -> ~/jezetek_ws/models/
python3 tools/deploy.py install         机器人上离线安装到 envs/mozsdk (先备份), 装完自检
python3 tools/deploy.py all             以上四步
```

改了代码之后只需 `python3 tools/deploy.py push`。密码取环境变量 `MOZ1_ROBOT_PW`，没有就会提示输入。

机器人上所有东西都在 `~/jezetek_ws/` 里：

| 路径 | 内容 |
|---|---|
| `src/grasp_ws/` | 代码 |
| `envs/mozsdk/` | SDK 的 venv，抓取流程的依赖也装在这里 |
| `envs/mozsdk.bak_before_grasp/` | 安装前的 venv 备份，要还原就移回去覆盖 `envs/mozsdk` |
| `wheelhouse/grasp/` | 离线轮子 |
| `models/sam3.pt` | SAM3 权重 |

`~/jezetek_ws/` 之外，这套流程没有往系统里写过文件（USB 相机的 udev 规则没装过，2026-12-29 确认
`/etc/udev/rules.d/99-obsensor-libusb.rules` 不存在）。**还机前**删掉 `~/jezetek_ws/` 即可。

## 首次使用

1. **手眼标定**：把外部标定的结果放到 `calib/hand_eye_left.json`（或 `hand_eye_right.json`），
   内容是 `{"T_flange_cam": [[...4 行...]]}`，4x4，表示相机光学系 → 法兰系的变换
   （`p_flange = T_flange_cam @ p_cam`）。也接受 `.npy`，以及 manip_ws 那套标定工具输出的
   `{"calibration_result": {"transform": ...}}`。标定过程中记录机器人位姿用
   `bash run.sh pose --arm left --out poses/01.npy`。

   **用 Moz1 SDK + 网口相机自动采集和求解**（棋盘格：6×8 内角点，方格 25mm）：
   ```bash
   bash run.sh tools/handeye_collect.py --arm left   # 交互: 输入位姿(x,y,z m + rx,ry,rz rad)移动 / 回车拍照 / d 撤销 / q 退出
   bash run.sh tools/handeye_solve.py --arm left     # 离线求解 -> calib/hand_eye_left.json (T_flange_cam, 米)
   ```
   采集的图片和 `poses.json` 存在 `calib/handeye_data_<arm>/`。求解输出就是
   `{"T_flange_cam": ...}` 格式，与本项目直接兼容。`handeye_solve.py` 只依赖 numpy + opencv，
   笔记本上也能跑（`PYTHONPATH=. python3 tools/handeye_solve.py --data ... --out ...`）。
   采集前先确认相机能出图：`bash run.sh tools/camera_snap.py` 拍一帧，彩色图、深度图和点云存到 `snapshots/`
   （不动机器人，不需要控制权）。

2. **任务配置** `tasks/<name>/task.yaml`：

   ```yaml
   arm: left                 # left | right, 一个任务只用一条臂
   prompt: "circuit breaker" # SAM3 文本提示词
   instance_idx: null        # 画面里有多个时取第几个 (从 0 数); null = 置信度最高的
   ```

   可选：`mask_dilate_px`、`icp_voxel_size`、`voxel_leaf_size`、`hand_eye`（换标定文件路径）、
   `gripper_close`（执行时闭合夹爪到的开度，米；不写 = 执行时不闭合夹爪）、
   `target_dy` / `target_dz`（目标末端位姿沿 base 系 y / z 的偏移，米）、
   `post_close_dz`（闭合夹爪后沿 base 系 z 的移动量，米，0 = 不动）。

   **prompt 分割不出来时，改用示例图**（见下一节）：

   ```yaml
   arm: left
   exemplar:
     image: ref.jpg          # 标注图, 放在任务目录里
     annotation: ref.json    # tools/annotate_box.py 的输出 (框在里面); 也可以直接写 box_xywh: [x, y, w, h]
   ```

   写了 `exemplar` 就不用写 `prompt`；两个都没写会报错。

## 示例图分割（prompt 分割不出来时用）

有的物体用文字 prompt 分割不对，这时给它一张**标注图**，让 SAM3 "照着这个找"。

1. **拼接**：标注图在左，目标图在右，两张都**不缩放**，原尺寸拼。目标侧从 `x = rw + 8` 开始。
2. **框提示**：标注框 `[x, y, w, h]` 是标注图里的像素坐标，换成中心点格式后除以拼接图的宽高，
   归一化到 0~1，作为视觉提示加在拼接图上（`add_geometric_prompt`，正样本）。
3. **推理**：SAM3 在整张拼接图上找和框里相似的东西，返回若干检测，每个带 box / mask / score。
4. **只保留目标侧（右边）**：检测框**中心点的 x ≥ boundary** 的才算；落在标注图那一侧的丢掉。
5. **裁回目标图**：mask 取 `x >= boundary` 的部分，box 的 x 坐标减去 `boundary`。
   返回的结果和文本 prompt 分割完全同构（坐标相对目标图），后面的选实例 / 深度 / ICP 不用改。

`template` / `teach` / `run` 三步里凡是分割的地方都走这个逻辑，由 `task.yaml` 里有没有 `exemplar` 决定。
`tasks/pen_demo/` 是一个配好的例子（安全笔：`ref.jpg` + `ref.json`）。

**标注怎么做**（笔记本上，需要显示器）：

```bash
python3 tools/annotate_box.py --image <图片>        # 拖框 -> 回车/空格确认, Esc 取消
```

输出 `<图片名>_box.json` 和一张画了框的预览图 `<图片名>_box.jpg`。把图片和 JSON 放进
`tasks/<task>/`，`task.yaml` 照上面写，然后 `python3 tools/deploy.py push` 同步到机器人。
`sam3/test/draw_box.py` 生成的 JSON 格式相同，可以直接用（图片路径以 `task.yaml` 里的 `image` 为准）。

**注意**：两张图尺寸相同是预期用法。拼接后 SAM3 内部会缩放到固定输入尺寸，图越宽目标侧越模糊，所以标注图别用比相机帧大得多的图。


## 流程（机器人上）

前提：双臂已上电并在位置模式（`bash ~/jezetek_ws/scripts/power_on_arms.sh`），**平板已断开**。

```bash
cd ~/jezetek_ws/src/grasp_ws

# 1. 做模板: 拍一帧 -> 分割 -> 点云 -> tasks/<name>/template.ply
bash run.sh template --task <name>

# 2. 示教第 1 步 (SDK): 在拍照位拍一张, 估出物体位姿; 记下此时的关节角作为拍照位
bash run.sh teach --task <name>

# 3. 用平板把臂挪到抓取时想要的末端位姿, 然后记录 (只读, 平板连着也行)
bash run.sh teach-record --task <name>

# 4. 执行: 回拍照位 -> 拍照 -> 估物体位姿 -> 移到目标末端位姿 -> 闭合夹爪 -> 回拍照位
bash run.sh run --task <name>
bash run.sh run --task <name> --no-enter   # 全程不回车确认, 自动连续执行 (Ctrl+C 仍可中止)
```

`task.yaml` 里写了 `gripper_close` 时，到目标末端位姿后会多一步"闭合夹爪"（同样回车确认），开度就是这个值；
没写就没有这一步。

示教拆成两步，是因为平板和 SDK 不能同时持有控制权：`teach` 结束时会释放控制权让平板能接管，
`teach-record` 只读 ROS 话题，不需要 SDK。两步之间物体和底盘不要动。

其他命令：`bash run.sh pose --arm left`（打印当前末端位姿）、`bash run.sh pose --arm left --watch 0.5`
（连续刷新，平板点动时实时看位姿变化）、
`bash run.sh gripper --arm left --pos 0.05`（夹爪开度，米，0 闭合 ~ 0.097 张开）。

### SAM3 常驻服务（省掉每次加载模型的十几秒）

加载一遍 SAM3 模型机器人上约 **16 s**。
把模型放进一个常驻服务，之后每条命令直接连它：

| | 不用服务 | 用服务 |
|---|---|---|
| 每条命令拿分割器 | 15.7 s | 0.00 s（只付一次） |
| 文本分割（1920×1200，稳态） | 0.27 s | 0.25 s（含传输） |
| 示例图分割（稳态） | ~0.25–0.29 s | ~0.25–0.29 s（含传输） |

服务启动时会**自己先热身一次**（加载 16 s + 热身 1 s，然后才打印"就绪"），所以走服务时你的**第一个
请求就是稳态耗时**（实测 302 ms）。不用服务则每条命令都要付 16 s 加载 + 1 s 冷启动。

```bash
bash run.sh serve &          # 手动起, 加载模型约 16 s + 热身 1 s, 看到 "[seg-server] 就绪" 后可用
bash run.sh template --task <name>      # 这几条会打印 "[sam3] 使用常驻服务"
bash run.sh teach --task <name>
bash run.sh run --task <name>
pkill -f "grasp serve"       # 不用了就停 (它一直占着显存)
```

服务在跑时，改了**代码**不用重启服务（客户端每次新建连接）；改了**模型权重或 conf** 才需要重启。

## 约定

- **末端位姿** `[x, y, z, rx, ry, rz]`：米 + 弧度，姿态是**旋转向量**（不是 RPY）。
- `T_A_B`：B 在 A 系下的位姿，`p_A = T_A_B @ p_B`。
- `T_base_grasp`：物体（模板）在 base 系下的位姿，原点在模板质心。
- `template.ply` 存的是做模板时选出的**原始点云**（质心置零，不做预处理）；运行时它和场景点云走同一套预处理（体素 + SOR + 最大簇），保证两边处理一致。
- `T_flange_cam`：相机光学系 → 法兰。相机系 x 向右，y 向下，z 向前。
- **深度**：`(H, W) uint16`，单位 0.1 mm，0 为无效（沿用 manip_ws）。
- 流程里所有会产生运动的步骤都要按回车确认，Ctrl+C 取消。

## 单项测试清单（实测通过的命令，2026-12-28）

```bash
cd ~/jezetek_ws/src/grasp_ws

# 只读, 平板连着也行: 状态 + 当前位姿; --watch 连续刷新, 配合平板点动实时看位姿
bash run.sh pose --arm left
bash run.sh pose --arm left --watch 0.5

# 运动: 需上电 + 位置模式 + 平板断开 (每次执行前打印目标并回车确认)
bash run.sh move --arm left --dz 0.02              # 相对移动 (base 系, 米/度)
bash run.sh move --arm left --dx 0.05 --drz 10
bash run.sh move --arm left --joints=-9,-50,-20,-90,-35,8,-7   # 关节角(度), 回 home; 负数开头必须用等号
bash run.sh pose --arm left --out /tmp/home.npy    # 存当前位姿
bash run.sh move --arm left --to /tmp/home.npy     # 绝对回到存下的位姿

# 夹爪: 同运动的前提; 行程实际 ~0 ~ 0.097 m (0.12 会被物理截断到 0.097)
bash run.sh gripper --arm left --pos 0.097         # 张开
bash run.sh gripper --arm left --pos 0.0           # 闭合; 另一只爪全程保持不动
```

老的运动工具（traj_demo）也随时可用：
```bash
# 双臂回到工作位
bash ~/jezetek_ws/scripts/run_traj_demo.sh home 10
# 双臂回到零位
bash ~/jezetek_ws/scripts/run_traj_demo.sh hang 10
```

## 夹爪操作流程与注意事项

```bash
# 每次整机开机后, 先确认夹爪 CANopen 初始化成功 (开机约 1~2 分钟后):
bash ~/jezetek_ws/scripts/check_gripper_init.sh     # GRIPPER-INIT-OK 才能用夹爪

# 用前上电 (已上电的单元自动跳过):
source ~/ros_interface-v2.1.1.3/install/local_setup.bash
bash ~/jezetek_ws/scripts/power_on_arms.sh

# 平板断开, 然后随便开合:
bash run.sh gripper --arm left --pos 0.097
bash run.sh gripper --arm left --pos 0.0
```

- **夹爪单独下电再上电（平板或脚本）没有问题**，实测状态回显和命令响应全程正常。
- **唯一会让夹爪通信失败的操作是重启 mc_core**（`kill -9` 后 CANopen 从站僵死，总线全静默）。恢复只有一条路：
  **整机断电重启**，然后 `check_gripper_init.sh` 看到 OK 再用。复位 can0 / 重载 mttcan 驱动 / 发 NMT 复位帧
  都救不回来。
- 夹爪行程实际 ~0 ~ 0.097 m；命令超过会被物理截断，状态话题 `/gripper_states` 里读到的就是真实开度。


| 项目 | 状态 |
|---|---|
| 配准算法（移植 vs 原实现） | 笔记本上 15 个历史场景逐位一致 |
| 位姿 / 轨迹 / 配置 / 矩阵读写 | 笔记本上通过 |
| SAM3 封装 | 笔记本 136 ms，机器人 Thor 上 259 ms / 帧（1920×1200），检出结果一致 |
| 控制权申请与释放、状态读取、SDK 观测与 ROS 一致 | 机器人上通过（臂未上电时测的） |
| 机器人环境（torch 2.10 / open3d / SAM3 / pyorbbecsdk） | `tools/selftest.py` 5/5 通过 |
| 机械臂运动（move 相对/关节/绝对）、夹爪开合 | 机器人上通过（2026-12-28 实测） |
| teach-record 读取链路 | 通过（2026-12-28 用占位任务验证过"读位姿 → 算 T_correction → 存盘"，该任务已删除） |
| 示例图分割（exemplar） | 笔记本上与 `test_sam3_boxprompt.py` 逐像素一致（安全笔 4 张目标图）；机器人 Thor 上通过，稳态 ~0.25–0.29 s / 次，与文本提示同速 |
| SAM3 常驻服务（serve） | 机器人上通过：结果与进程内加载逐像素一致，拿分割器 15.7 s → 0 s；服务没起 / 加载中都能自动退回 |
| Orbbec 网口相机（Gemini 335Le，`172.16.1.10`） | 机器人上出图通过（2026-12-29）：RGB / 深度 / 点云对齐；`template` / `teach` / `run` 全流程还没用这台相机跑过 |

自检：机器人上 `python3 tools/selftest.py`（不产生运动）、`bash run.sh tests/test_exemplar.py`（示例图分割）、
`bash run.sh tests/test_seg_server.py`（分割服务的协议，不加载模型）；
笔记本上 `PYTHONPATH=.:/home/jzai/code/manip_ws <带 open3d 的 python> tests/test_offline.py`。