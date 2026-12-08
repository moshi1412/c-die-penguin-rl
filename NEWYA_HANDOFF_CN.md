# Newya 十舵机企鹅交接

这台样机已完成支撑站立，旧策略有一次发满 100/100 帧、退出后确认卸力的两秒试走。实机仍观察到转向、晃动或倾倒，稳定闭环行走尚待验证。接手顺序是核对 HOME、只读采样、静态站姿，最后才是带吊带的策略试走。

## 文件和模型

| 用途 | 入口或文件 |
|---|---|
| 主机离线推理、45 维输入和 10 维输出 | `scripts/newya_runtime.py` |
| 只读编码器、IMU、同步读以及策略影子推理 | `scripts/newya_radxa_readonly.py` |
| 总线、上力矩、保持和试走控制 | `scripts/newya_radxa_driver.py`；底层依赖 `radxa_10servo_patch/hard_walk.py`、`hard/tuning.py` 和 `sim_gait/pose_teach.py`（后两项也在该补丁目录下） |
| 静止 IMU、当前 HOME 承重测试 | `scripts/newya_imu_upright.py`、`scripts/newya_home_check.py --test-stand` |
| 原版策略试走 | `scripts/newya_straight_trial.py` 校验选定 ONNX 的 SHA-256、CSV 的 ID/方向/HOME，再检查总线 |
| ONNX | `model300` 为 `artifacts/periodic_walk/microduck_v8_walk_model300.onnx` |
| 无硬件回归 | `tests/test_newya_runtime.py`、`test_newya_radxa_readonly.py`、`test_newya_radxa_driver.py`（均在 tests 下） |
| 实机核对尺寸和模型假设 | [实机核对表](model_check/实机核对表.md) · [三个视角的尺寸图](model_check/stance_dimensions.png) |

关节按左腿 10–14、右腿 20–24 排列，每条腿依次为髋 yaw、髋 roll、髋 pitch、膝、踝。当前 HOME 为 `2231,1977,1714,2069,1968 | 2010,2090,2087,2040,1596` ticks，direction 都是 +1。旧表在 `calibration/archive/`。板上继续用已有的 `~/newya-first-walk/newya_joints_home.csv`。测试若报告标定不符，先比较实机文件和上面十个值。模型零角是否与当前站姿几何一致，须用独立机械参照核实。

## 电脑联网时准备

交接分支推送以后，队友在 PowerShell 执行下列命令。在 PR 合入后，可直接克隆默认分支 master。若已收到准备好的同名板端压缩包，可直接使用该包。

```powershell
git clone --branch handoff/newya-radxa-tests https://github.com/moshi1412/c-die-penguin-rl.git
cd c-die-penguin-rl
git archive --format=tar.gz --output=../newya-board-handoff.tar.gz HEAD -- scripts radxa_10servo_patch tests artifacts/periodic_walk/microduck_v8_walk_model300.onnx
```

电脑有 Python 和 NumPy、ONNX Runtime 时，可以在仓库根目录离线自检。独立新环境先执行 `python -m pip install numpy onnxruntime`。这些命令不接硬件。

```powershell
python -m unittest discover -s tests -p "test_newya*.py"
python scripts/newya_runtime.py --self-test --onnx artifacts/periodic_walk/microduck_v8_walk_model300.onnx
```

## 手动上传到 Radxa

电脑连到 RadxaAP 后，在上述仓库目录的 PowerShell 执行。此时无需连接 GitHub。

```powershell
scp ../newya-board-handoff.tar.gz radxa@10.42.0.1:~/
ssh radxa@10.42.0.1
```

下面都在这个 SSH 窗口执行。每次解压使用新目录，复用板上已通过离线自检的 Python 环境、标定和 IMU 配置。板端压缩包不含根目录标定。

```bash
cd ~/newya-first-walk
export BOARD_ROOT="$PWD"
export PY="$BOARD_ROOT/.venv-newya/bin/python"
export JOINTS="$BOARD_ROOT/newya_joints_home.csv"
test -x "$PY" && test -r "$JOINTS" || { echo '请先核对既有环境与标定路径'; return 1 2>/dev/null || exit 1; }
RUN=$(mktemp -d "$BOARD_ROOT/handoff.XXXXXX")
tar -xzf ~/newya-board-handoff.tar.gz -C "$RUN"
cd "$RUN"
pwd
mkdir -p "$BOARD_ROOT/trial_logs"
set -o pipefail
"$PY" scripts/newya_runtime.py --self-test
```

## 板上只读测试

停止正在占用串口的旧试走进程。若 robotd 正在运行，先让机身得到支撑再停止服务。置于吊架、双脚悬空、全舵机已卸力后做总线检查。主控串口为 /dev/tty-servo，通常指向 ttyACM0；IMU 为 /dev/i2c-4、0x6b。安装方向取板上的 /etc/robot/scs.json。

```bash
if systemctl is-active --quiet robotd; then sudo systemctl stop robotd; fi
ls -l /dev/tty-servo /dev/i2c-4
sudo "$PY" scripts/newya_straight_trial.py --policy model300 --joints "$JOINTS" --check-only
sudo "$PY" scripts/newya_radxa_readonly.py probe --joints "$JOINTS" --sync-read --imu-bus /dev/i2c-4 --seconds 30
sudo "$PY" scripts/newya_imu_upright.py
```

看总线 100 帧是否完整，30 秒的 50 Hz 读数目标为 1500 帧。IMU 程序会在当前 SSH 窗口提示按回车；用独立竖直参照固定机身。之前两次目测竖直的前后角相差 7°，还不能据此填写固定偏差。

## 当前 HOME 站立和试走（会上力矩）

吊架托住机身、双脚悬空、关节范围内无人手，并能现场切断舵机电源。先单独执行站立命令。程序在本窗口要求输入 **STAND**（五个字母）并回车，再按 lower_feet、partial_load、feet_only、take_weight_back 的提示移交重量。保存 feet_only 阶段的前倾、侧倾、加速度、关节误差。当前站姿的前倾读数通常约 −10° 至 −11.5°。

```bash
sudo "$PY" -u scripts/newya_home_check.py --test-stand --joints "$JOINTS" 2>&1 | tee "$BOARD_ROOT/trial_logs/stand_$(date +%Y%m%d_%H%M%S).log"
```

重新吊挂准备好后，一次只运行一条试走命令。程序会自行上力矩对齐 HOME；等 **walk_ready** 且脚底站稳，在运行它的 SSH 窗口按一次回车开始走。看到 **take_weight_back** 时吊架接回重量。第一条记起步 0.5 秒逐帧目标和编码器；第二条记录同一模型的两秒试走。管道只接输出，键盘输入仍来自交互式终端。

```bash
sudo "$PY" -u scripts/newya_straight_trial.py --policy model300 --joints "$JOINTS" --trace-start 2>&1 | tee "$BOARD_ROOT/trial_logs/model300_start_$(date +%Y%m%d_%H%M%S).log"
```

```bash
sudo "$PY" -u scripts/newya_straight_trial.py --policy model300 --joints "$JOINTS" --seconds 2 2>&1 | tee "$BOARD_ROOT/trial_logs/model300_$(date +%Y%m%d_%H%M%S).log"
```

对比 walk_frames_sent、deadline_overruns、关节回读、电压、保护退出原因和 torque_off；同时记首次迈脚方向以及人或吊架何时介入。USB 断开后，程序可能无法经失效串口卸力；先托住机身，必要时现场切舵机电源。核查可用 `sudo journalctl -k -b --no-pager | grep -Ei 'USB disconnect|ttyACM|usb_submit_urb'`。接入点断网时日志可留在板上，电脑重新连 RadxaAP 后用 scp 取回。

## WSL 仿真复现

随交接资料另有 `newya-sim-handoff.zip`，含 10 关节训练源码、网格、锁定依赖、model300 和对应的评估工具。也可使用原 Windows 完整工程。在 Ubuntu 22.04 / CUDA 工作站进入解压后包含 pyproject.toml 的目录，联网安装依赖；已有工程可复用原环境。

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.cache/newya-bundle-venv"
uv sync --frozen --python 3.12
export MUJOCO_GL=egl
uv run --frozen python scripts/evaluate_newya_policy.py --onnx artifacts/periodic_walk/microduck_v8_walk_model300.onnx --output-dir artifacts/handoff_eval --steps 100 --speed 0.10 --device cuda:0 --camera-azimuth 180 --camera-elevation -5 --camera-distance 0.72
uv run --frozen python scripts/inspect_newya_stance.py
```

两秒 model300 评估的输出位于 artifacts/handoff_eval/rl-video-step-0.mp4 和 metrics.json，采用原评估起姿。
