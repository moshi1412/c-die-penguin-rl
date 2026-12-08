# 企鹅实机试走程序 · 队内审阅版

[Newya 实机交接与运行命令](docs/NEWYA_HANDOFF_CN.md)

这台企鹅有 10 个飞特总线舵机。Radxa 每 20 ms 读关节和 IMU，用 ONNX 计算下一组关节目标。程序报告的“缺包”表示在本次同步读的 8 ms 窗口内，主机没有收到某些 ID 的有效回复。重复缺包会触发保护，程序关闭力矩。

## 从哪里看代码

- `scripts/newya_radxa_readonly.py` 中的 `read_joint_telemetry` 发起一次同步读取，`collect_servo_packets` 核对 ID 和校验和，`inspect_late_replies` 在下一次请求前补查迟到的有效回包。
- `scripts/newya_radxa_driver.py` 中的 `watch_servo_bus` 提供卸力状态下的总线监测。`SupportedWalk.targets` 限制相邻目标的角度变化，`hold_test` 负责起步、处理漏读和停机，并记录停机前的指令。`--right-first-sync-read` 切换回包请求顺序。
- `scripts/newya_runtime.py` 定义关节顺序、模型观测和 CPU ONNX 推理入口。
- `newya_joints_home.csv` 是这台样机当前试走使用的标定，左腿 10–14，右腿 20–24，右踝为 1596 ticks。接线对照当时使用的右踝拆装后参考值为 1630 ticks，旧表保存在 `calibration/archive/early_home_post_ankle_refit.csv`。其他样机需单独标定。

## 两次接线对照

两次都按左腿优先的顺序请求回复。控制板从 24 号接入时，首次缺包为物理链尾的左腿 12、13、14；补查到 16.84 ms 仍未收到它们的有效回复。改从 14 号接入后，首次缺包转为新链尾的右腿 21、22、23、24。以下两行摘自后一轮实机输出：

```text
walk_first_read_dropout frame=628 sync read missing=[21, 22, 23, 24] received=[10, 11, 12, 13, 14, 20] bad_checksum=1
walk_late_check frame=628 late_ids=[] still_missing=[21, 22, 23, 24] checked_at_ms=17.66 late_bad_checksum=0
```

故障位置随物理链尾换边。压降、接头和信号质量各自的影响仍待区分；两次试验之间右踝也重新标定过。一次超时里的校验失败计数无法定位到某颗舵机。其他试验还出现过 IMU 加速度异常、整帧超时，两者都有各自的保护分支。

## 在电脑上验证

在解压后的目录，用已安装 NumPy、ONNX Runtime 的 Python 环境运行。两条命令均可在没有机器人的情况下执行。

```sh
python -m unittest discover -s tests -p "test_newya*.py"
python scripts/newya_runtime.py --self-test
```

附带当前试走模型、HOME 参考图和驱动调用的底层源文件。实机依赖板上的串口、I²C、IMU 安装参数及 /etc/robot/scs.json。本包用于在独立目录审阅与测试。
