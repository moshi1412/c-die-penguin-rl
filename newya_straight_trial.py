"""Test the original model300 policy from the calibrated Radxa HOME."""

import argparse
import hashlib
import sys
from pathlib import Path

if __package__:
    from . import newya_radxa_driver as driver
else:
    import newya_radxa_driver as driver


MODELS = {
    "model300": (Path("artifacts/periodic_walk/microduck_v8_walk_model300.onnx"),
                 "24bb7ca3adc4706cd162ea139ba9abef4e371ec7455782f121236e373b16d2a7"),
}
HOME_TICKS = (2231, 1977, 1714, 2069, 1968, 2010, 2090, 2087, 2040, 1596)


def main(argv=None):
    here = Path(__file__).resolve().parent
    project = here.parent
    parser = argparse.ArgumentParser(description="Newya 十舵机策略吊带试走")
    parser.add_argument("--policy", choices=MODELS, default="model300",
                        help="model300 为本次交接的原版步行策略")
    parser.add_argument("--joints", type=Path, default=project / "newya_joints_home.csv",
                        help="板上当前使用的 HOME CSV 路径")
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--seconds", type=int, choices=(1, 2, 3, 4), default=2,
                        help="按回车后试走的秒数，默认 2 秒")
    length.add_argument("--trace-start", action="store_true",
                        help="采集起步前后 25 帧策略指令对应的姿态和关节反馈")
    parser.add_argument("--check-only", action="store_true",
                        help="只检查模型、标定和舵机总线")
    args = parser.parse_args(argv)
    if not args.check_only and not sys.stdin.isatty():
        parser.error("请在交互式 SSH 终端运行，试走时需要在该窗口按回车。")

    relative_path, expected_hash = MODELS[args.policy]
    model = here / relative_path.name
    if not model.is_file():
        model = project / relative_path
    if hashlib.sha256(model.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("模型校验失败，请重新解压本次试走包。")
    if not args.joints.is_file():
        raise ValueError(f"找不到 {args.joints}，请用 --joints 指定上次试走使用的 CSV。")
    ids, home, directions = driver.sensors.load_map(args.joints)
    if ids != driver.runtime.SERVO_IDS or home != HOME_TICKS or directions != (1,) * 10:
        raise ValueError(f"{args.joints} 的 ID、HOME 或方向与本轮训练记录不符。"
                         f"实读 ids={ids} HOME={home} direction={directions}。请核对现用 CSV 路径。")
    policy = driver.runtime.NewyaPolicy(model)
    policy.action(driver.runtime.observation(
        (0, 0, 0), (-0.18224, 0, -0.98325), driver.runtime.HOME,
        [0] * 10, [0] * 10, driver.BENCH_TWIST,
    ))
    print(f"模型 {args.policy} 自检通过，标定 {args.joints.resolve()}，HOME={home}", flush=True)
    print("请保持机身静止、吊架承重、双脚悬空。正在检查十颗舵机的卸力状态和同步读取。", flush=True)
    driver.main(["--watch-servo-bus", "--seconds", "2"])
    if args.check_only:
        return
    duration = 0.5 if args.trace_start else args.seconds
    print(f"总线检查通过。align_home 时保持悬空，lower_feet 时缓慢放下双脚。"
          f"看到 walk_ready 且脚底站稳后，在本窗口按一次回车试走 {duration} 秒。"
          "看到 take_weight_back 时用吊架接回重量。", flush=True)
    length_args = ["--trace-start"] if args.trace_start else ["--walk-seconds", str(args.seconds)]
    driver.main(["--joints", str(args.joints), "--onnx", str(model), "--supported-walk",
                 "--gentle-start", "--imu-trial", "--seconds", "30", *length_args, "--arm"])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"试走停止：{exc}")
