"""Measure a new HOME or test standing directly at the HOME in an existing joint map."""

import argparse
import csv
import math
import signal
import statistics
import sys
from datetime import datetime
from pathlib import Path

if __package__:
    from . import newya_radxa_driver as driver
else:
    import newya_radxa_driver as driver

sensors = driver.sensors


def require_relaxed(bus, hw, ids):
    enabled = [sid for sid in ids if bus.read(sid, hw.REG_TORQUE_ENABLE, 1)[0]]
    if enabled:
        raise RuntimeError(f"以下舵机仍有力矩，请支撑机身并卸力后重试：{enabled}")


def capture_pose(bus, hw, ids):
    require_relaxed(bus, hw, ids)
    samples = [sensors.read_joints(bus, hw, ids)[0] for _ in range(5)]
    result = []
    for column in zip(*samples):
        start = column[0]
        offset = statistics.median(sensors.tick_delta(tick, start) for tick in column)
        tick = start + offset
        if all(0 <= value < 4096 for value in column):
            tick %= 4096
        result.append(tick)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joints", type=Path, default=Path("newya_joints_home.csv"))
    parser.add_argument("--test-stand", action="store_true",
                        help="Test standing at the HOME in --joints using the existing calibration")
    args = parser.parse_args()
    ids, old, directions = sensors.load_map(args.joints)
    if ids != driver.runtime.SERVO_IDS:
        raise ValueError("请核对这台机器人的关节与 ID 对应关系")
    if args.test_stand:
        print(f"采用已有标定 {args.joints}。各 ID 的目标如下：")
        for sid, degrees, tick in zip(ids, map(math.degrees, driver.runtime.HOME), old):
            print(f"id={sid} model_home_deg={degrees:+.4f} target_ticks={tick}")
        print("吊架承重、双脚悬空，机身静止，手离开关节。lower_feet 时让双脚贴地，"
              "partial_load 时逐步给双脚承重。feet_only 持续 5 秒，take_weight_back 时吊架接回重量。")
        if input("准备好了请输入 STAND 并回车上力矩：").strip() != "STAND":
            return
        for name in ("SIGHUP", "SIGTERM"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), driver.interrupt_hold)
        phases = (4, 4, 4, 5, 4)
        with driver.open_driver({"joints": args.joints}) as robot:
            driver.hold_test(robot, sum(phases), arm=True, stand_map=(ids, old, directions),
                             align_home=True, stand_phase_seconds=phases, test_feet_only=True)
        return
    with driver.open_servo_bus({}) as (bus, hw):
        require_relaxed(bus, hw, ids)
        print("已确认十颗舵机卸力。用支架承托机身，双腿都按训练 HOME 摆位。")
        print("机身摆正，两脚朝前。侧面看每条腿的膝轴和踝轴上下对齐，膝轴在髋俯仰轴后方约 36 mm。")
        input("第一次摆好后保持姿势，按回车采样：")
        first = capture_pose(bus, hw, ids)
        input("保持支撑，轻轻移开两腿再独立摆回 HOME。第二次摆好后按回车：")
        second = capture_pose(bus, hw, ids)
        limits, _ = sensors.read_register_sync(bus, hw, ids, hw.REG_MIN_LIMIT, 4)

    print("id  joint             old_ticks  first  second  重摆差(度)  相对旧HOME(度)")
    rows = []
    outside = []
    for name, sid, sign, previous, a, b, raw in zip(
        driver.runtime.JOINT_NAMES, ids, directions, old, first, second, limits
    ):
        repeat = math.degrees(sign * sensors.tick_delta(b, a) * hw.RAD_PER_COUNT)
        change = math.degrees(sign * sensors.tick_delta(b, previous) * hw.RAD_PER_COUNT)
        print(f"{sid:2}  {name:16}  {previous:8}  {a:5}  {b:6}  {repeat:+9.2f}  {change:+14.2f}")
        if not hw.u16(raw[:2]) <= b <= hw.u16(raw[2:]):
            outside.append(sid)
        rows.append((name, sid, sign, b))
    if outside:
        raise ValueError(f"第二次姿势超出寄存器限位，未生成候选表。请核对 ID {outside}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    candidate = args.joints.with_name(f"{args.joints.stem}_candidate_{stamp}.csv")
    with candidate.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("joint", "id", "direction", "home_ticks"))
        writer.writerows(rows)
    print(f"候选 HOME 已另存为 {candidate}，采用第二次完整摆位。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        sys.exit(f"ERROR: {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
