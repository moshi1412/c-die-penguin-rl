"""Measure the supported trunk's static tilt with the walking IMU conventions."""

import argparse
import sys
import time
from contextlib import closing
from statistics import fmean

if __package__:
    from .newya_radxa_driver import sensors, stance_angles
else:
    from newya_radxa_driver import sensors, stance_angles


def report(samples, tune, mount):
    magnitudes = [mg for _, mg in samples]
    print(f"samples={len(samples)} accel_mean_mg={fmean(magnitudes):.0f} "
          f"accel_min_mg={min(magnitudes):.0f} accel_max_mg={max(magnitudes):.0f}")
    mean_sensor = tuple(fmean(axis) for axis in zip(*(axes for axes, _ in samples)))
    trunk = tune.rotate_quaternion(mount, mean_sensor)
    print("accel_trunk_mg (x,y,z) =", tuple(round(1000 * value) for value in trunk))
    print("stance", stance_angles(tune.projected_gravity(trunk)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imu-bus", default="/dev/i2c-4")
    parser.add_argument("--imu-address", type=lambda value: int(value, 0), default=0x6B)
    args = parser.parse_args()
    sys.path.insert(0, str(sensors.PATCH))
    from hard import tuning as tune

    mount = tune.load_imu_mount_from_scs("/etc/robot/scs.json")
    if mount is None:
        raise ValueError("在 /etc/robot/scs.json 中未找到步态程序使用的 imu_mount")
    mount = tune.normalize_quaternion(mount)
    with closing(tune.Lsm6dsv16x(args.imu_bus, args.imu_address, tune.TUNING_DEFAULTS)) as imu:
        input("请托稳机身，对准竖直参考，按回车后保持静止 4 秒：")
        time.sleep(1)  # Allow the trunk to settle after the keypress.
        samples = []
        end = time.monotonic() + 3
        while time.monotonic() < end:
            _, _, accel, ready, magnitude = sensors.read_imu_sample(imu)
            if ready:
                samples.append((accel, magnitude))
            time.sleep(sensors.runtime.PERIOD_S)
    if not samples:
        raise RuntimeError("3 秒内没有收到新的 IMU 样本")
    report(samples, tune, mount)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        sys.exit(f"ERROR: {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
