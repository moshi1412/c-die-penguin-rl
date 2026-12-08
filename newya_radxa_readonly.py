"""Identify Newya joints and run its ONNX against live Radxa sensors."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import select
import statistics
import sys
import time
from contextlib import closing
from pathlib import Path

if __package__:
    from . import newya_runtime as runtime
else:
    import newya_runtime as runtime

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "radxa_10servo_patch"
ID_SCAN_ORDER = tuple(sorted(runtime.SERVO_IDS))
INST_SYNC_READ = 0x82


class SyncReadTimeout(TimeoutError):
    def __init__(self, missing, received, bad_checksum, started_at):
        self.started_at = started_at
        self.missing = tuple(missing)
        self.received = tuple(received)
        self.bad_checksum = bad_checksum
        super().__init__(f"sync read missing={list(missing)} received={list(received)} "
                         f"bad_checksum={bad_checksum}")


def tick_delta(current: int, previous: int) -> int:
    delta = current - previous
    if 0 <= current < 4096 and 0 <= previous < 4096:
        return (delta + 2048) % 4096 - 2048
    return delta


def read_joints(bus, hw, ids):
    ticks, timestamps = [], []
    for sid in ids:
        start = time.monotonic()
        packet = hw.instruction(sid, hw.INST_READ, hw.REG_PRESENT_POSITION, b"\x02")
        data = bus.request(packet, sid, 2, retries=0)
        timestamps.append((start + time.monotonic()) / 2)
        ticks.append(hw.decode_position(hw.u16(data)))
    return ticks, timestamps


def read_register_sync(bus, hw, ids, address, width):
    # FeeTech sends one status packet per ID in the request order.
    packet = hw.instruction(hw.BROADCAST_ID, INST_SYNC_READ, address, bytes([width, *ids]))
    first_id, *remaining_ids = ids
    start = time.monotonic()
    deadline = start + bus.timeout
    replies = [bus.request(packet, first_id, width, retries=0)]
    for sid in remaining_ids:
        replies.append(bus.receive(sid, width, timeout=max(0.0, deadline - time.monotonic())))
    stamp = (start + time.monotonic()) / 2
    return replies, stamp


def read_joints_sync(bus, hw, ids):
    replies, stamp = read_register_sync(bus, hw, ids, hw.REG_PRESENT_POSITION, 2)
    ticks = [hw.decode_position(hw.u16(reply)) for reply in replies]
    return ticks, [stamp] * len(ids)


def collect_servo_packets(rx, hw, pending, width, replies):
    """Decode available packets without discarding replies from other requested IDs."""
    bad_checksum = 0
    while len(rx) >= 4:
        header = rx.find(b"\xff\xff")
        if header < 0:
            del rx[:-1]
            break
        if header:
            del rx[:header]
        if len(rx) < 4:
            break
        sid, length = rx[2:4]
        if sid not in pending or length != width + 2:
            del rx[0]
            continue
        end = width + 6
        if len(rx) < end:
            break
        if hw.checksum(rx[2:end - 1]) != rx[end - 1]:
            bad_checksum += 1
            del rx[0]
            continue
        status = rx[4]
        if status:
            raise RuntimeError(f"servo {sid} returned status 0x{status:02x}")
        replies[sid] = bytes(rx[5:end - 1])
        del rx[:end]
        pending.remove(sid)
    return bad_checksum


def read_joint_telemetry(bus, hw, ids, timeout, *, request_ids=None):
    """Read position and voltage from the same bounded synchronization request."""
    order = ids if request_ids is None else request_ids
    address = hw.REG_PRESENT_POSITION
    width = hw.REG_VOLTAGE - address + 1
    packet = hw.instruction(hw.BROADCAST_ID, INST_SYNC_READ, address, bytes([width, *order]))
    bus.rx.clear()
    bus.termios.tcflush(bus.fd, bus.termios.TCIFLUSH)
    start = time.monotonic()
    deadline = start + timeout
    bus.send(packet)
    replies = {}
    pending = set(ids)
    bad_checksum = 0
    while pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SyncReadTimeout(sorted(pending), tuple(replies), bad_checksum, start)
        readable, _, _ = select.select([bus.fd], [], [], remaining)
        if readable:
            bus.rx.extend(os.read(bus.fd, 512))
            if time.monotonic() > deadline:
                raise SyncReadTimeout(sorted(pending), tuple(replies), bad_checksum, start)
            bad_checksum += collect_servo_packets(bus.rx, hw, pending, width, replies)
    stamp = (start + time.monotonic()) / 2
    ticks = [hw.decode_position(hw.u16(replies[sid][:2])) for sid in ids]
    volts = [replies[sid][-1] / 10 for sid in ids]
    return ticks, [stamp] * len(ids), volts, tuple(replies)


def inspect_late_replies(bus, hw, timeout):
    """Sample the expired transaction once, before any further servo request or flush."""
    try:
        bus.rx.extend(os.read(bus.fd, 512))  # ScsBus opens the descriptor with O_NONBLOCK.
    except BlockingIOError:
        pass
    elapsed_ms = (time.monotonic() - timeout.started_at) * 1000
    pending = set(timeout.missing)
    replies = {}
    width = hw.REG_VOLTAGE - hw.REG_PRESENT_POSITION + 1
    bad = collect_servo_packets(bus.rx, hw, pending, width, replies)
    return (f"late_ids={list(replies)} still_missing={sorted(pending)} "
            f"checked_at_ms={elapsed_ms:.2f} late_bad_checksum={bad}")


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def joint_state(ticks, timestamps, previous, home_ticks, direction, radians_per_tick):
    old_ticks, old_timestamps = previous
    intervals = [stamp - old_stamp for stamp, old_stamp in zip(timestamps, old_timestamps)]
    if any(interval <= 0 for interval in intervals):
        raise RuntimeError("Joint velocity needs two distinct, ordered sample times")
    position = [
        float(home) + sign * tick_delta(tick, reference) * radians_per_tick
        for home, sign, tick, reference in zip(runtime.HOME, direction, ticks, home_ticks)
    ]
    velocity = [
        sign * tick_delta(tick, old_tick) * radians_per_tick / interval
        for sign, tick, old_tick, interval in zip(direction, ticks, old_ticks, intervals)
    ]
    return position, velocity


def load_map(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    by_name = {row["joint"]: row for row in rows}
    if len(rows) != 10 or set(by_name) != set(runtime.JOINT_NAMES):
        raise ValueError("Joint map must contain each of the 10 Newya joint names once")
    ordered = [by_name[name] for name in runtime.JOINT_NAMES]
    ids = tuple(int(row["id"]) for row in ordered)
    if set(ids) != set(ID_SCAN_ORDER) or len(set(ids)) != len(ids):
        raise ValueError(f"Joint map must contain each physical ID once: {ID_SCAN_ORDER}")
    directions = tuple(int(row["direction"]) for row in ordered)
    if any(sign not in (-1, 1) for sign in directions):
        raise ValueError("Each direction must be 1 or -1")
    home_ticks = tuple(int(row["home_ticks"]) for row in ordered)
    if any(abs(tick) > 32767 for tick in home_ticks):
        raise ValueError("HOME ticks must be within the signed servo position range")
    return ids, home_ticks, directions


def capture(args, bus, hw):
    samples = [read_joints(bus, hw, ID_SCAN_ORDER)[0] for _ in range(5)]
    ticks = {
        str(sid): statistics.median(column)
        for sid, column in zip(ID_SCAN_ORDER, zip(*samples))
    }
    baseline = (
        json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None
    )
    print("id   ticks   delta_ticks  delta_deg" if baseline else "id   ticks")
    for sid, tick in ticks.items():
        if baseline:
            delta = tick_delta(tick, int(baseline[sid]))
            print(f"{sid:>2} {tick:>7} {delta:>11} {math.degrees(delta * hw.RAD_PER_COUNT):>10.2f}")
        else:
            print(f"{sid:>2} {tick:>7}")
    if args.save:
        args.save.write_text(json.dumps(ticks, indent=2) + "\n", encoding="utf-8")


def read_imu_sample(imu):
    stamp = time.monotonic()
    gyro, accel, status, magnitude = imu._raw()
    return stamp, gyro, accel, status & 0x03 == 0x03, magnitude


def read_imu(imu):
    stamp, gyro, accel, ready, magnitude = read_imu_sample(imu)
    if not 600 <= magnitude <= 1400:
        raise RuntimeError(f"IMU acceleration outside 600..1400 mg: {magnitude:.0f} mg")
    return stamp, gyro, accel, ready


def calibrate_gyro(imu):
    print("Keep the trunk still for IMU gyro bias measurement (2 seconds).", flush=True)
    biases = []
    for _ in range(100):
        _, gyro, _, ready = read_imu(imu)
        if ready:
            biases.append(gyro)
        time.sleep(runtime.PERIOD_S)
    if len(biases) < 50:
        raise RuntimeError(f"Only {len(biases)} fresh samples during IMU bias measurement")
    return [statistics.fmean(axis) for axis in zip(*biases)]


def trunk_imu(tune, mount, gyro, accel, bias, *, use_accel=True):
    gravity = tune.projected_gravity(tune.rotate_quaternion(mount, tuple(accel))) if use_accel else None
    angular_velocity = tune.rotate_quaternion(
        mount, tuple(math.radians(value - offset) for value, offset in zip(gyro, bias))
    )
    return angular_velocity, gravity


def probe(args, bus, hw, tune, joint_map, policy, twist, mount):
    ids, home_ticks, direction = joint_map
    read_positions = read_joints_sync if args.sync_read else read_joints
    period = runtime.PERIOD_S
    expected_frames = math.ceil(args.seconds / period)
    with closing(tune.Lsm6dsv16x(args.imu_bus, args.imu_address, tune.TUNING_DEFAULTS)) as imu:
        bias = calibrate_gyro(imu)
        previous = read_positions(bus, hw, ids)
        last_action = [0.0] * 10
        durations, ages = [], []
        imu_durations, joint_durations, inference_durations = [], [], []
        peak_velocity = [0.0] * 10
        peak_gyro = [0.0] * 3
        imu_skips = stale_skips = missed_frames = 0
        last_report = None
        scheduled = time.monotonic() + period
        frame = 0
        while frame < expected_frames:
            time.sleep(max(0.0, scheduled - time.monotonic()))
            start = time.monotonic()
            stamp, gyro, accel, ready = read_imu(imu)
            imu_done = time.monotonic()
            current = read_positions(bus, hw, ids)
            joints_done = time.monotonic()
            imu_durations.append(1000 * (imu_done - start))
            joint_durations.append(1000 * (joints_done - imu_done))
            position, velocity = joint_state(
                *current, previous, home_ticks, direction, hw.RAD_PER_COUNT
            )
            previous = current
            gyro, gravity = trunk_imu(tune, mount, gyro, accel, bias)
            action = None
            if not ready:
                imu_skips += 1
            elif time.monotonic() - stamp >= 2 * period:
                stale_skips += 1
            else:
                inference_start = time.monotonic()
                action = policy.action(runtime.observation(
                    gyro, gravity, position, velocity, last_action, twist
                ))
            finished = time.monotonic()
            if action is not None:
                inference_durations.append(1000 * (finished - inference_start))
                if finished - stamp >= 2 * period:
                    stale_skips += 1
                else:
                    last_action = action
                    last_report = gyro, gravity, position, velocity, runtime.HOME + action
                    peak_velocity = [max(old, new, key=abs) for old, new in zip(peak_velocity, velocity)]
                    peak_gyro = [max(old, new, key=abs) for old, new in zip(peak_gyro, gyro)]
            durations.append(1000 * (finished - start))
            ages.append(1000 * (finished - stamp))
            steps = max(1, math.ceil((finished - scheduled) / period))
            missed_frames += min(steps - 1, expected_frames - frame - 1)
            frame += steps
            scheduled += period * steps

    print(
        f"frames={len(durations)}/{expected_frames} missed={missed_frames} "
        f"imu_not_ready={imu_skips} stale={stale_skips} "
        f"work_ms_p95={p95(durations):.2f} work_ms_max={max(durations):.2f} "
        f"sample_age_ms_max={max(ages):.2f}"
    )
    read_mode = "sync" if args.sync_read else "individual"
    print(
        f"joint_read={read_mode} joints_ms_p95={p95(joint_durations):.2f} "
        f"imu_ms_p95={p95(imu_durations):.2f}"
    )
    if inference_durations:
        print(f"onnx_ms_p95={p95(inference_durations):.2f}")
    if last_report is None:
        raise RuntimeError("No fresh IMU + joint samples reached ONNX")
    gyro, gravity, position, velocity, targets = last_report
    print(f"gyro_rad_s={tuple(round(x, 3) for x in gyro)}")
    print(f"peak_gyro_rad_s={tuple(round(x, 3) for x in peak_gyro)}")
    print(f"gravity_trunk={tuple(round(x, 3) for x in gravity)}")
    print("joint                id    q_deg  dq_rad_s  peak_dq_rad_s  raw_target_deg")
    for name, sid, q, dq, peak, target in zip(
        runtime.JOINT_NAMES, ids, position, velocity, peak_velocity, targets
    ):
        print(
            f"{name:<20} {sid:>2}  {math.degrees(q):>7.2f} {dq:>9.3f}"
            f" {peak:>14.3f} {math.degrees(target):>15.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scs", type=Path, default=Path("/etc/robot/scs.json"))
    parser.add_argument("--port")
    parser.add_argument("--baud", type=int, choices=(115200, 1000000))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("template", help="Print a joint map CSV with the Newya servo IDs")
    captures = commands.add_parser("capture", help="Read raw positions with torque disabled")
    captures.add_argument("--save", type=Path)
    captures.add_argument("--compare", type=Path)
    probes = commands.add_parser("probe", help="Read sensors and run ONNX without sending goals")
    probes.add_argument("--joints", type=Path, required=True)
    probes.add_argument("--onnx", type=Path, default=runtime.DEFAULT_ONNX)
    probes.add_argument("--seconds", type=float, default=10)
    probes.add_argument("--twist", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    probes.add_argument("--imu-bus", required=True)
    probes.add_argument("--imu-address", type=lambda value: int(value, 0), default=0x6B)
    probes.add_argument(
        "--sync-read", action="store_true", help="Read all 10 servos in one FeeTech request"
    )
    imu_options = probes.add_mutually_exclusive_group()
    imu_options.add_argument("--imu-mount", nargs=4, type=float, metavar=("W", "X", "Y", "Z"))
    imu_options.add_argument("--imu-aligned", action="store_true")
    args = parser.parse_args()
    if args.command == "template":
        print("joint,id,direction,home_ticks")
        for name, sid in zip(runtime.JOINT_NAMES, runtime.SERVO_IDS):
            print(f"{name},{sid},,")
        return

    sys.path.insert(0, str(PATCH))
    import hard_walk as hw
    from sim_gait.pose_teach import robotd_active

    if robotd_active():
        raise RuntimeError("Stop robotd before opening the servo port")
    baud = args.baud
    if baud is None:
        baud = int(json.loads(args.scs.read_text(encoding="utf-8")).get("baud_rate", 1000000))
    if args.command == "probe":
        from hard import tuning as tune

        joint_map = load_map(args.joints)
        twist = runtime.vector(args.twist, 3, "twist")
        if any(abs(x) > limit for x, limit in zip(twist, (0.400001, 0.300001, 1.0))):
            raise ValueError("Twist must be within Newya training ranges")
        if not math.isfinite(args.seconds) or args.seconds < runtime.PERIOD_S:
            raise ValueError("Use a finite --seconds value of at least 0.02")
        if args.imu_aligned:
            mount = [1.0, 0.0, 0.0, 0.0]
        else:
            mount = args.imu_mount or tune.load_imu_mount_from_scs(args.scs)
            if mount is None:
                raise ValueError("Provide --imu-mount W X Y Z or confirm axes with --imu-aligned")
        mount = tune.normalize_quaternion(mount)
        policy = runtime.NewyaPolicy(args.onnx)

    with closing(hw.ScsBus(hw.find_port(args.port), baud)) as bus:
        enabled = [sid for sid in ID_SCAN_ORDER if bus.read(sid, hw.REG_TORQUE_ENABLE, 1)[0]]
        if enabled:
            raise RuntimeError(f"Torque still enabled on IDs {enabled}; support robot and relax first")
        if args.command == "capture":
            capture(args, bus, hw)
        else:
            print(f"servo_port={bus.port} baud={baud}", flush=True)
            probe(args, bus, hw, tune, joint_map, policy, twist, mount)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(f"ERROR: {exc}")
