"""Radxa sensor and servo adapter with supported-robot bench tests."""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from bisect import bisect_left
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

if __package__:
    from . import newya_radxa_readonly as sensors
    from . import newya_runtime as runtime
else:
    import newya_radxa_readonly as sensors
    import newya_runtime as runtime


BENCH_TWIST = (0.10, 0.0, 0.0)
BENCH_TRAVEL_DEG = 3.0
BENCH_RATE_DEG_S = 10.0
STAND_STAGES = ("keep_support", "partial_load", "take_weight_back")
HOME_STAND_STAGES = ("align_home", "lower_feet", "partial_load", "take_weight_back")
FRAMES_PER_SECOND = round(1.0 / runtime.PERIOD_S)
WALK_ENTRY_S = 0.45
WALK_MAX_STEP_DEG = 4.0
MAX_TRUNK_TILT_DEG = 15
GENTLE_START_STEP_DEG = 2.0
GENTLE_START_S = 0.50
LONG_WALK_PHASES_S = (5, 5, 16, 4)
WALK_ACCEL_MIN_MG = 400
WALK_ACCEL_RECHECK_MIN_MG = 250
WALK_ACCEL_PARTIAL_RECOVERY_MG = 500
WALK_ACCEL_RECHECK_S = 0.012
WALK_ACCEL_MAX_MG = 2400
WALK_ACCEL_TRANSIENT_S = 0.08
TRIAL_ACCEL_MIN_MG = 0
TRIAL_ACCEL_MAX_MG = 4000
TRIAL_ACCEL_TRANSIENT_S = 0.16
TRIAL_TILT_DEG = 40
TRIAL_CYCLE_LIMIT_S = 0.036
WALK_SERVO_READ_S = 0.008


class JointReadTimeout(TimeoutError):
    """A synchronous joint sample did not arrive in full."""


class WalkGravity:
    """Propagate body-frame gravity through brief linear accelerations."""

    def __init__(self, stamp, gravity):
        self.stamp = stamp
        self.gravity = gravity
        self.transient_s = 0.0
        self.peak_mg = 0.0
        self.gyro_only_frames = 0
        self.last_mg = None

    def update(self, tune, stamp, gyro, accel_gravity, magnitude, *, transient_limit_s=WALK_ACCEL_TRANSIENT_S):
        elapsed = stamp - self.stamp
        if not 0 < elapsed <= 2.5 * runtime.PERIOD_S or not all(map(math.isfinite, gyro)):
            raise RuntimeError("Fresh gyro data required for walking gravity estimate")
        self.peak_mg = max(self.peak_mg, magnitude)
        if 600 <= magnitude <= 1400:
            self.transient_s = 0.0
        else:
            self.transient_s += elapsed
            if self.transient_s > transient_limit_s:
                raise RuntimeError(f"IMU acceleration stayed outside 600..1400 mg for "
                                   f"{1000 * self.transient_s:.0f} ms")

        # A world-fixed vector rotates oppositely to the trunk in body coordinates.
        rotation = tuple(-value * elapsed for value in gyro)
        angle = math.hypot(*rotation)
        predicted = self.gravity
        if angle > 0:
            factor = math.sin(angle / 2) / angle
            predicted = tune.rotate_quaternion(
                [math.cos(angle / 2), *(factor * value for value in rotation)], predicted,
            )
        if (accel_gravity is not None and 900 <= magnitude <= 1100
                and sum(p * a for p, a in zip(predicted, accel_gravity)) >= math.cos(math.radians(10))):
            correction = 1 - math.exp(-elapsed / 0.4)
            predicted = tune.normalize_vector(tuple(
                p + correction * (a - p) for p, a in zip(predicted, accel_gravity)
            ))
        else:
            self.gyro_only_frames += 1
        self.stamp = stamp
        self.gravity = predicted
        self.last_mg = magnitude
        return predicted


class RadxaDriver:
    def __init__(self, bus, hw, imu, tune, mount, bias, ids, limits, *, right_first_sync_read=False,
                 recheck_low_accel=False, imu_trial=False):
        self.bus = bus
        self.hw = hw
        self.imu = imu
        self.tune = tune
        self.mount = mount
        self.bias = bias
        self.ids = tuple(ids)
        self.walk_request_order = self.ids[5:] + self.ids[:5] if right_first_sync_read else self.ids
        self.limits = limits
        self.previous_joints = None
        self.sampled_at = None
        self.imu_reference = None
        self.walk_gravity = None
        self.recheck_low_accel = recheck_low_accel
        self.imu_trial = imu_trial
        self.trial_accel_samples = []
        self.accel_recheck_mg = ()
        self.accel_recovery_deadline = None
        self.walk_voltage_last = None
        self.walk_voltage_min = None
        self.walk_last_reply_order = None
        self.needs_stop = False
        self.armed = False

    def _check_ids(self, ids):
        if tuple(ids) != self.ids:
            raise ValueError("Servo IDs must match the calibrated policy order")

    def _read(self, address, width):
        return sensors.read_register_sync(self.bus, self.hw, self.ids, address, width)[0]

    def _write(self, address, values):
        if len(values) != len(self.ids):
            raise ValueError("Expected one register value per servo")
        packet = self.hw.sync_write(address, list(zip(self.ids, values)))
        self.bus.send(packet)

    def _verify_torque(self, enabled):
        values = self._read(self.hw.REG_TORQUE_ENABLE, 1)
        wrong_ids = [sid for sid, value in zip(self.ids, values) if value != bytes([enabled])]
        if wrong_ids:
            state = "on" if enabled else "off"
            raise RuntimeError(f"Torque {state} not confirmed on IDs {wrong_ids}")

    def _require_fresh_sample(self):
        if self.sampled_at is None or time.monotonic() - self.sampled_at >= 2 * runtime.PERIOD_S:
            raise RuntimeError("Servo write blocked by stale or missing sensor data")

    def _goal_values(self, positions):
        positions = runtime.vector(positions, len(self.ids), "servo positions")
        ticks = [round(float(position) / self.hw.RAD_PER_COUNT) for position in positions]
        for sid, tick, (low, high) in zip(self.ids, ticks, self.limits):
            if not low <= tick <= high:
                raise RuntimeError(f"Servo {sid} target {tick} outside register limits {low}..{high}")
        values = [self.hw.le16(self.hw.encode_position(tick)) for tick in ticks]
        return ticks, values

    def _recheck_accel(self, first_stamp, first_mg):
        deadline = first_stamp + WALK_ACCEL_RECHECK_S
        while time.monotonic() < deadline:
            # Poll status only. Reading the output registers consumes the ready flags.
            if self.imu._read(self.imu.STATUS, 1)[0] & 0x03 == 0x03:
                stamp, gyro, accel, ready, magnitude = sensors.read_imu_sample(self.imu)
                if ready and first_stamp < stamp <= deadline and time.monotonic() <= deadline:
                    self.accel_recheck_mg = (first_mg, magnitude)
                    if not WALK_ACCEL_PARTIAL_RECOVERY_MG <= magnitude <= 1400:
                        raise RuntimeError(f"IMU low acceleration recheck: {first_mg:.0f} -> {magnitude:.0f} mg; "
                                           f"expected at least {WALK_ACCEL_PARTIAL_RECOVERY_MG} and at most 1400 mg")
                    if magnitude < 600:
                        self.accel_recovery_deadline = first_stamp + 1.5 * runtime.PERIOD_S
                    gyro, gravity = sensors.trunk_imu(self.tune, self.mount, gyro, accel, self.bias)
                    return gyro, self.walk_gravity.update(self.tune, stamp, gyro, gravity, magnitude)
                break
            time.sleep(0.0005)
        raise RuntimeError(f"No fresh IMU confirmation within 12 ms after {first_mg:.0f} mg")

    def read_state(self, ids, *, dynamic_imu=False, walking_bus=False):
        self._check_ids(ids)
        recheck = False
        trial = self.imu_trial and dynamic_imu
        recovering = self.accel_recovery_deadline is not None
        if recovering and not (dynamic_imu and walking_bus):
            raise RuntimeError("Walking IMU confirmation interrupted")
        if dynamic_imu:
            imu_stamp, gyro, accel, ready, magnitude = sensors.read_imu_sample(self.imu)
            if not ready:
                raise RuntimeError("IMU data not ready")
            accel_min, accel_max = WALK_ACCEL_MIN_MG, WALK_ACCEL_MAX_MG
            if trial:
                if walking_bus:
                    self.trial_accel_samples.append((imu_stamp, magnitude))
                accel_min, accel_max = TRIAL_ACCEL_MIN_MG, TRIAL_ACCEL_MAX_MG
            if recovering:
                self.accel_recheck_mg += (magnitude,)
                if not (self.walk_gravity.stamp < imu_stamp <= self.accel_recovery_deadline
                        and time.monotonic() <= self.accel_recovery_deadline and 600 <= magnitude <= 1400):
                    raise RuntimeError(f"IMU low acceleration did not recover to 600..1400 mg "
                                       f"within 30 ms: {magnitude:.0f} mg")
            elif (self.recheck_low_accel and walking_bus and not self.accel_recheck_mg
                    and WALK_ACCEL_RECHECK_MIN_MG <= magnitude < WALK_ACCEL_MIN_MG
                    and self.walk_gravity is not None and self.walk_gravity.last_mg is not None
                    and 600 <= self.walk_gravity.last_mg <= 1400
                    and 0 < imu_stamp - self.walk_gravity.stamp <= 1.5 * runtime.PERIOD_S):
                recheck = True
            elif not accel_min <= magnitude <= accel_max:
                detail = ""
                if (self.recheck_low_accel and walking_bus and self.walk_gravity is not None
                        and self.walk_gravity.last_mg is not None):
                    previous = self.walk_gravity
                    detail = (f" (previous={previous.last_mg:.0f} mg, "
                              f"interval_ms={(imu_stamp - previous.stamp) * 1000:.1f}, "
                              f"recheck_used={bool(self.accel_recheck_mg)})")
                raise RuntimeError(f"IMU acceleration outside supported walking bounds: {magnitude:.0f} mg{detail}")
        else:
            imu_stamp, gyro, accel, ready = sensors.read_imu(self.imu)
            if not ready:
                raise RuntimeError("IMU data not ready")
        try:
            if walking_bus:
                ticks, stamps, volts, self.walk_last_reply_order = sensors.read_joint_telemetry(
                    self.bus, self.hw, ids, WALK_SERVO_READ_S, request_ids=self.walk_request_order,
                )
                self.walk_voltage_last = volts
                self.walk_voltage_min = (volts if self.walk_voltage_min is None else
                                         [min(old, new) for old, new in zip(self.walk_voltage_min, volts)])
            else:
                ticks, stamps = sensors.read_joints_sync(self.bus, self.hw, ids)
        except TimeoutError as exc:
            if recheck or recovering:
                raise RuntimeError(f"Servo feedback missing during IMU low acceleration recheck: {magnitude:.0f} mg") from exc
            raise JointReadTimeout(str(exc)) from exc
        stamp = stamps[0]
        scale = self.hw.RAD_PER_COUNT
        velocities = [0.0] * len(ids)
        if self.previous_joints is not None:
            previous_ticks, previous_stamp = self.previous_joints
            elapsed = stamp - previous_stamp
            if elapsed <= 0:
                raise RuntimeError("Servo timestamps are out of order")
            velocities = [
                scale * sensors.tick_delta(tick, old) / elapsed
                for tick, old in zip(ticks, previous_ticks)
            ]
        self.previous_joints = ticks, stamp
        self.sampled_at = min(imu_stamp, stamp)
        # A near-zero accelerometer vector cannot supply a vertical direction.
        use_accel = not trial or 900 <= magnitude <= 1100
        gyro, gravity = sensors.trunk_imu(self.tune, self.mount, gyro, accel, self.bias, use_accel=use_accel)
        if dynamic_imu:
            if self.walk_gravity is None:
                if self.imu_reference is None:
                    raise RuntimeError("An upright IMU reference is required before walking")
                self.walk_gravity = WalkGravity(*self.imu_reference)
            gravity = self.walk_gravity.update(self.tune, imu_stamp, gyro, gravity, magnitude,
                                               transient_limit_s=TRIAL_ACCEL_TRANSIENT_S if trial else WALK_ACCEL_TRANSIENT_S)
            if recovering:
                self.accel_recovery_deadline = None
            if recheck:
                if -gravity[2] < math.cos(math.radians(MAX_TRUNK_TILT_DEG)):
                    raise RuntimeError(f"Trunk tilt exceeded {MAX_TRUNK_TILT_DEG} deg at {magnitude:.0f} mg")
                gyro, gravity = self._recheck_accel(imu_stamp, magnitude)
        else:
            self.imu_reference = imu_stamp, gravity
            self.walk_gravity = None
        return {
            "servo_pos_rad": [tick * scale for tick in ticks],
            "servo_vel_rad_s": velocities,
            "gyro_trunk_rad_s": gyro,
            "accel_sensor_g": accel,
            "gravity_trunk": gravity,
            "hold_walk_goal": self.accel_recovery_deadline is not None,
            "sampled_at": self.sampled_at,
        }

    def arm(self, ids, hold_rad):
        self._check_ids(ids)
        if self.needs_stop:
            raise RuntimeError("Stop the driver before rearming")
        self._require_fresh_sample()
        ticks, values = self._goal_values(hold_rad)
        if ticks != self.previous_joints[0]:
            raise RuntimeError("The initial target must equal the latest measured servo positions")
        self._verify_torque(False)
        self._require_fresh_sample()
        self.needs_stop = True
        self._write(self.hw.REG_GOAL_POSITION, values)
        if self._read(self.hw.REG_GOAL_POSITION, 2) != values:
            raise RuntimeError("Initial servo goals did not read back as written")
        present, _ = sensors.read_joints_sync(self.bus, self.hw, ids)
        if any(abs(current - target) * self.hw.RAD_PER_COUNT > math.radians(2)
               for current, target in zip(present, ticks)):
            raise RuntimeError("Joint moved more than 2 degrees before torque enable")
        self._require_fresh_sample()
        self._write(self.hw.REG_TORQUE_ENABLE, [b"\x01"] * len(ids))
        self._verify_torque(True)
        self.armed = True

    def write_targets(self, ids, servo_rad):
        self._check_ids(ids)
        if not self.armed:
            raise RuntimeError("Driver must be armed before writing servo targets")
        _, values = self._goal_values(servo_rad)
        self._require_fresh_sample()
        self._write(self.hw.REG_GOAL_POSITION, values)

    def stop(self, ids):
        self._check_ids(ids)
        if not self.needs_stop:
            return
        self.armed = False
        try:
            self._write(self.hw.REG_TORQUE_ENABLE, [b"\x00"] * len(ids))
            self._verify_torque(False)
        except (OSError, RuntimeError):
            failed = []
            for sid in ids:
                try:
                    self.bus.write_and_verify(sid, self.hw.REG_TORQUE_ENABLE, b"\x00")
                except (OSError, RuntimeError):
                    failed.append(sid)
            if failed:
                raise RuntimeError(f"Torque off unconfirmed on IDs {failed}. Cut servo power.")
        self.needs_stop = False
        print("torque_off=verified", flush=True)

    def report_bus_after_stop(self):
        if self.needs_stop:
            raise RuntimeError("Torque off must be verified before bus diagnostics")
        report_servo_bus(self.bus, self.hw, self.ids, "servo_after_stop")

    def report_walk_bus(self):
        print(f"walk_sync_request_order={list(self.walk_request_order)}", flush=True)
        if self.walk_last_reply_order is not None:
            print(f"walk_sync_last_reply_order={list(self.walk_last_reply_order)}", flush=True)
        if self.walk_voltage_min is not None:
            for label, voltages in (("walk_servo_voltage_min", self.walk_voltage_min),
                                    ("walk_servo_voltage_last", self.walk_voltage_last)):
                values = " ".join(f"{sid}={value:.1f}V" for sid, value in zip(self.ids, voltages))
                print(f"{label} {values}", flush=True)


def report_servo_bus(bus, hw, ids, label):
    missing = []
    for sid in ids:
        try:
            voltage = bus.read(sid, hw.REG_VOLTAGE, 1)[0] / 10
            status = bus.read(sid, hw.REG_STATUS, 1)[0]
            torque = bus.read(sid, hw.REG_TORQUE_ENABLE, 1)[0]
            print(f"{label} id={sid} voltage={voltage:.1f}V status=0x{status:02x} torque={torque}",
                  flush=True)
        except (OSError, RuntimeError) as exc:
            missing.append(sid)
            print(f"{label} id={sid} error={exc}", flush=True)
    return missing


def watch_servo_bus(bus, hw, ids, seconds, *, right_first_sync_read=False):
    enabled = [sid for sid in ids if bus.read(sid, hw.REG_TORQUE_ENABLE, 1)[0]]
    if enabled:
        raise RuntimeError(f"Support the robot and turn torque off before the bus watch. Enabled IDs: {enabled}")
    print("torque_off=verified mode=read_only bus_watch=active", flush=True)
    request_order = ids[5:] + ids[:5] if right_first_sync_read else ids
    period = runtime.PERIOD_S
    expected = round(seconds / period)
    scheduled = time.monotonic()
    misses = {sid: 0 for sid in ids}
    complete = 0
    bad_packets = 0
    first_dropout = None
    expired_read = None
    first_late_check = None
    last_reply_order = None

    for frame in range(1, expected + 1):
        time.sleep(max(0.0, scheduled - time.monotonic()))
        if expired_read is not None:
            first_late_check = sensors.inspect_late_replies(bus, hw, expired_read)
            expired_read = None
        try:
            _, _, _, last_reply_order = sensors.read_joint_telemetry(
                bus, hw, ids, WALK_SERVO_READ_S, request_ids=request_order,
            )
        except sensors.SyncReadTimeout as exc:
            if first_dropout is None:
                first_dropout = frame, str(exc)
                expired_read = exc
            for sid in exc.missing:
                misses[sid] += 1
            bad_packets += exc.bad_checksum
        else:
            complete += 1
        scheduled = max(scheduled + period, time.monotonic())

    print(f"bus_watch_frames={complete}/{expected} bad_checksum_on_incomplete_frames={bad_packets}")
    print(f"bus_watch_request_order={list(request_order)}")
    if last_reply_order is not None:
        print(f"bus_watch_last_reply_order={list(last_reply_order)}")
    print("bus_watch_missing_counts " + " ".join(f"{sid}={count}" for sid, count in misses.items()))
    if first_dropout is not None:
        print(f"bus_watch_first_dropout frame={first_dropout[0]} {first_dropout[1]}")
        print(f"bus_watch_late_check frame={first_dropout[0]} {first_late_check or 'not_sampled'}")
    return complete == expected


@contextmanager
def servo_lock():
    import fcntl

    with open("/run/lock/newya-radxa-servo.lock", "a", encoding="ascii") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another Newya Radxa driver owns the servo port") from exc
        yield


@contextmanager
def open_servo_bus(options):
    sys.path.insert(0, str(sensors.PATCH))
    import hard_walk as hw
    from sim_gait.pose_teach import robotd_active

    if robotd_active():
        raise RuntimeError("Stop robotd before opening the servo port")
    baud = options.get("baud")
    if baud is None:
        scs = Path(options.get("scs", "/etc/robot/scs.json"))
        baud = int(json.loads(scs.read_text(encoding="utf-8")).get("baud_rate", 1000000))
    port = hw.find_port(options.get("port"))
    with servo_lock(), closing(hw.ScsBus(port, baud)) as bus:
        print(f"servo_port={port} baud={baud}", flush=True)
        yield bus, hw


@contextmanager
def open_driver(options):
    ids = runtime.SERVO_IDS
    if options.get("joints"):
        ids, _, _ = sensors.load_map(Path(options["joints"]))
        if ids != runtime.SERVO_IDS:
            raise ValueError("This runtime requires the confirmed Newya joint ID order")
    with open_servo_bus(options) as (bus, hw):
        from hard import tuning as tune

        mount = options.get("imu_mount")
        if mount is None:
            scs = Path(options.get("scs", "/etc/robot/scs.json"))
            mount = tune.load_imu_mount_from_scs(scs)
        if mount is None:
            raise ValueError("IMU mount quaternion must be configured in scs.json or imu_mount")
        mount = tune.normalize_quaternion(mount)
        imu_bus = options.get("imu_bus", "/dev/i2c-4")
        imu_address = options.get("imu_address", 0x6B)
        limits_raw, _ = sensors.read_register_sync(bus, hw, ids, hw.REG_MIN_LIMIT, 4)
        limits = [(hw.u16(raw[:2]), hw.u16(raw[2:])) for raw in limits_raw]
        for sid, (low, high) in zip(ids, limits):
            if not 0 <= low < high <= 0x7FFF:
                raise RuntimeError(f"Servo {sid} has invalid register limits {low}..{high}")
        with closing(tune.Lsm6dsv16x(imu_bus, imu_address, tune.TUNING_DEFAULTS)) as imu:
            driver = RadxaDriver(bus, hw, imu, tune, mount, None, ids, limits,
                                 right_first_sync_read=options.get("right_first_sync_read", False),
                                 recheck_low_accel=options.get("recheck_low_accel", False),
                                 imu_trial=options.get("imu_trial", False))
            driver._verify_torque(False)
            driver.bias = sensors.calibrate_gyro(imu)
            try:
                yield driver
            finally:
                driver.stop(ids)


class BenchPolicy:
    """Evaluate the walking policy and track its raw servo goals."""

    def __init__(self, policy, joint_map, radians_per_tick):
        self.policy = policy
        self.ids, home_ticks, direction = joint_map
        self.home_ticks = np.array(home_ticks)
        self.direction = np.array(direction)
        self.radians_per_tick = radians_per_tick
        self.last_action = np.zeros(len(self.ids), dtype=np.float32)
        self.peak_gap = np.zeros(len(self.ids))
        self.first_gap = None
        self.outside_limits = set()
        self.durations = []

    def observe(self, state, ticks, limits):
        start = time.perf_counter()
        position = runtime.HOME + self.direction * np.array([
            sensors.tick_delta(tick, home) for tick, home in zip(ticks, self.home_ticks)
        ]) * self.radians_per_tick
        velocity = self.direction * state["servo_vel_rad_s"]
        self.last_action = self.policy.action(runtime.observation(
            state["gyro_trunk_rad_s"], state["gravity_trunk"], position, velocity,
            self.last_action, BENCH_TWIST,
        ))
        self.durations.append(1000 * (time.perf_counter() - start))

        gap = np.abs(runtime.HOME + self.last_action - position)
        if self.first_gap is None:
            self.first_gap = gap
        self.peak_gap = np.maximum(self.peak_gap, gap)
        goals = np.rint(self.home_ticks + self.direction * self.last_action / self.radians_per_tick)
        self.outside_limits.update(
            sid for sid, tick, (low, high) in zip(self.ids, goals, limits) if not low <= tick <= high
        )
        return goals

    def report(self, limited):
        first_index = int(np.argmax(self.first_gap))
        peak_index = int(np.argmax(self.peak_gap))
        mode = "limited" if limited else "shadow"
        print(f"{mode}_frames={len(self.durations)} onnx_ms_p95={sensors.p95(self.durations):.2f} "
              f"onnx_ms_max={max(self.durations):.2f}")
        print(f"raw_first_gap_id={self.ids[first_index]} "
              f"raw_first_gap_deg={math.degrees(self.first_gap[first_index]):.2f} "
              f"raw_peak_gap_id={self.ids[peak_index]} "
              f"raw_peak_gap_deg={math.degrees(self.peak_gap[peak_index]):.2f} "
              f"raw_outside_register_limits={sorted(self.outside_limits)}")


class SupportedWalk:
    """Run the requested number of guarded policy frames after operator confirmation."""

    def __init__(self, policy, driver, gentle_start=False, seconds=1):
        self.policy = policy
        self.target_frames = round(seconds / runtime.PERIOD_S)
        # Allow one IMU recovery hold plus read and timing skips during motion.
        self.required_slots = self.target_frames + 1 + 2 * math.ceil(self.target_frames / (FRAMES_PER_SECOND - 2))
        self.sent_frames = 0
        self.gentle_start = gentle_start
        self.scale = driver.hw.RAD_PER_COUNT
        offsets = np.floor(np.deg2rad([18, 12, 18, 22, 18] * 2) / self.scale)
        low, high = np.asarray(driver.limits).T
        self.minimum = np.maximum(low, policy.home_ticks - offsets)
        self.maximum = np.minimum(high, policy.home_ticks + offsets)
        self.max_lead = math.floor(math.radians(16) / self.scale)
        self.max_step = math.floor(math.radians(WALK_MAX_STEP_DEG) / self.scale)
        self.set_start_pose(policy.home_ticks)
        self.frames = 0

    def set_start_pose(self, ticks):
        self.start_ticks = np.array(ticks, copy=True)
        self.previous_goal = self.start_ticks.copy()

    def ready(self):
        import termios

        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        print("walk_ready=press_enter_when_supported", flush=True)

    def start_requested(self):
        import select

        readable, _, _ = select.select([sys.stdin], [], [], 0)
        return bool(readable) and sys.stdin.readline() == "\n"

    def targets(self, state, ticks, limits):
        ticks = np.asarray(ticks)
        margin = math.floor(math.radians(3) / self.scale)
        if np.any((ticks < self.minimum - margin) | (ticks > self.maximum + margin)):
            raise RuntimeError("Measured angle left the supported walking range")
        if state.get("hold_walk_goal"):
            if np.any(np.abs(self.previous_goal - ticks) > self.max_lead):
                raise RuntimeError("Previous walking target exceeds tracking limit during IMU recovery")
            return self.previous_goal * self.scale
        self.frames += 1
        raw = self.policy.observe(state, ticks, limits)
        phase = min(1.0, self.frames * runtime.PERIOD_S / WALK_ENTRY_S)
        blend = phase * phase * (3.0 - 2.0 * phase)
        bounded = np.clip(raw, self.minimum, self.maximum)
        requested = self.start_ticks + blend * (bounded - self.start_ticks)
        step = self.max_step
        if self.gentle_start:
            elapsed = (self.frames - 1) * runtime.PERIOD_S
            fraction = min(1.0, elapsed / GENTLE_START_S)
            step_deg = GENTLE_START_STEP_DEG + fraction * (WALK_MAX_STEP_DEG - GENTLE_START_STEP_DEG)
            step = math.floor(math.radians(step_deg) / self.scale)
        lower = np.maximum(np.maximum(self.minimum, ticks - self.max_lead),
                           self.previous_goal - step)
        upper = np.minimum(np.minimum(self.maximum, ticks + self.max_lead),
                           self.previous_goal + step)
        if np.any(lower > upper):
            raise RuntimeError("No walking target satisfies both the command step and tracking limits")
        self.previous_goal = np.clip(np.rint(requested), lower, upper)
        return self.previous_goal * self.scale


def stance_angles(gravity):
    gx, gy, gz = gravity
    tilt = math.degrees(math.atan2(math.hypot(gx, gy), -gz))
    forward = math.degrees(math.atan2(gx, -gz))
    left = math.degrees(math.atan2(gy, -gz))
    return f"tilt_deg={tilt:.1f} forward_deg={forward:+.1f} left_deg={left:+.1f}"


def hold_test(driver, seconds, arm, nudge=None, policy=None, limited=False,
              stand_map=None, align_home=False, walk=None, stand_phase_seconds=None, stand_forward_trim=False,
              test_feet_only=False, start_trace=None):
    if align_home and stand_map is None:
        raise ValueError("HOME alignment requires a calibrated joint map")
    ids = driver.ids
    state = driver.read_state(ids)
    hold = state["servo_pos_rad"]
    upright = math.cos(math.radians(MAX_TRUNK_TILT_DEG))
    if -state["gravity_trunk"][2] < upright:
        raise RuntimeError(f"Support the trunk within {MAX_TRUNK_TILT_DEG} degrees of upright")
    ticks, _ = driver._goal_values(hold)
    period = runtime.PERIOD_S
    expected = round(seconds / period)
    stages = HOME_STAND_STAGES if align_home else STAND_STAGES
    if test_feet_only:
        if not align_home or walk is not None or policy is not None or nudge is not None:
            raise ValueError("The feet-only test requires a static aligned HOME")
        stages = ("align_home", "lower_feet", "partial_load", "feet_only", "take_weight_back")
    phase_ends = (
        [round(sum(stand_phase_seconds[:i]) / period) for i in range(1, len(stages) + 1)]
        if stand_phase_seconds is not None else
        [math.ceil(expected * i / len(stages)) for i in range(1, len(stages) + 1)]
    )
    target_reference = hold
    if stand_map is not None:
        stand_ids, home, direction = stand_map
        driver._check_ids(stand_ids)
        scale = driver.hw.RAD_PER_COUNT
        offsets = (
            f"{sid}={math.degrees(scale * sign * sensors.tick_delta(tick, reference)):+.1f}"
            for sid, tick, reference, sign in zip(ids, ticks, home, direction)
        )
        print(f"stand_start_from_home_deg {' '.join(offsets)}", flush=True)
        if stand_forward_trim:
            home = np.array(home, copy=True)
            for joint, trim in (("left_ankle", -3), ("right_ankle", 3)):
                index = runtime.JOINT_NAMES.index(joint)
                home[index] += trim * direction[index]
                print(f"stand_trim joint={joint} target_ticks={home[index]}", flush=True)
    if align_home:
        home_positions = np.asarray(home) * scale
        driver._goal_values(home_positions)
        if walk is not None:
            walk.set_start_pose(home)
        alignment_frames = phase_ends[0] - math.ceil(0.4 / period)
        max_step = math.floor(math.radians(BENCH_RATE_DEG_S * period) / scale)
        home_delta = np.abs(np.asarray(home) - ticks)
        if np.any(home_delta > alignment_frames * max_step):
            sid = ids[int(np.argmax(home_delta))]
            raise RuntimeError(f"Servo {sid} is too far from HOME for the supported alignment. "
                               "While torque is off, bring it closer to HOME by hand.")
        alignment_command = np.array(ticks)
    travel = 0.0
    if nudge is not None:
        sid, home_tick = nudge
        index = ids.index(sid)
        scale = driver.hw.RAD_PER_COUNT
        delta_ticks = home_tick - ticks[index]
        if abs(delta_ticks) > 2048:
            raise RuntimeError(f"Servo {sid} path to HOME crosses the encoder wrap")
        if abs(delta_ticks) * scale < math.radians(3):
            raise RuntimeError(f"Servo {sid} is already within 3 degrees of HOME")
        travel = math.copysign(round(math.radians(3) / scale) * scale, delta_ticks)
        endpoint = list(hold)
        endpoint[index] += travel
        end_ticks, _ = driver._goal_values(endpoint)
        print(f"nudge_id={sid} start_ticks={ticks[index]} target_ticks={end_ticks[index]} "
              f"home_ticks={home_tick}", flush=True)
    if not arm:
        print("torque_off=verified mode=read_only")
        print("id  present_ticks  register_limits")
        for sid, tick, (low, high) in zip(ids, ticks, driver.limits):
            print(f"{sid:>2}  {tick:>13}  {low}..{high}")
        return

    if limited:
        if policy is None:
            raise ValueError("Limited motion requires a loaded bench policy")
        scale = driver.hw.RAD_PER_COUNT
        initial_ticks = np.array(ticks)
        command = initial_ticks.copy()
        max_travel = math.floor(math.radians(BENCH_TRAVEL_DEG) / scale)
        max_step = math.floor(math.radians(BENCH_RATE_DEG_S * period) / scale)
        low, high = np.asarray(driver.limits).T
        minimum = np.maximum(low, initial_ticks - max_travel)
        maximum = np.minimum(high, initial_ticks + max_travel)
        command_peak = measured_peak = tracking_peak = 0

    driver.arm(ids, hold)
    print("torque_on=verified", flush=True)
    durations, writes = [], []
    scheduled = time.monotonic()
    plateau = 0.0
    stage = None
    walk_hold = None
    walk_queued = False
    walk_samples = []
    end_frame = expected
    skip_frame = None
    last_overrun = -FRAMES_PER_SECOND
    overruns = 0
    read_dropout = None
    last_dropout = -FRAMES_PER_SECOND
    dropped_samples = 0
    expired_read = None
    first_late_check = None
    gap_pending = False
    last_write_at = None
    partial_tilt = partial_drift = 0.0
    feet_tilt = feet_drift = 0.0
    max_drift = math.radians(5)
    for frame in range(1, expected + 1):
        if frame > end_frame:
            break
        if frame == skip_frame:
            scheduled += period
            continue
        time.sleep(max(0.0, scheduled - time.monotonic()))
        walking_bus = walk_queued and walk.frames < walk.target_frames
        if expired_read is not None:
            first_late_check = sensors.inspect_late_replies(driver.bus, driver.hw, expired_read)
            expired_read = None
        try:
            state = (driver.read_state(ids, dynamic_imu=True, walking_bus=walking_bus)
                     if walk_queued else driver.read_state(ids))
        except JointReadTimeout as exc:
            if (walking_bus and frame - last_dropout >= FRAMES_PER_SECOND and time.monotonic() < scheduled + period
                    and last_write_at is not None and time.monotonic() - last_write_at < 1.5 * period):
                if read_dropout is None:
                    read_dropout = frame, str(exc)
                    if isinstance(exc.__cause__, sensors.SyncReadTimeout):
                        expired_read = exc.__cause__
                last_dropout = frame
                dropped_samples += 1
                gap_pending = True
                scheduled += period
                continue
            if walk is not None:
                driver.stop(ids)
                print(f"walk_abort_frame={frame}/{expected} walk_frames_sent={walk.sent_frames}/{walk.target_frames}",
                      flush=True)
                if read_dropout is not None:
                    print(f"walk_first_read_dropout frame={read_dropout[0]} {read_dropout[1]}", flush=True)
                    print(f"walk_late_check frame={read_dropout[0]} {first_late_check or 'not_sampled'}", flush=True)
                for index in range(max(0, len(walk_samples) - 6), len(walk_samples)):
                    goal, measured = walk_samples[index]
                    previous = walk_samples[index - 1][0] if index else walk.start_ticks
                    delta_deg = np.rad2deg((goal - previous) * walk.scale)
                    joint = int(np.argmax(np.abs(delta_deg)))
                    print(f"walk_command frame={index + 1} id={ids[joint]} "
                          f"step_deg={delta_deg[joint]:+.2f} goal_ticks={int(goal[joint])} "
                          f"prewrite_ticks={measured[joint]}", flush=True)
                driver.report_walk_bus()
                driver.report_bus_after_stop()
            raise
        gravity = state["gravity_trunk"]
        if start_trace is not None and walk_queued and walk_hold is None:
            ticks, stamp = driver.previous_joints
            # The sample precedes this cycle's write. Pair it with the last goal on the bus.
            start_trace.append((stamp, walk.sent_frames, tuple(gravity), tuple(state["gyro_trunk_rad_s"]),
                                math.hypot(*state["accel_sensor_g"]), tuple(walk.previous_goal), tuple(ticks)))
        in_trial = walk_queued and driver.imu_trial
        tilt_limit = TRIAL_TILT_DEG if in_trial else MAX_TRUNK_TILT_DEG
        if -gravity[2] < math.cos(math.radians(tilt_limit)):
            tilt = math.degrees(math.atan2(math.hypot(*gravity[:2]), -gravity[2]))
            direction = tuple(round(value, 3) for value in gravity)
            raise RuntimeError(f"Trunk tilt {tilt:.1f} deg exceeded {tilt_limit} deg at frame {frame}/{expected} "
                               f"gravity_trunk={direction}")
        if walk is not None and walk.frames == walk.target_frames and walk_hold is None:
            walk_hold = state["servo_pos_rad"]
            target_reference = walk_hold
            catch_frames = phase_ends[-1] - phase_ends[-2]
            end_frame = min(frame + catch_frames - 1, expected)
            print("walk_stage=take_weight_back", flush=True)
        walking = walk is not None and 0 < walk.frames < walk.target_frames
        drift, drift_id = max((abs(current - target), sid)
                              for sid, current, target in zip(ids, state["servo_pos_rad"], target_reference))
        if drift > max_drift and not walking:
            raise RuntimeError(f"Servo {drift_id} was {math.degrees(drift):.1f} deg from its "
                               f"reference position at frame {frame}/{expected}")
        if stand_map is not None:
            stage_index = bisect_left(phase_ends, frame)
            if stage != stage_index:
                stage = stage_index
                if align_home and stages[stage] == "lower_feet":
                    errors = np.abs(np.asarray(state["servo_pos_rad"]) - home_positions)
                    if np.max(errors) > math.radians(2):
                        sid = ids[int(np.argmax(errors))]
                        raise RuntimeError(f"Servo {sid} did not settle within 2 degrees of the stand target")
                print(f"stand_stage={stages[stage]}", flush=True)
                if test_feet_only and stages[stage] == "feet_only":
                    print("双脚平稳后缓慢放松吊带，保持随时可接住。脚滑、腿软或持续倾倒时托住并按 Ctrl+C。", flush=True)
                if test_feet_only and stages[stage] == "take_weight_back":
                    print("现在由吊架重新承重，随后舵机卸力。", flush=True)
                if walk is not None and stages[stage] == "partial_load":
                    walk.ready()
            if stages[stage] == "partial_load" and (walk is None or walk.frames == 0):
                tilt = math.degrees(math.atan2(math.hypot(*gravity[:2]), -gravity[2]))
                partial_tilt = max(partial_tilt, tilt)
                partial_drift = max(partial_drift, math.degrees(drift))
                if not test_feet_only and (frame - phase_ends[stage - 1] - 1) % round(1 / period) == 0:
                    print(f"stance {stance_angles(gravity)}", flush=True)
            if test_feet_only:
                if stages[stage] == "feet_only":
                    tilt = math.degrees(math.atan2(math.hypot(*gravity[:2]), -gravity[2]))
                    feet_tilt = max(feet_tilt, tilt)
                    feet_drift = max(feet_drift, math.degrees(drift))
                phase_start = phase_ends[stage - 1] if stage else 0
                if (frame - phase_start - 1) % FRAMES_PER_SECOND == 0:
                    accel = driver.tune.rotate_quaternion(driver.mount, tuple(state["accel_sensor_g"]))
                    mg = tuple(round(1000 * value) for value in accel)
                    dps = tuple(round(math.degrees(value), 1) for value in state["gyro_trunk_rad_s"])
                    print(f"stance stage={stages[stage]} {stance_angles(gravity)} "
                          f"accel_mg={1000 * math.hypot(*accel):.0f} accel_xyz_mg={mg} "
                          f"gyro_xyz_deg_s={dps} joint_error_deg={math.degrees(drift):.2f}", flush=True)
        targets = hold
        if align_home:
            alignment_command = np.clip(home, alignment_command - max_step, alignment_command + max_step)
            targets = alignment_command * scale
            target_reference = targets
        if walk is not None:
            if walk_hold is not None:
                targets = walk_hold
                target_reference = walk_hold
            elif stages[stage] == "partial_load":
                if walk_queued or walking:
                    targets = walk.targets(state, driver.previous_joints[0], driver.limits)
                elif phase_ends[stage] - frame >= walk.required_slots and walk.start_requested():
                    walk_queued = True
            elif walk_queued and walk.frames < walk.target_frames:
                raise RuntimeError("Supported walk reached the end of its motion window")
        if nudge is not None:
            measured = state["servo_pos_rad"][index] - hold[index]
            if math.copysign(1, travel) * measured < -math.radians(1.5):
                raise RuntimeError(f"Servo {sid} moved away from its commanded direction")
            phase = frame / expected
            if frame == expected // 2:
                plateau = measured
            fraction = max(0.0, min(1.0, 4 * phase, 3 - 4 * phase))
            targets = list(hold)
            targets[index] += fraction * travel
        if policy is not None:
            measured_ticks = driver.previous_joints[0]
            raw_goals = policy.observe(state, measured_ticks, driver.limits)
            if limited:
                excursion = int(np.max(np.abs(measured_ticks - initial_ticks)))
                measured_peak = max(measured_peak, excursion)
                tracking = int(np.max(np.abs(measured_ticks - command)))
                tracking_peak = max(tracking_peak, tracking)
                if tracking * scale > math.radians(4):
                    raise RuntimeError(f"Bench frame {frame}/{expected} exceeded 4 degrees of tracking error")
                goal = raw_goals if 3 * frame <= 2 * expected else initial_ticks
                within_limits = np.clip(goal, minimum, maximum)
                command = np.clip(within_limits, command - max_step, command + max_step)
                command_peak = max(command_peak, int(np.max(np.abs(command - initial_ticks))))
                targets = command * scale
        started_write = time.monotonic()
        if gap_pending and started_write - last_write_at >= 2 * period:
            raise RuntimeError("Fresh servo feedback did not recover before the 40 ms write gap limit")
        cycle_limit = TRIAL_CYCLE_LIMIT_S if in_trial else 1.5 * period
        # Allow one isolated late cycle during trial preparation as well as motion.
        # Preparation keeps its shorter full-cycle budget, including the write.
        trial_walk = walk is not None and driver.imu_trial
        allow_late_write = trial_walk and frame - last_overrun >= FRAMES_PER_SECOND
        write_deadline = scheduled + (cycle_limit if allow_late_write else period)
        if started_write >= write_deadline:
            elapsed_ms = 1000 * (started_write - scheduled)
            raise RuntimeError(f"Bench frame {frame}/{expected} missed its deadline before writing ({elapsed_ms:.1f} ms)")
        driver.write_targets(ids, targets)
        finished = time.monotonic()
        if walking_bus and walk.frames > walk.sent_frames:
            walk.sent_frames += 1
            walk_samples.append((walk.previous_goal, driver.previous_joints[0]))
            if walk.sent_frames == 1:
                print("walk_stage=walking", flush=True)
        last_write_at = finished
        gap_pending = False
        durations.append(1000 * (finished - scheduled))
        writes.append(1000 * (finished - started_write))
        scheduled += period
        if finished > scheduled:
            if (walk is None or durations[-1] >= 1000 * cycle_limit
                    or frame - last_overrun < FRAMES_PER_SECOND):
                raise RuntimeError(f"Bench frame {frame}/{expected} took {durations[-1]:.2f} ms")
            last_overrun = frame
            overruns += 1
            skip_frame = frame + 1

    driver.stop(ids)
    if test_feet_only:
        print(f"feet_only_peak_tilt_deg={feet_tilt:.2f} feet_only_peak_joint_error_deg={feet_drift:.2f}")
    if walk is not None:
        print(f"walk_frames={walk.sent_frames}/{walk.target_frames} deadline_overruns={overruns}")
        if read_dropout is not None:
            print(f"walk_dropped_samples={dropped_samples}")
            print(f"walk_first_read_dropout frame={read_dropout[0]} {read_dropout[1]}", flush=True)
            print(f"walk_late_check frame={read_dropout[0]} {first_late_check or 'not_sampled'}", flush=True)
        driver.report_walk_bus()
        if driver.walk_gravity is not None:
            estimate = driver.walk_gravity
            print(f"walk_imu_peak_mg={estimate.peak_mg:.0f} "
                  f"walk_imu_gyro_only_frames={estimate.gyro_only_frames}")
    if stand_map is not None:
        print(f"partial_load_peak_tilt_deg={partial_tilt:.2f} "
              f"partial_load_peak_joint_drift_deg={partial_drift:.2f}")
    if policy is not None:
        policy.report(limited)
    if limited:
        command_deg, measured_deg, tracking_deg, return_deg = (
            math.degrees(value * scale) for value in (command_peak, measured_peak, tracking_peak, excursion)
        )
        print(f"peak_command_deg={command_deg:.2f} peak_measured_deg={measured_deg:.2f} "
              f"peak_tracking_error_deg={tracking_deg:.2f} return_error_deg={return_deg:.2f}")
        if return_deg > 1.5:
            raise RuntimeError("Joint did not return to within 1.5 degrees of its starting position")
        if command_deg > 2.0 and measured_deg < 1.0:
            raise RuntimeError("Readback did not show at least 1 degree of policy-driven motion")
    if nudge is not None:
        print(f"nudge_id={sid} commanded_deg={math.degrees(travel):+.2f} "
              f"measured_deg={math.degrees(plateau):+.2f} return_error_deg={math.degrees(measured):+.2f}")
        if abs(plateau - travel) > math.radians(2) or abs(measured) > math.radians(1.5):
            raise RuntimeError(f"Servo {sid} did not reach the nudge or return within tolerance")
    name = "bench" if limited else "hold"
    print(f"{name}_frames={len(durations)}/{end_frame} cycle_ms_max={max(durations):.2f} "
          f"write_ms_p95={sensors.p95(writes):.2f} write_ms_max={max(writes):.2f}")


def interrupt_hold(signum, _frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def print_start_trace(rows):
    if not rows:
        return
    print("start_trace ids=" + ",".join(map(str, runtime.SERVO_IDS)), flush=True)
    for stamp, sent, gravity, gyro, accel, goal, ticks in rows:
        goals = ",".join(str(int(value)) for value in goal)
        measured = ",".join(map(str, ticks))
        print(f"start_trace ms={(stamp-rows[0][0])*1000:.1f} sent={sent} {stance_angles(gravity)} "
              f"gyro_y_deg_s={math.degrees(gyro[1]):+.1f} accel_mg={1000*accel:.0f} "
              f"prev_goal_ticks={goals} measured_ticks={measured}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imu-bus", default="/dev/i2c-4")
    parser.add_argument("--imu-address", type=lambda value: int(value, 0), default=0x6B)
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--joints", type=Path, help="Calibrated joint CSV")
    parser.add_argument("--onnx", type=Path, default=runtime.DEFAULT_ONNX,
                        help="Walking ONNX to load for policy tests (defaults to model 300)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--nudge-id", type=int, choices=runtime.SERVO_IDS,
                      help="Move this servo by 3 degrees toward HOME and return")
    mode.add_argument("--shadow-onnx", action="store_true",
                      help="Time the walking ONNX at 0.10 m/s while holding position")
    mode.add_argument("--limited-onnx", action="store_true",
                      help="Drive the suspended robot using ONNX with a 3-degree travel limit")
    mode.add_argument("--supported-stand", action="store_true",
                      help="Hold the measured pose and cue gradual load transfer with support in place")
    mode.add_argument("--supported-walk", action="store_true",
                      help="Align to HOME and prepare for a supported walk on Enter")
    walk_length = parser.add_mutually_exclusive_group()
    walk_length.add_argument("--walk-seconds", type=int, choices=(1, 2, 3, 4),
                        help="Active walking time after Enter (default: 1 second)")
    walk_length.add_argument("--trace-start", action="store_true",
                             help="Trace 0.5 s of supported walking and report after stopping")
    mode.add_argument("--check-servo-bus", action="store_true",
                      help="Read each servo voltage, status and torque flag without commanding motion")
    mode.add_argument("--watch-servo-bus", action="store_true",
                      help="Monitor the walking sync reads with torque verified off")
    parser.add_argument("--align-home", action="store_true",
                        help="Align to calibrated HOME while suspended before lowering the feet")
    parser.add_argument("--stand-forward-trim", action="store_true",
                        help="Apply a small ankle trim to the aligned starting stance for standing or walking")
    parser.add_argument("--gentle-start", action="store_true",
                        help="Ramp the supported walk command step limit from 2 to 4 degrees over 0.5 s")
    parser.add_argument("--imu-trial", action="store_true",
                        help="Use wider IMU limits during supported walking and catch, and log walking acceleration")
    parser.add_argument("--recheck-low-accel", action="store_true",
                        help="Confirm one isolated walking sample from 250 to below 400 mg before advancing the gait")
    parser.add_argument("--right-first-sync-read", action="store_true",
                        help="Request right leg replies first for supported-walk or watch-servo-bus diagnostics")
    parser.add_argument("--arm", action="store_true", help="Allow the bench test to enable torque")
    args = parser.parse_args(argv)
    if args.imu_trial and (not args.supported_walk or args.recheck_low_accel):
        parser.error("--imu-trial requires --supported-walk without --recheck-low-accel")
    if (args.walk_seconds or 1) > 2 and not (args.imu_trial and args.seconds == sum(LONG_WALK_PHASES_S)):
        parser.error("3 or 4 walking seconds require --imu-trial --seconds 30")
    if args.recheck_low_accel and not args.supported_walk:
        parser.error("--recheck-low-accel requires --supported-walk")
    if args.walk_seconds is not None and not args.supported_walk:
        parser.error("--walk-seconds requires --supported-walk")
    if args.trace_start and not (args.supported_walk and args.arm):
        parser.error("--trace-start requires --supported-walk --arm")
    if args.stand_forward_trim and not (args.supported_walk or (args.supported_stand and args.align_home)):
        parser.error("--stand-forward-trim requires --supported-walk or --supported-stand --align-home")
    if args.gentle_start and not args.supported_walk:
        parser.error("--gentle-start requires --supported-walk")
    if args.right_first_sync_read and not (args.watch_servo_bus or args.supported_walk):
        parser.error("--right-first-sync-read requires --supported-walk or --watch-servo-bus")
    if args.watch_servo_bus:
        if args.arm or not 1 <= args.seconds <= 30:
            parser.error("--watch-servo-bus requires --seconds between 1 and 30 without --arm")
        with open_servo_bus(vars(args)) as (bus, hw):
            complete = watch_servo_bus(bus, hw, runtime.SERVO_IDS, args.seconds,
                                       right_first_sync_read=args.right_first_sync_read)
        if not complete:
            raise RuntimeError("Servo bus watch detected incomplete synchronous reads")
        return
    if args.check_servo_bus:
        if args.arm:
            parser.error("--check-servo-bus must run without --arm")
        with open_servo_bus(vars(args)) as (bus, hw):
            missing = report_servo_bus(bus, hw, runtime.SERVO_IDS, "servo_bus")
        if missing:
            raise RuntimeError(f"Servo register reads failed for IDs {missing}")
        return
    if args.align_home and (not args.supported_stand or args.seconds != 12):
        parser.error("--align-home requires --supported-stand --seconds 12")
    if args.supported_walk:
        if args.seconds not in (16, sum(LONG_WALK_PHASES_S)) or args.joints is None:
            parser.error("--supported-walk requires --seconds 16 or 30 and --joints")
        if args.arm and not sys.stdin.isatty():
            parser.error("--supported-walk needs an interactive terminal for Enter to start")
    elif args.supported_stand:
        if not 6 <= args.seconds <= 12:
            parser.error("--supported-stand requires --seconds between 6 and 12")
        if args.joints is None:
            parser.error("--supported-stand requires --joints")
    elif not runtime.PERIOD_S <= args.seconds <= 3:
        parser.error("--seconds must be between 0.02 and 3")
    use_onnx = args.shadow_onnx or args.limited_onnx or args.supported_walk
    if (args.nudge_id is not None or use_onnx) and args.joints is None:
        parser.error("--nudge-id, --shadow-onnx and --limited-onnx require --joints")
    if args.limited_onnx and args.seconds < 2:
        parser.error("--limited-onnx requires --seconds between 2 and 3")
    nudge = None
    if args.nudge_id is not None:
        if args.seconds < 1.5:
            parser.error("--nudge-id requires --seconds between 1.5 and 3")
        ids, home_ticks, _ = sensors.load_map(args.joints)
        nudge = args.nudge_id, home_ticks[ids.index(args.nudge_id)]
    onnx = None
    if use_onnx and args.arm:
        onnx = runtime.NewyaPolicy(args.onnx)
        print(f"walk_policy={args.onnx}", flush=True)
        onnx.action(runtime.observation(
            (0, 0, 0), (0, 0, -1), runtime.HOME, [0] * 10, [0] * 10, BENCH_TWIST,
        ))
    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt_hold)
    walk = None
    start_trace = [] if args.trace_start else None
    try:
        with open_driver(vars(args)) as driver:
            policy = None
            if onnx is not None:
                joint_map = sensors.load_map(args.joints)
                policy = BenchPolicy(onnx, joint_map, driver.hw.RAD_PER_COUNT)
            stand_map = sensors.load_map(args.joints) if args.supported_stand or args.supported_walk else None
            if args.imu_trial:
                print(f"walk_home_ticks={list(stand_map[1])} ankle_trim={args.stand_forward_trim} "
                      f"walk_tilt_max_deg={TRIAL_TILT_DEG} walk_accel_mg={TRIAL_ACCEL_MIN_MG}..{TRIAL_ACCEL_MAX_MG} "
                      f"walk_accel_transient_ms={1000 * TRIAL_ACCEL_TRANSIENT_S:.0f}", flush=True)
            if args.supported_walk and args.arm:
                duration = 0.5 if args.trace_start else (args.walk_seconds or 1)
                walk = SupportedWalk(policy, driver, gentle_start=args.gentle_start, seconds=duration)
            phase_seconds = LONG_WALK_PHASES_S if args.supported_walk and args.seconds == 30 else None
            hold_test(driver, args.seconds, args.arm, nudge, None if walk else policy,
                      args.limited_onnx, stand_map, args.align_home or args.supported_walk, walk, phase_seconds,
                      stand_forward_trim=args.stand_forward_trim, start_trace=start_trace)
    except (Exception, KeyboardInterrupt) as exc:
        if walk is not None:
            print(f"walk_result=aborted walk_frames_sent={walk.sent_frames}/{walk.target_frames} "
                  f"reason={str(exc) or type(exc).__name__}", flush=True)
        raise
    finally:
        if start_trace:
            print_start_trace(start_trace)
        if walk is not None and driver.trial_accel_samples:
            start = driver.trial_accel_samples[0][0]
            readings = " ".join(f"{1000*(stamp-start):.0f}/{mg:.0f}" for stamp, mg in driver.trial_accel_samples)
            print(f"walk_imu_elapsed_ms/accel_mg={readings}", flush=True)
        if walk is not None and driver.accel_recheck_mg:
            readings = "->".join(f"{value:.0f}" for value in driver.accel_recheck_mg)
            print(f"walk_imu_recheck_mg={readings}", flush=True)
    if walk is not None:
        result = "completed" if walk.sent_frames == walk.target_frames else "not_started"
        print(f"walk_result={result} walk_frames_sent={walk.sent_frames}/{walk.target_frames}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Hold interrupted")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(f"ERROR: {exc}")
