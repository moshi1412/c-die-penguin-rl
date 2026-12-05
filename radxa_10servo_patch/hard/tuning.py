"""Safe, locally hosted tuning controller for the HD1910M MicroDuck.

The module deliberately reuses the open-loop gait and serial protocol in
``hard_walk.py``.  It adds:

* direct LSM6DSV16X I2C sampling;
* phase-aware roll/pitch feedback with strict output limits;
* support-transfer gates before every swing;
* tilt and fall-abort supervision;
* a CSV recording of every control tick.

Only the Python standard library is required on the Radxa.
"""

from __future__ import annotations

import copy
import csv
import importlib
import json
import math
import os
import queue
import shutil
import statistics
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import hard_walk as hw


GAIT_DEFAULTS = {
    "loop_hz": 50.0,
    "stand_ramp_s": 3.0,
    "crouch_ramp_s": 1.2,
    "phase_move_s": 0.55,
    "phase_settle_s": 0.30,
    "push_move_s": 0.90,
    "balance_hold_s": 1.00,
    "lateral_deg": 3.0,
    "lateral_sign": 1,
    "right_roll_lateral_sign": 1,
    "forward_sign": 1,
    "stride_deg": 3.5,
    "stance_back_deg": 2.0,
    "knee_lift_deg": 6.0,
    "crouch_hip_deg": 1.5,
    "crouch_knee_deg": 4.0,
    "max_tracking_error_deg": 12.0,
}

TUNING_DEFAULTS = {
    "imu_required": False,
    "imu_safety_enabled": False,
    "feedback_enabled": False,
    "roll_sign": 1,
    "pitch_sign": 1,
    "gyro_roll_sign": 1,
    "gyro_pitch_sign": 1,
    "gyro_yaw_sign": 1,
    "roll_zero_deg": 0.0,
    "pitch_zero_deg": 0.0,
    "tilt_filter_alpha": 0.12,
    "gyro_filter_alpha": 0.35,
    "roll_target_deg": 0.0,
    "pitch_target_deg": 0.0,
    "roll_kp": 0.35,
    "roll_kd": 0.002,
    "roll_correction_limit_deg": 2.0,
    "roll_correction_rate_dps": 12.0,
    "pitch_kp": 0.0,
    "pitch_kd": 0.0,
    "pitch_correction_limit_deg": 1.5,
    "pitch_correction_rate_dps": 8.0,
    "warn_roll_deg": 6.0,
    "warn_pitch_deg": 8.0,
    "abort_roll_deg": 10.0,
    "abort_pitch_deg": 12.0,
    "imu_stale_s": 0.25,
    "fall_tilt_z": -0.90,
    "fall_predicted_z": -0.50,
    "fall_lookahead_s": 0.30,
    "fall_debounce_s": 0.08,
    "gate_before_swing": False,
    "gate_roll_deg": 5.0,
    "gate_rate_dps": 25.0,
    "gate_hold_s": 0.10,
    "gate_timeout_s": 0.65,
    "verify_each_phase": True,
}

HARDWARE_DEFAULTS = {
    "serial": "",
    "scs": "/etc/robot/scs.json",
    "gait": "",
    "imu_bus": "/dev/i2c-3",
    "imu_address": 0x6B,
    "imu_use_mount": False,
    "imu_mount": [1.0, 0.0, 0.0, 0.0],
}

GAIT_NONNEGATIVE = {
    "lateral_deg",
    "left_lateral_deg",
    "right_lateral_deg",
    "stride_deg",
    "stance_back_deg",
    "knee_lift_deg",
    "crouch_hip_deg",
    "crouch_knee_deg",
    "phase_settle_s",
    "max_tracking_error_deg",
}

GAIT_POSITIVE = {
    "phase_move_s",
    "push_move_s",
    "balance_hold_s",
    "stand_ramp_s",
    "crouch_ramp_s",
    "loop_hz",
}

GAIT_KEYS = set(GAIT_DEFAULTS) | {"left_lateral_deg", "right_lateral_deg"}

NON_SWING_STABLE_PHASES = {
    "ready",
    "double-support-right",
    "double-support-left",
    "advance-body",
    "crouch",
    "home",
    "balance",
}


class TuningError(RuntimeError):
    """Configuration or hardware error shown to the operator."""


class MotionStopped(RuntimeError):
    """The operator requested a controlled stop."""


class SafetyAbort(MotionStopped):
    """An IMU safety condition requested a controlled stop."""


def robotd_is_active() -> bool:
    """Refuse direct serial control while robotd may still own the bus."""
    systemctl = shutil.which("systemctl")
    if systemctl:
        try:
            result = subprocess.run(
                [systemctl, "is-active", "--quiet", "robotd"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            if result.returncode == 0:
                return True
        except (OSError, subprocess.TimeoutExpired):
            return Path("/run/robotd.sock").exists()
    # On a system without systemctl, an active socket is enough to refuse a
    # potentially conflicting second controller.
    return not systemctl and Path("/run/robotd.sock").exists()


def clamp(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def smoothstep(x: float) -> float:
    x = clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def projected_gravity(accel_g: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return gravity in the body frame.

    The sensor at rest reports about +1 g on the axis pointing up, so the
    projected-gravity convention used by the existing robot runtime is the
    negated, normalized accelerometer vector.  Upright is ``[0, 0, -1]``.
    """
    magnitude = math.sqrt(sum(value * value for value in accel_g))
    if not math.isfinite(magnitude) or magnitude < 0.2:
        raise TuningError("IMU acceleration magnitude is invalid")
    return tuple(-value / magnitude for value in accel_g)  # type: ignore[return-value]


def gravity_attitude(gravity: tuple[float, float, float]) -> tuple[float, float]:
    """Raw roll/pitch in degrees using repo gravity axes x-forward, y-left, z-up."""
    gx, gy, gz = gravity
    roll = math.degrees(math.atan2(gy, -gz))
    pitch = math.degrees(math.atan2(gx, math.sqrt(gy * gy + gz * gz)))
    return roll, pitch


def normalize_quaternion(values: Any) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise TuningError("imu_mount must contain four numbers [w, x, y, z]")
    quaternion = [_number(value, "imu_mount") for value in values]
    magnitude = math.sqrt(sum(value * value for value in quaternion))
    if magnitude < 1e-8:
        raise TuningError("imu_mount quaternion magnitude is zero")
    return [value / magnitude for value in quaternion]


def rotate_quaternion(
    quaternion: list[float], vector: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Rotate a sensor-frame vector into the trunk frame with q*v*q^-1."""
    w, qx, qy, qz = quaternion
    vx, vy, vz = vector
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + w * tx + (qy * tz - qz * ty),
        vy + w * ty + (qz * tx - qx * tz),
        vz + w * tz + (qx * ty - qy * tx),
    )


def effective_imu_mount(hardware: dict[str, Any]) -> list[float]:
    if not hardware.get("imu_use_mount", False):
        return [1.0, 0.0, 0.0, 0.0]
    return normalize_quaternion(hardware.get("imu_mount"))


def normalize_vector(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude < 1e-8:
        raise TuningError("cannot normalize a zero IMU axis")
    return tuple(value / magnitude for value in vector)  # type: ignore[return-value]


def dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross3(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def level_frame(
    down: tuple[float, float, float],
    forward_hint: tuple[float, float, float],
    fallback_hint: tuple[float, float, float],
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    """Build forward/left/up axes from measured down and a sensor-axis hint."""
    down = normalize_vector(down)
    up = normalize_vector((-down[0], -down[1], -down[2]))
    for hint in (forward_hint, fallback_hint):
        projected = tuple(
            hint[index] - dot3(hint, up) * up[index] for index in range(3)
        )
        if math.sqrt(sum(value * value for value in projected)) >= 0.2:
            forward = normalize_vector(projected)  # type: ignore[arg-type]
            left = normalize_vector(cross3(up, forward))
            return forward, left, up
    raise TuningError("cannot construct a level IMU frame from the sensor axes")


def range_at(
    start: list[float], end: list[float], fraction: float
) -> list[float]:
    return [a + (b - a) * fraction for a, b in zip(start, end)]


def cycle_duration(gait: dict[str, Any]) -> float:
    return (
        6.0 * (float(gait["phase_move_s"]) + float(gait["phase_settle_s"]))
        + 3.0 * (float(gait["push_move_s"]) + float(gait["phase_settle_s"]))
    )


def _number(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TuningError(f"{name} must be a number") from exc
    if not math.isfinite(result):
        raise TuningError(f"{name} must be finite")
    return result


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a UI/saved configuration."""
    gait = dict(GAIT_DEFAULTS)
    gait.update(config.get("gait") or {})
    tuning = dict(TUNING_DEFAULTS)
    tuning.update(config.get("tuning") or {})
    hardware = dict(HARDWARE_DEFAULTS)
    hardware.update(config.get("hardware") or {})

    for side in ("left", "right"):
        key = f"{side}_lateral_deg"
        if gait.get(key) is None:
            gait[key] = gait["lateral_deg"]
    for key in GAIT_NONNEGATIVE | GAIT_POSITIVE | {"lateral_sign"}:
        gait[key] = _number(gait[key], key)
    for key in GAIT_NONNEGATIVE:
        if gait[key] < 0:
            raise TuningError(f"{key} cannot be negative")
    for key in GAIT_POSITIVE:
        if gait[key] <= 0:
            raise TuningError(f"{key} must be greater than zero")
    for key in ("lateral_sign", "right_roll_lateral_sign", "forward_sign"):
        gait[key] = int(gait[key])
        if gait[key] not in (-1, 1):
            raise TuningError(f"{key} must be -1 or 1")
    sign_keys = (
        "roll_sign",
        "pitch_sign",
        "gyro_roll_sign",
        "gyro_pitch_sign",
        "gyro_yaw_sign",
    )
    for key in sign_keys:
        tuning[key] = int(tuning[key])
        if tuning[key] not in (-1, 1):
            raise TuningError(f"{key} must be -1 or 1")

    bool_keys = (
        "imu_required",
        "imu_safety_enabled",
        "feedback_enabled",
        "gate_before_swing",
        "verify_each_phase",
    )
    for key in bool_keys:
        tuning[key] = bool(tuning[key])

    tuning_float_keys = (
        "roll_zero_deg",
        "pitch_zero_deg",
        "tilt_filter_alpha",
        "gyro_filter_alpha",
        "roll_target_deg",
        "pitch_target_deg",
        "roll_kp",
        "roll_kd",
        "roll_correction_limit_deg",
        "roll_correction_rate_dps",
        "pitch_kp",
        "pitch_kd",
        "pitch_correction_limit_deg",
        "pitch_correction_rate_dps",
        "warn_roll_deg",
        "warn_pitch_deg",
        "abort_roll_deg",
        "abort_pitch_deg",
        "imu_stale_s",
        "fall_tilt_z",
        "fall_predicted_z",
        "fall_lookahead_s",
        "fall_debounce_s",
        "gate_roll_deg",
        "gate_rate_dps",
        "gate_hold_s",
        "gate_timeout_s",
    )
    for key in tuning_float_keys:
        tuning[key] = _number(tuning[key], key)
    for key in (
        "roll_kp",
        "roll_kd",
        "roll_correction_limit_deg",
        "roll_correction_rate_dps",
        "pitch_kp",
        "pitch_kd",
        "pitch_correction_limit_deg",
        "pitch_correction_rate_dps",
        "warn_roll_deg",
        "warn_pitch_deg",
        "abort_roll_deg",
        "abort_pitch_deg",
        "imu_stale_s",
        "fall_lookahead_s",
        "fall_debounce_s",
        "gate_roll_deg",
        "gate_rate_dps",
        "gate_hold_s",
        "gate_timeout_s",
    ):
        if tuning[key] < 0:
            raise TuningError(f"{key} cannot be negative")
    for key in ("tilt_filter_alpha", "gyro_filter_alpha"):
        if not 0 < tuning[key] <= 1:
            raise TuningError(f"{key} must be in (0, 1]")
    if not -1.0 <= tuning["fall_tilt_z"] <= 1.0:
        raise TuningError("fall_tilt_z must be in -1..1")
    if not -1.0 <= tuning["fall_predicted_z"] <= 1.0:
        raise TuningError("fall_predicted_z must be in -1..1")

    if tuning["warn_roll_deg"] >= tuning["abort_roll_deg"]:
        raise TuningError("warn_roll_deg must be below abort_roll_deg")
    if tuning["warn_pitch_deg"] >= tuning["abort_pitch_deg"]:
        raise TuningError("warn_pitch_deg must be below abort_pitch_deg")
    if tuning["gate_hold_s"] > tuning["gate_timeout_s"]:
        raise TuningError("gate_hold_s must not exceed gate_timeout_s")

    for key in ("serial", "scs", "gait", "imu_bus"):
        hardware[key] = str(hardware.get(key) or "")
    hardware["imu_use_mount"] = bool(hardware.get("imu_use_mount", False))
    try:
        hardware["imu_address"] = int(hardware["imu_address"])
    except (TypeError, ValueError) as exc:
        raise TuningError("imu_address must be an integer") from exc
    if not 0x08 <= hardware["imu_address"] <= 0x77:
        raise TuningError("imu_address must be a valid 7-bit I2C address")
    hardware["imu_mount"] = normalize_quaternion(hardware.get("imu_mount"))

    return {"gait": gait, "tuning": tuning, "hardware": hardware}


def load_tuning_config(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TuningError(f"cannot load gait config {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise TuningError(f"{source} must contain a JSON object")
    config = {
        "gait": {key: data[key] for key in GAIT_KEYS if key in data},
        "tuning": data.get("tuning") if isinstance(data.get("tuning"), dict) else {},
        "hardware": data.get("hardware") if isinstance(data.get("hardware"), dict) else {},
    }
    return validate_config(config)


def load_imu_mount_from_scs(path: str | Path) -> list[float] | None:
    """Read the calibrated sensor-to-trunk quaternion if the file provides one."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    current_calibration = data.get("current_calibration")
    current_data = (
        current_calibration.get("data")
        if isinstance(current_calibration, dict)
        else None
    )
    current_mount = (
        current_data.get("imu_mount_quat") if isinstance(current_data, dict) else None
    )
    candidates = [
        data.get("imu_mount"),
        data.get("imu_mount_quat"),
        current_mount,
    ]
    for candidate in candidates:
        if isinstance(candidate, (list, tuple)) and len(candidate) == 4:
            return normalize_quaternion(candidate)
    return None


def load_servo_gains(path: str | Path) -> tuple[int, int, int]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TuningError(f"cannot load servo gains from {path}: {exc}") from exc
    gains = data.get("servo_pd")
    if not isinstance(gains, dict):
        raise TuningError(f"{path} has no servo_pd object")
    try:
        kp = int(gains["kp"])
        kd = int(gains["kd"])
        mouth_kp = int(gains["mouth_kp"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TuningError(f"{path} has invalid servo_pd gains") from exc
    for name, value in (("kp", kp), ("kd", kd), ("mouth_kp", mouth_kp)):
        if not 0 <= value <= 255:
            raise TuningError(f"servo_pd.{name} must be in 0..255")
    if kp <= 0 or mouth_kp <= 0:
        raise TuningError("servo position gains must be greater than zero")
    return kp, kd, mouth_kp


@dataclass
class ImuSample:
    t: float
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    gyro_x_dps: float = 0.0
    gyro_y_dps: float = 0.0
    gyro_z_dps: float = 0.0
    gravity_x: float = 0.0
    gravity_y: float = 0.0
    gravity_z: float = -1.0
    tilt_deg: float = 0.0
    accel_mg: float = 0.0
    data_ready: bool = False
    valid: bool = False
    error: str = ""


@dataclass
class SafetyVerdict:
    level: str = "ok"
    reason: str = ""
    gravity_z_rate: float = 0.0
    predicted_z: float = -1.0


class Lsm6dsv16x:
    """Minimal direct-I2C driver matching ``watch_imu.py``."""

    WHO_AM_I = 0x0F
    CTRL1 = 0x10
    CTRL2 = 0x11
    CTRL3 = 0x12
    CTRL6 = 0x15
    CTRL8 = 0x17
    STATUS = 0x1E
    OUTX_L_G = 0x22
    I2C_SLAVE = 0x0703
    MG_PER_LSB = 0.061
    MDPS_PER_LSB = 70.0

    def __init__(
        self,
        bus: str,
        address: int,
        tuning: dict[str, Any],
        mount: list[float] | None = None,
    ):
        try:
            self.fcntl = importlib.import_module("fcntl")
        except ImportError as exc:
            raise TuningError("direct IMU access requires Linux (fcntl)") from exc
        self.bus = bus
        self.address = address
        try:
            self.fd = os.open(bus, os.O_RDWR)
        except OSError as exc:
            raise TuningError(
                f"cannot open IMU {bus}: {exc}; stop robotd and check the I2C bus"
            ) from exc
        try:
            self.fcntl.ioctl(self.fd, self.I2C_SLAVE, address)
            who = self._read(self.WHO_AM_I, 1)[0]
            if who != 0x70:
                raise TuningError(
                    f"IMU WHO_AM_I={who:#04x}, expected 0x70 LSM6DSV16X"
                )
            self._write(self.CTRL3, 0x40 | 0x04)
            self._write(self.CTRL8, 0x00)
            self._write(self.CTRL6, 0x04)
            self._write(self.CTRL1, 0x06)
            self._write(self.CTRL2, 0x06)
            time.sleep(0.05)
        except Exception:
            os.close(self.fd)
            self.fd = -1
            raise
        self.tuning = dict(tuning)
        self.mount = normalize_quaternion(mount or [1.0, 0.0, 0.0, 0.0])
        self.mg_per_lsb = self.MG_PER_LSB
        self.zero_roll_deg = float(tuning["roll_zero_deg"])
        self.zero_pitch_deg = float(tuning["pitch_zero_deg"])
        self.gyro_bias_dps = [0.0, 0.0, 0.0]
        self.filtered_roll: float | None = None
        self.filtered_pitch: float | None = None
        self.filtered_tilt: float | None = None
        self.filtered_gyro = [0.0, 0.0, 0.0]
        self.last_read = 0.0
        self.last_calibration: dict[str, float] | None = None
        self.down_axis: tuple[float, float, float] | None = None
        self.forward_axis: tuple[float, float, float] | None = None
        self.left_axis: tuple[float, float, float] | None = None
        self.up_axis: tuple[float, float, float] | None = None

    def _read(self, register: int, count: int) -> bytes:
        try:
            os.write(self.fd, bytes([register]))
            data = os.read(self.fd, count)
        except OSError as exc:
            raise TuningError(f"IMU read failed at register {register:#04x}: {exc}") from exc
        if len(data) != count:
            raise TuningError(f"IMU short read at register {register:#04x}")
        return data

    def _write(self, register: int, value: int) -> None:
        try:
            written = os.write(self.fd, bytes([register, value]))
        except OSError as exc:
            raise TuningError(f"IMU write failed at register {register:#04x}: {exc}") from exc
        if written != 2:
            raise TuningError(f"IMU short write at register {register:#04x}")

    def close(self) -> None:
        if getattr(self, "fd", -1) >= 0:
            os.close(self.fd)
            self.fd = -1

    def _raw(self) -> tuple[list[float], list[float], int, float]:
        status = self._read(self.STATUS, 1)[0]
        raw = self._read(self.OUTX_L_G, 12)
        gyro_raw = struct.unpack_from("<hhh", raw, 0)
        accel_raw = struct.unpack_from("<hhh", raw, 6)
        gyro = [value * self.MDPS_PER_LSB / 1000.0 for value in gyro_raw]
        accel_mg = [value * self.mg_per_lsb for value in accel_raw]
        accel_g = [value / 1000.0 for value in accel_mg]
        magnitude = math.sqrt(sum(value * value for value in accel_g)) * 1000.0
        return gyro, accel_g, status, magnitude

    def sample(self, dt: float) -> ImuSample:
        now = time.monotonic()
        try:
            gyro, accel, status, magnitude = self._raw()
            trunk_accel = rotate_quaternion(self.mount, tuple(accel))
            gravity = projected_gravity(trunk_accel)
        except Exception as exc:
            return ImuSample(
                t=now,
                accel_mg=0.0,
                valid=False,
                error=str(exc),
            )

        sensor_gyro = [
            gyro[0] - self.gyro_bias_dps[0],
            gyro[1] - self.gyro_bias_dps[1],
            gyro[2] - self.gyro_bias_dps[2],
        ]
        trunk_gyro = rotate_quaternion(self.mount, tuple(sensor_gyro))
        ready = bool(status & 0x03)
        if (
            self.down_axis is None
            or self.forward_axis is None
            or self.left_axis is None
            or self.up_axis is None
        ):
            return ImuSample(
                t=now,
                accel_mg=magnitude,
                data_ready=ready,
                valid=False,
                error="IMU 尚未进行水平校准",
            )

        aligned_gravity = (
            dot3(gravity, self.forward_axis),
            dot3(gravity, self.left_axis),
            dot3(gravity, self.up_axis),
        )
        aligned_gyro = (
            dot3(trunk_gyro, self.forward_axis),
            dot3(trunk_gyro, self.left_axis),
            dot3(trunk_gyro, self.up_axis),
        )
        corrected_gyro = [
            aligned_gyro[0] * int(self.tuning["gyro_roll_sign"]),
            aligned_gyro[1] * int(self.tuning["gyro_pitch_sign"]),
            aligned_gyro[2] * int(self.tuning["gyro_yaw_sign"]),
        ]
        roll = self.zero_roll_deg + int(self.tuning["roll_sign"]) * math.degrees(
            math.asin(clamp(aligned_gravity[1], -1.0, 1.0))
        )
        pitch = self.zero_pitch_deg + int(self.tuning["pitch_sign"]) * math.degrees(
            math.asin(clamp(aligned_gravity[0], -1.0, 1.0))
        )
        tilt = math.degrees(
            math.acos(clamp(dot3(gravity, self.down_axis), -1.0, 1.0))
        )

        roll_alpha = float(self.tuning["tilt_filter_alpha"])
        pitch_alpha = float(self.tuning["tilt_filter_alpha"])
        gyro_alpha = float(self.tuning["gyro_filter_alpha"])
        if self.filtered_roll is None:
            self.filtered_roll = roll
            self.filtered_pitch = pitch
            self.filtered_tilt = tilt
            self.filtered_gyro = corrected_gyro[:]
        else:
            self.filtered_roll += roll_alpha * (roll - self.filtered_roll)
            self.filtered_pitch += pitch_alpha * (pitch - self.filtered_pitch)
            self.filtered_tilt += roll_alpha * (tilt - self.filtered_tilt)
            for index in range(3):
                self.filtered_gyro[index] += gyro_alpha * (
                    corrected_gyro[index] - self.filtered_gyro[index]
                )

        self.last_read = now
        valid = 600.0 <= magnitude <= 1400.0
        return ImuSample(
            t=now,
            roll_deg=self.filtered_roll,
            pitch_deg=float(self.filtered_pitch),
            gyro_x_dps=self.filtered_gyro[0],
            gyro_y_dps=self.filtered_gyro[1],
            gyro_z_dps=self.filtered_gyro[2],
            gravity_x=aligned_gravity[0],
            gravity_y=aligned_gravity[1],
            gravity_z=aligned_gravity[2],
            tilt_deg=float(self.filtered_tilt),
            accel_mg=magnitude,
            data_ready=ready,
            valid=valid,
        )

    def calibrate(self, duration_s: float = 2.5, hz: float = 50.0) -> dict[str, float]:
        """Establish the level frame and gyro bias while the robot is still.

        Raw sensor axes do not have to be aligned with the trunk.  At level we
        measure the actual gravity direction, then build an orthonormal
        forward/left/up frame from the mounted sensor x-axis and that direction.
        """
        if duration_s <= 0:
            raise TuningError("calibration duration must be positive")
        gravity_vectors: list[tuple[float, float, float]] = []
        gyros: list[list[float]] = []
        magnitudes: list[float] = []
        accepted_magnitudes: list[float] = []
        statuses: list[int] = []
        read_errors: list[str] = []
        end = time.monotonic() + duration_s
        period = 1.0 / hz
        next_sample = time.monotonic()
        while time.monotonic() < end:
            try:
                gyro, accel, status, magnitude = self._raw()
            except Exception as exc:
                read_errors.append(str(exc))
            else:
                statuses.append(status)
                magnitudes.append(magnitude)
                if 20.0 <= magnitude <= 5000.0:
                    accepted_magnitudes.append(magnitude)
                    trunk_accel = rotate_quaternion(self.mount, tuple(accel))
                    gravity = projected_gravity(trunk_accel)
                    gravity_vectors.append(gravity)
                    gyros.append(gyro)
            next_sample += period
            time.sleep(max(0.0, next_sample - time.monotonic()))
        if len(gravity_vectors) < 10:
            if magnitudes:
                low = min(magnitudes)
                high = max(magnitudes)
                status_text = ", ".join(
                    f"0x{value:02x}" for value in sorted(set(statuses))
                )
                hint = ""
                if high < 300.0:
                    hint = (
                        "；|a| 看起来使用了 ±16 g 量程，"
                        "CTRL8 的 ±2 g 配置可能没有生效"
                    )
                raise TuningError(
                    "IMU 校准没有收集到足够有效样本："
                    f"合格 {len(gravity_vectors)} 个，"
                    f"|a|={low:.0f}..{high:.0f} mg，"
                    f"status={status_text or 'none'}{hint}"
                )
            detail = (
                f"；最后一次读取错误：{read_errors[-1]}"
                if read_errors
                else ""
            )
            raise TuningError(f"IMU 校准期间没有完成有效读取{detail}")

        measured_magnitude = statistics.fmean(accepted_magnitudes)
        if measured_magnitude > 20.0:
            self.mg_per_lsb *= 1000.0 / measured_magnitude
        down = normalize_vector(
            tuple(
                statistics.fmean(vector[index] for vector in gravity_vectors)
                for index in range(3)
            )
        )
        sensor_forward = rotate_quaternion(self.mount, (1.0, 0.0, 0.0))
        sensor_left_hint = rotate_quaternion(self.mount, (0.0, 1.0, 0.0))
        forward, left, up = level_frame(down, sensor_forward, sensor_left_hint)
        self.down_axis = down
        self.up_axis = up
        self.forward_axis = forward
        self.left_axis = left
        self.zero_roll_deg = 0.0
        self.zero_pitch_deg = 0.0
        self.gyro_bias_dps = [
            statistics.fmean(sample[index] for sample in gyros) for index in range(3)
        ]
        self.tuning["roll_zero_deg"] = 0.0
        self.tuning["pitch_zero_deg"] = 0.0
        self.filtered_roll = None
        self.filtered_pitch = None
        self.filtered_tilt = None
        self.last_calibration = {
            "roll_zero_deg": self.zero_roll_deg,
            "pitch_zero_deg": self.zero_pitch_deg,
            "accel_mg_per_lsb": self.mg_per_lsb,
            "down_x": down[0],
            "down_y": down[1],
            "down_z": down[2],
            "forward_x": forward[0],
            "forward_y": forward[1],
            "forward_z": forward[2],
            "left_x": left[0],
            "left_y": left[1],
            "left_z": left[2],
            "gyro_bias_x_dps": self.gyro_bias_dps[0],
            "gyro_bias_y_dps": self.gyro_bias_dps[1],
            "gyro_bias_z_dps": self.gyro_bias_dps[2],
        }
        return dict(self.last_calibration)


class SafetySupervisor:
    def __init__(self, tuning: dict[str, Any]):
        self.tuning = dict(tuning)
        self.fall_for = 0.0

    def reset(self) -> None:
        self.fall_for = 0.0

    def observe(self, sample: ImuSample, dt: float) -> SafetyVerdict:
        if not sample.valid:
            return SafetyVerdict("abort", sample.error or "IMU sample is invalid")

        roll = abs(sample.roll_deg)
        pitch = abs(sample.pitch_deg)
        tilt = abs(sample.tilt_deg)
        if roll >= float(self.tuning["abort_roll_deg"]):
            return SafetyVerdict("abort", f"roll {sample.roll_deg:+.1f} deg")
        if pitch >= float(self.tuning["abort_pitch_deg"]):
            return SafetyVerdict("abort", f"pitch {sample.pitch_deg:+.1f} deg")
        if tilt >= max(
            float(self.tuning["abort_roll_deg"]),
            float(self.tuning["abort_pitch_deg"]),
        ):
            return SafetyVerdict("abort", f"total tilt {sample.tilt_deg:.1f} deg")

        gyro = (
            math.radians(sample.gyro_x_dps),
            math.radians(sample.gyro_y_dps),
            0.0,
        )
        gravity = (sample.gravity_x, sample.gravity_y, sample.gravity_z)
        gravity_z_rate = -(gyro[0] * gravity[1] - gyro[1] * gravity[0])
        predicted_z = gravity[2] + gravity_z_rate * float(
            self.tuning["fall_lookahead_s"]
        )
        falling = (
            gravity[2] > float(self.tuning["fall_tilt_z"])
            and gravity_z_rate > 0.0
            and predicted_z > float(self.tuning["fall_predicted_z"])
        )
        if falling:
            self.fall_for += dt
        else:
            self.fall_for = 0.0
        if self.fall_for >= float(self.tuning["fall_debounce_s"]):
            return SafetyVerdict(
                "abort",
                f"fall predicted (gravity_z {gravity[2]:.2f}, "
                f"rate {gravity_z_rate:+.2f}/s)",
                gravity_z_rate,
                predicted_z,
            )
        if roll >= float(self.tuning["warn_roll_deg"]):
            return SafetyVerdict(
                "warn",
                f"roll warning {sample.roll_deg:+.1f} deg",
                gravity_z_rate,
                predicted_z,
            )
        if pitch >= float(self.tuning["warn_pitch_deg"]):
            return SafetyVerdict(
                "warn",
                f"pitch warning {sample.pitch_deg:+.1f} deg",
                gravity_z_rate,
                predicted_z,
            )
        if tilt >= min(
            float(self.tuning["warn_roll_deg"]),
            float(self.tuning["warn_pitch_deg"]),
        ):
            return SafetyVerdict(
                "warn",
                f"tilt warning {sample.tilt_deg:.1f} deg",
                gravity_z_rate,
                predicted_z,
            )
        return SafetyVerdict("ok", "", gravity_z_rate, predicted_z)


def operator_safety_verdict(
    sample: ImuSample,
    tuning: dict[str, Any],
    supervised: SafetyVerdict,
) -> SafetyVerdict:
    """Keep IMU out of the open-loop abort path unless explicitly enabled."""
    if tuning.get("imu_safety_enabled", False):
        return supervised
    return SafetyVerdict(
        "monitor" if sample.valid else "unavailable",
        "" if sample.valid else sample.error,
        supervised.gravity_z_rate,
        supervised.predicted_z,
    )


def correction_target(
    sample: ImuSample,
    tuning: dict[str, Any],
    previous_roll: float,
    previous_pitch: float,
    dt: float,
    phase: str,
) -> tuple[float, float]:
    """Return limited roll/pitch correction increments in degrees."""
    if not tuning.get("feedback_enabled") or not sample.valid:
        return 0.0, 0.0

    roll_error = float(tuning["roll_target_deg"]) - sample.roll_deg
    roll_raw = (
        float(tuning["roll_kp"]) * roll_error
        - float(tuning["roll_kd"]) * sample.gyro_x_dps
    )
    roll_raw = clamp(
        roll_raw,
        -float(tuning["roll_correction_limit_deg"]),
        float(tuning["roll_correction_limit_deg"]),
    )
    max_roll_step = float(tuning["roll_correction_rate_dps"]) * dt
    roll = previous_roll + clamp(
        roll_raw - previous_roll, -max_roll_step, max_roll_step
    )

    # Pitch correction can disturb the swing foot, so it is only enabled in
    # loaded/double-support phases. Roll correction remains phase-wide.
    pitch = 0.0
    if phase in NON_SWING_STABLE_PHASES:
        pitch_error = float(tuning["pitch_target_deg"]) - sample.pitch_deg
        pitch_raw = (
            float(tuning["pitch_kp"]) * pitch_error
            - float(tuning["pitch_kd"]) * sample.gyro_y_dps
        )
        pitch_raw = clamp(
            pitch_raw,
            -float(tuning["pitch_correction_limit_deg"]),
            float(tuning["pitch_correction_limit_deg"]),
        )
        max_pitch_step = float(tuning["pitch_correction_rate_dps"]) * dt
        pitch = previous_pitch + clamp(
            pitch_raw - previous_pitch, -max_pitch_step, max_pitch_step
        )
    return roll, pitch


class TuningController:
    """One worker owns both the servo and IMU buses during operation."""

    def __init__(self, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir or Path(__file__).resolve().parent)
        self.config = load_tuning_config(self.base_dir / "gait.json")
        self.config["hardware"]["gait"] = str(self.base_dir / "gait.json")
        self.bus: hw.ScsBus | None = None
        self.duck: hw.Duck | None = None
        self.imu: Lsm6dsv16x | None = None
        self.supervisor: SafetySupervisor | None = None
        self.home_ticks: list[int] | None = None
        self.stop_event = threading.Event()
        self.shutdown_event = threading.Event()
        self.commands: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=20)
        self.lock = threading.RLock()
        self.history: deque[dict[str, Any]] = deque(maxlen=400)
        self.events: deque[dict[str, Any]] = deque(maxlen=80)
        self.last_sample = ImuSample(time.monotonic(), valid=False, error="not connected")
        self.last_verdict = SafetyVerdict("ok")
        self.roll_correction = 0.0
        self.pitch_correction = 0.0
        self.session_peak_roll = 0.0
        self.session_peak_pitch = 0.0
        self.last_tick = time.monotonic()
        self.last_log_flush = 0.0
        self.status: dict[str, Any] = {
            "connected": False,
            "busy": False,
            "action": "",
            "phase": "offline",
            "message": "未连接。连接前请停止 robotd。",
            "cycle": 0,
            "cycles_requested": 0,
            "safety": "unknown",
            "safety_reason": "",
            "config": copy.deepcopy(self.config),
            "config_revision": 0,
            "axis_probe": [],
            "servo_limits": [],
            "log_path": "",
        }
        self.log_path = self.base_dir / "logs" / (
            "tune-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".csv"
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_path.open("w", newline="", encoding="utf-8")
        self.log_writer = csv.writer(self.log_file)
        self.log_writer.writerow(
            [
                "t",
                "phase",
                "cycle",
                "roll_deg",
                "pitch_deg",
                "gyro_x_dps",
                "gyro_y_dps",
                "gyro_z_dps",
                "correction_roll_deg",
                "correction_pitch_deg",
                "gravity_x",
                "gravity_y",
                "gravity_z",
                "safety",
                "safety_reason",
            ]
        )
        self.log_file.flush()
        with self.lock:
            self.status["log_path"] = str(self.log_path)
        self.worker = threading.Thread(target=self._worker_loop, name="duck-tuner", daemon=True)
        self.worker.start()

    def _event(self, message: str, level: str = "info") -> None:
        entry = {
            "t": time.time(),
            "time": datetime.now().strftime("%H:%M:%S"),
            "level": level,
            "message": message,
        }
        with self.lock:
            self.events.appendleft(entry)
            self.status["message"] = message

    def _set_status(self, **values: Any) -> None:
        with self.lock:
            self.status.update(values)

    def _config_snapshot(self) -> dict[str, Any]:
        with self.lock:
            return copy.deepcopy(self.config)

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            status = copy.deepcopy(self.status)
            status["config"] = copy.deepcopy(self.config)
            history = list(self.history)
            events = list(self.events)
            status["latest"] = {
                "roll_deg": round(self.last_sample.roll_deg, 3),
                "pitch_deg": round(self.last_sample.pitch_deg, 3),
                "tilt_deg": round(self.last_sample.tilt_deg, 3),
                "gyro_x_dps": round(self.last_sample.gyro_x_dps, 3),
                "gyro_y_dps": round(self.last_sample.gyro_y_dps, 3),
                "gyro_z_dps": round(self.last_sample.gyro_z_dps, 3),
                "accel_mg": round(self.last_sample.accel_mg, 1),
                "valid": self.last_sample.valid,
                "error": self.last_sample.error,
                "gravity_z_rate": round(self.last_verdict.gravity_z_rate, 4),
                "predicted_gravity_z": round(self.last_verdict.predicted_z, 4),
            }
            status["correction"] = {
                "roll_deg": round(self.roll_correction, 3),
                "pitch_deg": round(self.pitch_correction, 3),
            }
            status["peaks"] = {
                "roll_deg": round(self.session_peak_roll, 2),
                "pitch_deg": round(self.session_peak_pitch, 2),
            }
            status["tracking"] = copy.deepcopy(
                self.status.get(
                    "tracking",
                    {"max_error_deg": 0.0, "phase": "", "joint": ""},
                )
            )
            status["history"] = history[-240:]
            status["events"] = events[:30]
            return status

    def update_config(self, patch: dict[str, Any], persist: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.status["busy"]:
                raise TuningError("cannot change parameters while an action is running")
            merged = copy.deepcopy(self.config)
            for section in ("gait", "tuning", "hardware"):
                values = patch.get(section)
                if isinstance(values, dict):
                    merged[section].update(values)
            self.config = validate_config(merged)
            if self.imu is not None:
                self.imu.tuning.update(self.config["tuning"])
                self.imu.zero_roll_deg = self.config["tuning"]["roll_zero_deg"]
                self.imu.zero_pitch_deg = self.config["tuning"]["pitch_zero_deg"]
                self.imu.mount = effective_imu_mount(self.config["hardware"])
            self.supervisor = SafetySupervisor(self.config["tuning"])
            self.status["config_revision"] = int(
                self.status.get("config_revision", 0)
            ) + 1
        if persist:
            return self.save_config()
        self._event("Parameters applied to the next motion")
        return copy.deepcopy(self.config)

    def save_config(self, filename: str = "tuned_gait.json") -> dict[str, Any]:
        safe_name = Path(filename).name
        if not safe_name.endswith(".json"):
            safe_name += ".json"
        target = self.base_dir / safe_name
        temporary = target.with_suffix(".json.tmp")
        with self.lock:
            payload = copy.deepcopy(self.config)
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)
        self._event(f"Saved tuning configuration to {target}")
        return {"path": str(target), "config": payload}

    def submit(self, command: dict[str, Any]) -> None:
        name = str(command.get("command") or "")
        if name == "stop":
            self.stop_event.set()
            self._event("Stop requested; holding the current pose next tick", "warning")
            return
        with self.lock:
            if self.status["busy"]:
                if name == "relax":
                    self.stop_event.set()
                    try:
                        self.commands.put_nowait(command)
                    except queue.Full as exc:
                        raise TuningError("command queue is full") from exc
                    self._event(
                        "Relax queued after the current action stops",
                        "warning",
                    )
                    return
                raise TuningError("another action is already running")
            self.status["busy"] = True
            self.status["action"] = name
        if name == "relax":
            self.stop_event.set()
        else:
            self.stop_event.clear()
        try:
            self.commands.put_nowait(command)
        except queue.Full as exc:
            with self.lock:
                self.status["busy"] = False
                self.status["action"] = ""
            raise TuningError("command queue is full") from exc

    def _worker_loop(self) -> None:
        while not self.shutdown_event.is_set():
            try:
                command = self.commands.get(timeout=0.05)
            except queue.Empty:
                self._idle_sample()
                continue
            with self.lock:
                self.status["busy"] = True
                self.status["action"] = str(command.get("command") or "")
            try:
                self._execute(command)
            except MotionStopped as exc:
                level = "warning" if isinstance(exc, SafetyAbort) else "info"
                self._event(str(exc), level)
                self._safe_hold()
            except Exception as exc:
                self._event(f"ERROR: {exc}", "error")
                self._safe_hold()
            finally:
                with self.lock:
                    self.status["busy"] = False
                    self.status["action"] = ""
                    self.status["phase"] = "idle" if self.status["connected"] else "offline"

    def _execute(self, command: dict[str, Any]) -> None:
        name = str(command.get("command") or "")
        if name == "connect":
            self._connect(command)
        elif name == "calibrate_imu":
            self._calibrate_imu()
        elif name in {"home", "stand"}:
            self._go_home()
        elif name == "crouch":
            self._go_crouch()
        elif name == "balance":
            self._balance(str(command.get("side") or "left"))
        elif name == "axis_probe":
            self._axis_probe()
        elif name == "step":
            self._walk(1)
        elif name == "walk":
            cycles = int(command.get("cycles") or 0)
            self._walk(cycles)
        elif name == "relax":
            self._relax()
        else:
            raise TuningError(f"unknown command {name!r}")

    def _idle_sample(self) -> None:
        if self.imu is None:
            return
        now = time.monotonic()
        dt = clamp(now - self.last_tick, 0.001, 0.1)
        self.last_tick = now
        sample = self.imu.sample(dt)
        tuning = self._config_snapshot()["tuning"]
        if self.supervisor is None:
            self.supervisor = SafetySupervisor(tuning)
        verdict = self.supervisor.observe(sample, dt)
        verdict = operator_safety_verdict(sample, tuning, verdict)
        self.last_sample = sample
        self.last_verdict = verdict
        self._record(sample, verdict, "idle", 0, 0.0, 0.0)

    def _open_hardware(self, config: dict[str, Any], command: dict[str, Any]) -> None:
        if self.duck is not None:
            raise TuningError("hardware is already connected")
        if robotd_is_active():
            raise TuningError(
                "robotd 仍在运行，会与本调参台同时写舵机。"
                "请先执行 sudo systemctl stop robotd，再连接。"
            )
        hardware = config["hardware"]
        serial_port = str(command.get("serial") or hardware["serial"] or "")
        scs_path = str(command.get("scs") or hardware["scs"])
        gait_path = str(command.get("gait") or hardware["gait"])
        imu_bus = str(command.get("imu_bus") or hardware["imu_bus"])
        imu_address = int(command.get("imu_address") or hardware["imu_address"])

        if gait_path:
            loaded = load_tuning_config(gait_path)
            # Keep the UI's already edited gauge parameters unless a new source
            # file was explicitly supplied.
            if Path(gait_path).resolve() != Path(hardware["gait"]).resolve():
                config = loaded
        if config["hardware"]["imu_use_mount"]:
            mount = load_imu_mount_from_scs(scs_path)
            if mount is not None:
                config["hardware"]["imu_mount"] = mount
        else:
            # Direct OUTX_L_G/OUTX_L_A reads from watch_imu.py already use the
            # sensor frame that was calibrated on this robot. The SCS mount
            # quaternion belongs to the board's fused quaternion path and must
            # not be applied a second time here.
            config["hardware"]["imu_mount"] = [1.0, 0.0, 0.0, 0.0]
        with self.lock:
            self.config = validate_config(config)
        calibration, configured_baud = hw.load_calibration(scs_path)
        servo_kp, servo_kd, mouth_kp = load_servo_gains(scs_path)
        baud = int(command.get("baud") or configured_baud)
        port = hw.find_port(serial_port or None)
        self._event(f"Opening servo bus {port} at {baud} baud")
        self.bus = hw.ScsBus(port, baud)
        try:
            fcntl = importlib.import_module("fcntl")
            fcntl.flock(self.bus.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # TIOCEXCL prevents another ordinary open while this tuner owns the
            # UART. It is especially important on boards where robotd is on a
            # restart timer.
            fcntl.ioctl(self.bus.fd, 0x540C)
        except (ImportError, OSError) as exc:
            self.bus.close()
            self.bus = None
            raise TuningError(
                f"cannot take exclusive ownership of servo serial {port}: {exc}; "
                "stop robotd and close other tuner/robot-control processes"
            ) from exc
        try:
            self.duck = hw.Duck(self.bus, calibration, dict(config["gait"]))
            try:
                self.imu = Lsm6dsv16x(
                    imu_bus,
                    imu_address,
                    config["tuning"],
                    config["hardware"]["imu_mount"],
                )
            except TuningError:
                if config["tuning"]["imu_required"]:
                    raise
                self.imu = None
                self._event(
                    "IMU unavailable; continuing without IMU protection",
                    "warning",
                )
            self.supervisor = SafetySupervisor(config["tuning"])
            present = self.duck.survey(verbose=False)
            with self.lock:
                self.status["servo_limits"] = [
                    {
                        "joint": hw.JOINT_NAMES[index],
                        "id": hw.JOINT_IDS[index],
                        "low": calibration[index].low,
                        "high": calibration[index].high,
                    }
                    for index in range(15)
                ]
            # Position-control gains live in servo RAM and are not part of the
            # goal-position write. Without these writes a perfectly valid target
            # can produce only a small, soft movement.
            for index, servo_id in enumerate(hw.JOINT_IDS):
                gains = bytes(
                    [mouth_kp if index == 9 else servo_kp, servo_kd]
                )
                self.bus.write_and_verify(servo_id, 50, gains)
            self._event(
                f"Servo RAM gains applied: kp={servo_kp}, "
                f"kd={servo_kd}, mouth_kp={mouth_kp}"
            )
            self.duck.energize_without_jump(present)
            self.duck.upper_hold_ticks = None
            target = self.duck.angles_to_ticks(hw.HOME_RAD)
            self._ramp_ticks(
                present,
                target,
                float(config["gait"]["stand_ramp_s"]),
                "home",
                enforce_safety=False,
            )
            self.duck.upper_hold_ticks = target[:]
            self.home_ticks = target[:]
        except Exception:
            self._close_hardware()
            raise
        with self.lock:
            config["hardware"].update(
                {
                    "serial": port,
                    "scs": scs_path,
                    "gait": gait_path,
                    "imu_bus": imu_bus,
                    "imu_address": imu_address,
                }
            )
            self.config = validate_config(config)
            self.status["config"] = copy.deepcopy(self.config)
            self.status["config_revision"] = int(
                self.status.get("config_revision", 0)
            ) + 1
            self.status["connected"] = True
            self.status["phase"] = "home"
        self._event("Connected. Servo bus and IMU are owned by this process.")

    def _connect(self, command: dict[str, Any]) -> None:
        config = self._config_snapshot()
        self._open_hardware(config, command)

    def _close_hardware(self) -> None:
        if self.imu is not None:
            self.imu.close()
            self.imu = None
        if self.bus is not None:
            self.bus.close()
            self.bus = None
        self.duck = None
        self.home_ticks = None
        with self.lock:
            self.status["connected"] = False

    def _require_hardware(self) -> tuple[hw.Duck, dict[str, Any], dict[str, Any]]:
        if self.duck is None or self.bus is None:
            raise TuningError("connect and home the robot first")
        config = self._config_snapshot()
        if config["tuning"]["imu_required"] and self.imu is None:
            raise TuningError("IMU is required but not open")
        self.duck.gait = dict(config["gait"])
        return self.duck, config["gait"], config["tuning"]

    def _read_imu(
        self, phase: str, enforce_safety: bool = True
    ) -> tuple[ImuSample, SafetyVerdict, float]:
        now = time.monotonic()
        dt = clamp(now - self.last_tick, 0.001, 0.10)
        self.last_tick = now
        tuning = self._config_snapshot()["tuning"]
        if self.imu is None:
            sample = ImuSample(now, valid=False, error="IMU not connected")
            verdict = SafetyVerdict("abort", sample.error)
        else:
            sample = self.imu.sample(dt)
            if self.supervisor is None:
                self.supervisor = SafetySupervisor(tuning)
            verdict = self.supervisor.observe(sample, dt)
        verdict = operator_safety_verdict(sample, tuning, verdict)
        self.last_sample = sample
        self.last_verdict = verdict
        with self.lock:
            self.session_peak_roll = max(self.session_peak_roll, abs(sample.roll_deg))
            self.session_peak_pitch = max(
                self.session_peak_pitch, abs(sample.pitch_deg)
            )
        if self.stop_event.is_set():
            raise MotionStopped("Stopped by operator")
        if (
            enforce_safety
            and tuning["imu_required"]
            and tuning["imu_safety_enabled"]
        ):
            if verdict.level == "abort":
                raise SafetyAbort(
                    f"安全中止（{phase}）：{verdict.reason}；"
                    f"Roll={sample.roll_deg:+.1f}°，"
                    f"Pitch={sample.pitch_deg:+.1f}°，"
                    f"总倾角={sample.tilt_deg:.1f}°"
                )
        return sample, verdict, dt

    def _record(
        self,
        sample: ImuSample,
        verdict: SafetyVerdict,
        phase: str,
        cycle: int,
        roll_correction: float,
        pitch_correction: float,
    ) -> None:
        point = {
            "t": round(sample.t, 4),
            "roll": round(sample.roll_deg, 3),
            "pitch": round(sample.pitch_deg, 3),
            "gx": round(sample.gyro_x_dps, 3),
            "gy": round(sample.gyro_y_dps, 3),
            "gz": round(sample.gyro_z_dps, 3),
            "corr": round(roll_correction, 3),
            "phase": phase,
        }
        with self.lock:
            self.history.append(point)
            self.status["phase"] = phase
            self.status["cycle"] = cycle
            self.status["safety"] = verdict.level
            self.status["safety_reason"] = verdict.reason
        self.log_writer.writerow(
            [
                f"{sample.t:.6f}",
                phase,
                cycle,
                f"{sample.roll_deg:.4f}",
                f"{sample.pitch_deg:.4f}",
                f"{sample.gyro_x_dps:.4f}",
                f"{sample.gyro_y_dps:.4f}",
                f"{sample.gyro_z_dps:.4f}",
                f"{roll_correction:.4f}",
                f"{pitch_correction:.4f}",
                f"{sample.gravity_x:.5f}",
                f"{sample.gravity_y:.5f}",
                f"{sample.gravity_z:.5f}",
                verdict.level,
                verdict.reason,
            ]
        )
        now = time.monotonic()
        if now - self.last_log_flush >= 1.0:
            self.log_file.flush()
            self.last_log_flush = now

    def _apply_pose_correction(
        self,
        pose: list[float],
        sample: ImuSample,
        tuning: dict[str, Any],
        phase: str,
        dt: float,
    ) -> tuple[list[float], float, float]:
        roll, pitch = correction_target(
            sample,
            tuning,
            self.roll_correction,
            self.pitch_correction,
            dt,
            phase,
        )
        self.roll_correction = roll
        self.pitch_correction = pitch
        adjusted = pose[:]
        roll_radians = math.radians(roll)
        pitch_radians = math.radians(pitch)
        adjusted[1] += roll_radians
        adjusted[11] += roll_radians
        if abs(pitch) > 0.0:
            adjusted[2] += pitch_radians
            adjusted[4] -= pitch_radians
            adjusted[12] -= pitch_radians
            adjusted[14] += pitch_radians
        return adjusted, roll, pitch

    def _send_pose(
        self,
        pose: list[float],
        sample: ImuSample,
        tuning: dict[str, Any],
        phase: str,
        cycle: int,
        dt: float,
    ) -> list[int]:
        assert self.duck is not None
        adjusted, roll, pitch = self._apply_pose_correction(
            pose, sample, tuning, phase, dt
        )
        ticks = self.duck.angles_to_ticks(adjusted)
        self.duck.send_ticks(ticks)
        verdict = self.last_verdict
        self._record(sample, verdict, phase, cycle, roll, pitch)
        return ticks

    def _ramp_ticks(
        self,
        start: list[int],
        end: list[int],
        duration: float,
        phase: str,
        enforce_safety: bool,
    ) -> list[int]:
        assert self.duck is not None
        gait = self._config_snapshot()["gait"]
        hz = float(gait["loop_hz"])
        frames = max(1, round(duration * hz))
        period = 1.0 / hz
        next_tick = time.monotonic()
        current = start[:]
        for index in range(frames + 1):
            sample, _, dt = self._read_imu(phase, enforce_safety)
            amount = smoothstep(index / frames)
            current = [
                round(a + (b - a) * amount) for a, b in zip(start, end)
            ]
            self.duck.send_ticks(current)
            self._record(sample, self.last_verdict, phase, 0, 0.0, 0.0)
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))
        return current

    def _hold_ticks(
        self, ticks: list[int], duration: float, phase: str, cycle: int
    ) -> None:
        assert self.duck is not None
        gait = self._config_snapshot()["gait"]
        hz = float(gait["loop_hz"])
        frames = max(1, round(duration * hz))
        period = 1.0 / hz
        next_tick = time.monotonic()
        for _ in range(frames):
            sample, _, _ = self._read_imu(phase)
            self.duck.send_ticks(ticks)
            self._record(sample, self.last_verdict, phase, cycle, 0.0, 0.0)
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))

    def _hold_and_measure(
        self, ticks: list[int], duration: float, phase: str
    ) -> tuple[float, float]:
        """Hold a pose and return mean attitude after the first 350 ms settle."""
        assert self.duck is not None
        gait = self._config_snapshot()["gait"]
        hz = float(gait["loop_hz"])
        frames = max(1, round(duration * hz))
        period = 1.0 / hz
        next_tick = time.monotonic()
        started = time.monotonic()
        rolls: list[float] = []
        pitches: list[float] = []
        for _ in range(frames):
            sample, _, _ = self._read_imu(phase)
            self.duck.send_ticks(ticks)
            self._record(sample, self.last_verdict, phase, 0, 0.0, 0.0)
            if time.monotonic() - started >= 0.35:
                rolls.append(sample.roll_deg)
                pitches.append(sample.pitch_deg)
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))
        return statistics.fmean(rolls), statistics.fmean(pitches)

    def _verify_tracking(
        self,
        target: list[int],
        phase: str,
        measured: list[int] | None = None,
    ) -> list[int]:
        """Read every joint and expose the worst tracking error to the UI."""
        assert self.duck is not None
        if measured is None:
            measured = self.duck.read_positions()
        errors = [
            abs(actual - wanted) * 360.0 / hw.COUNTS_PER_REV
            for wanted, actual in zip(target, measured)
        ]
        worst_index = max(range(len(errors)), key=errors.__getitem__)
        worst = errors[worst_index]
        with self.lock:
            self.status["tracking"] = {
                "max_error_deg": round(worst, 2),
                "phase": phase,
                "joint": hw.JOINT_NAMES[worst_index],
            }
        maximum = float(self._config_snapshot()["gait"]["max_tracking_error_deg"])
        bad = [(hw.JOINT_NAMES[i], errors[i]) for i in hw.LEG_INDICES if errors[i] > maximum]
        if bad:
            detail = ", ".join(f"{name} {error:.1f}deg" for name, error in bad)
            raise SafetyAbort(f"tracking abort after {phase}: {detail}")
        return measured

    def _go_home(self) -> None:
        duck, gait, _ = self._require_hardware()
        current = duck.read_positions()
        target = duck.angles_to_ticks(hw.HOME_RAD)
        duck.upper_hold_ticks = None
        self._ramp_ticks(
            current, target, float(gait["stand_ramp_s"]), "home", False
        )
        duck.upper_hold_ticks = target[:]
        self.home_ticks = target[:]
        self._event("At calibrated home pose")

    def _go_crouch(self) -> None:
        duck, gait, _ = self._require_hardware()
        self._event(
            "进入蹲伏准备姿态：两侧膝盖会同时弯曲，这是准备动作。"
        )
        current = duck.read_positions()
        target = duck.angles_to_ticks(duck.crouch_pose())
        # A previous stop/fault may have changed the held upper-body pose to the
        # measured stopping pose. Unlock it before moving back toward HOME, then
        # relock after the ramp completes.
        duck.upper_hold_ticks = None
        self._ramp_ticks(
            current, target, float(gait["crouch_ramp_s"]), "crouch", True
        )
        duck.upper_hold_ticks = target[:]
        self._hold_ticks(target, float(gait["phase_settle_s"]), "crouch", 0)
        self._verify_tracking(target, "crouch")
        self._event("Crouch pose reached and held")

    def _prepare_crouch(self) -> list[int]:
        duck, gait, _ = self._require_hardware()
        current = duck.read_positions()
        target = duck.angles_to_ticks(duck.crouch_pose())
        distance_deg = max(
            abs(actual - wanted) * 360.0 / hw.COUNTS_PER_REV
            for actual, wanted in zip(current, target)
        )
        if distance_deg <= 0.5:
            duck.upper_hold_ticks = target[:]
            return target
        self._event(
            "进入蹲伏准备姿态：两侧膝盖会同时弯曲；"
            "等相位进入 balance-* 后才是左右移重心。",
            "warning",
        )
        duck.upper_hold_ticks = None
        self._ramp_ticks(
            current, target, float(gait["crouch_ramp_s"]), "crouch", True
        )
        duck.upper_hold_ticks = target[:]
        self._hold_ticks(target, float(gait["phase_settle_s"]), "crouch", 0)
        if self._config_snapshot()["tuning"]["verify_each_phase"]:
            self._verify_tracking(target, "crouch")
        return target

    def _adjust_roll_ticks(
        self, base_ticks: list[int], offsets_radians: dict[int, float]
    ) -> list[int]:
        """Change only the requested hip-roll targets from the current pose."""
        assert self.duck is not None
        adjusted = base_ticks[:]
        for index, delta in offsets_radians.items():
            calibration = self.duck.cal[index]
            current_angle = (
                (base_ticks[index] - calibration.zero)
                / calibration.direction
                * hw.RAD_PER_COUNT
            )
            adjusted[index] = self.duck.ticks_for(index, current_angle + delta)
        return adjusted

    def _balance(self, side: str) -> None:
        if side not in {"left", "right"}:
            raise TuningError("balance side must be left or right")
        duck, gait, _ = self._require_hardware()
        base_ticks = duck.read_positions()
        with self.lock:
            self.session_peak_roll = 0.0
            self.session_peak_pitch = 0.0
        delta = math.radians(
            float(gait["lateral_deg"]) * float(gait["lateral_sign"])
        )
        if side == "right":
            delta = -delta
        right_delta = delta * float(
            gait.get("right_roll_lateral_sign", 1)
        )
        offsets = {1: delta} if side == "left" else {11: right_delta}
        shifted = self._adjust_roll_ticks(base_ticks, offsets)
        self._event(
            f"{side} 移重心测试：髋 roll 目标 tick "
            f"L {base_ticks[1]}→{shifted[1]}，"
            f"R {base_ticks[11]}→{shifted[11]}；"
            "其他关节目标保持不变。"
        )
        self._ramp_ticks(base_ticks, shifted, 0.8, f"balance-{side}", True)
        # Hold long enough to slide a sheet of paper under the unloaded foot
        # or observe the IMU graph without relying on a fleeting motion.
        self._hold_ticks(
            shifted,
            float(gait["balance_hold_s"]),
            f"balance-{side}",
            0,
        )
        measured = duck.read_positions()
        target_roll_deg = {
            index: (shifted[index] - base_ticks[index])
            / duck.cal[index].direction
            * math.degrees(hw.RAD_PER_COUNT)
            for index in (1, 11)
        }
        actual_roll_deg = {
            index: (measured[index] - base_ticks[index])
            / duck.cal[index].direction
            * math.degrees(hw.RAD_PER_COUNT)
            for index in (1, 11)
        }
        self._event(
            f"髋 roll 实际变化：左 {actual_roll_deg[1]:+.1f}°"
            f"（目标 {target_roll_deg[1]:+.1f}°），"
            f"右 {actual_roll_deg[11]:+.1f}°"
            f"（目标 {target_roll_deg[11]:+.1f}°）"
        )
        if any(
            abs(target_roll_deg[index]) > 0.5
            and abs(actual_roll_deg[index])
            < abs(target_roll_deg[index]) * 0.2
            for index in (1, 11)
        ):
            self._event(
                "髋 roll 目标已发送，但实测变化不足目标的 20%。"
                "检查 kp/kd、负载、卡阻和舵机限位，不要继续加大参数。",
                "warning",
            )
        self._verify_tracking(
            shifted,
            f"balance-{side}",
            measured=measured,
        )
        self._ramp_ticks(shifted, base_ticks, 0.8, f"balance-{side}", True)
        with self.lock:
            peak_roll = self.session_peak_roll
            peak_pitch = self.session_peak_pitch
        self._event(
            f"{side} 移重心：最大 Roll {peak_roll:.1f}°，"
            f"最大 Pitch {peak_pitch:.1f}°"
        )
        if peak_pitch > 2.0 and peak_pitch > peak_roll * 1.2:
            self._event(
                "左右移重心时 Pitch 明显大于 Roll。先检查 IMU 安装四元数、"
                "髋 roll 方向和机械轴映射，不要继续增大 lateral_deg。",
                "warning",
            )

    def _axis_probe(self) -> None:
        """Compare single-joint, same-sign, and opposite-sign roll commands."""
        duck, _, _ = self._require_hardware()
        if self.imu is None:
            raise TuningError("侧向轴诊断需要 IMU")
        base_ticks = duck.read_positions()
        with self.lock:
            self.session_peak_roll = 0.0
            self.session_peak_pitch = 0.0
            self.status["axis_probe"] = []
        baseline_roll, baseline_pitch = self._hold_and_measure(
            base_ticks, 0.6, "axis-baseline"
        )
        amount = math.radians(2.0)
        patterns = [
            ("left only +2", {1: amount}),
            ("right only +2", {11: amount}),
            ("same + / +", {1: amount, 11: amount}),
            ("opposite + / -", {1: amount, 11: -amount}),
        ]
        results: list[dict[str, Any]] = []
        for label, offsets in patterns:
            target_ticks = self._adjust_roll_ticks(base_ticks, offsets)
            phase = "axis-" + label.replace(" ", "-")
            self._ramp_ticks(base_ticks, target_ticks, 0.55, phase, True)
            roll, pitch = self._hold_and_measure(target_ticks, 1.15, phase)
            self._ramp_ticks(target_ticks, base_ticks, 0.55, phase + "-return", True)
            delta_roll = roll - baseline_roll
            delta_pitch = pitch - baseline_pitch
            if abs(delta_roll) > max(0.7, abs(delta_pitch) * 1.25):
                verdict = "侧向变化为主"
            elif abs(delta_pitch) > max(0.7, abs(delta_roll) * 1.25):
                verdict = "前后倾为主"
            else:
                verdict = "侧向/前后混合"
            result = {
                "test": label,
                "roll": round(roll, 2),
                "pitch": round(pitch, 2),
                "delta_roll": round(delta_roll, 2),
                "delta_pitch": round(delta_pitch, 2),
                "verdict": verdict,
            }
            results.append(result)
            with self.lock:
                self.status["axis_probe"] = copy.deepcopy(results)
            self._event(
                f"{label}: ΔRoll {delta_roll:+.1f}°，"
                f"ΔPitch {delta_pitch:+.1f}° — {verdict}"
            )
        self._event("侧向轴诊断完成，已回到蹲伏姿态。")

    def _walk(self, cycles: int) -> None:
        """Run one or more gait cycles. ``cycles <= 0`` means until stopped."""
        duck, gait, tuning = self._require_hardware()
        if cycles < 0:
            raise TuningError("cycles must be zero or positive")
        self.stop_event.clear()
        self.roll_correction = 0.0
        self.pitch_correction = 0.0
        with self.lock:
            self.session_peak_roll = 0.0
            self.session_peak_pitch = 0.0
            self.status["cycles_requested"] = cycles
        current_ticks = self._prepare_crouch()
        frames = duck.gait_keyframes()
        ready_pose = frames[0][1]
        ready_ticks = duck.angles_to_ticks(ready_pose)
        if current_ticks != ready_ticks:
            self._ramp_ticks(
                current_ticks,
                ready_ticks,
                float(gait["push_move_s"]),
                "ready",
                True,
            )
            self._hold_ticks(ready_ticks, float(gait["phase_settle_s"]), "ready", 0)

        cycle = 0
        while cycles <= 0 or cycle < cycles:
            cycle += 1
            self._event(f"Starting gait cycle {cycle}")
            for phase, pose in frames[1:]:
                if self.stop_event.is_set():
                    raise MotionStopped("Stopped by operator")
                if (
                    tuning["gate_before_swing"]
                    and phase in {"swing-right", "swing-left"}
                ):
                    self._wait_for_swing_gate(phase, ready_pose, tuning, cycle)
                duration = (
                    float(gait["push_move_s"])
                    if phase in {"swing-right", "swing-left", "advance-body"}
                    else float(gait["phase_move_s"])
                )
                target_ticks = self._run_pose_motion(
                    ready_pose, pose, duration, phase, tuning, cycle, gait
                )
                self._run_pose_motion(
                    pose,
                    pose,
                    float(gait["phase_settle_s"]),
                    phase,
                    tuning,
                    cycle,
                    gait,
                )
                if tuning["verify_each_phase"]:
                    self._verify_tracking(target_ticks, phase)
                ready_pose = pose
        final_ticks = duck.angles_to_ticks(ready_pose)
        self._hold_ticks(
            final_ticks, float(gait["phase_settle_s"]), "advance-body", cycle
        )
        self._event(f"Completed {cycle} gait cycle(s); holding final pose")

    def _wait_for_swing_gate(
        self,
        phase: str,
        pose: list[float],
        tuning: dict[str, Any],
        cycle: int,
    ) -> None:
        assert self.duck is not None
        gait = self._config_snapshot()["gait"]
        hz = float(gait["loop_hz"])
        period = 1.0 / hz
        started = time.monotonic()
        last_stable = started
        next_tick = started
        while True:
            sample, verdict, dt = self._read_imu(phase)
            stable = (
                verdict.level == "ok"
                and abs(sample.roll_deg) <= float(tuning["gate_roll_deg"])
                and abs(sample.gyro_x_dps) <= float(tuning["gate_rate_dps"])
            )
            if stable:
                last_stable = time.monotonic()
            adjusted, roll, pitch = self._apply_pose_correction(
                pose, sample, tuning, phase, dt
            )
            assert self.duck is not None
            self.duck.send_ticks(self.duck.angles_to_ticks(adjusted))
            self._record(sample, verdict, phase + "-gate", cycle, roll, pitch)
            if (
                stable
                and time.monotonic() - last_stable >= float(tuning["gate_hold_s"])
            ):
                return
            if time.monotonic() - started >= float(tuning["gate_timeout_s"]):
                raise SafetyAbort(
                    f"swing gate timeout for {phase}: roll {sample.roll_deg:+.1f} deg, "
                    f"rate {sample.gyro_x_dps:+.1f} dps"
                )
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))

    def _run_pose_motion(
        self,
        start: list[float],
        end: list[float],
        duration: float,
        phase: str,
        tuning: dict[str, Any],
        cycle: int,
        gait: dict[str, Any],
    ) -> list[int]:
        assert self.duck is not None
        hz = float(gait["loop_hz"])
        frames = max(1, round(duration * hz))
        period = 1.0 / hz
        next_tick = time.monotonic()
        last_ticks: list[int] = []
        for index in range(frames + 1):
            sample, _, dt = self._read_imu(phase)
            amount = smoothstep(index / frames)
            pose = range_at(start, end, amount)
            last_ticks = self._send_pose(
                pose, sample, tuning, phase, cycle, dt
            )
            next_tick += period
            time.sleep(max(0.0, next_tick - time.monotonic()))
        return last_ticks

    def _calibrate_imu(self) -> None:
        if self.imu is None:
            raise TuningError("IMU is not connected")
        if self.duck is None:
            raise TuningError("robot must be connected and standing still")
        self.stop_event.clear()
        self._event("Calibrating IMU; hold the robot still and level", "warning")
        result = self.imu.calibrate(2.5, 50.0)
        with self.lock:
            self.config["tuning"]["roll_zero_deg"] = result["roll_zero_deg"]
            self.config["tuning"]["pitch_zero_deg"] = result["pitch_zero_deg"]
            self.status["config"] = copy.deepcopy(self.config)
            self.status["config_revision"] = int(
                self.status.get("config_revision", 0)
            ) + 1
        self._event(
            "IMU calibrated: roll zero {roll_zero_deg:+.2f} deg, "
            "pitch zero {pitch_zero_deg:+.2f} deg".format(**result)
        )

    def _relax(self) -> None:
        if self.duck is None:
            raise TuningError("robot is not connected")
        self.duck.set_torque(False)
        self._event("Servo torque disabled. Support the robot.", "warning")

    def _safe_hold(self) -> None:
        if self.duck is None:
            return
        try:
            self.duck.freeze_present()
        except Exception as exc:
            self._event(f"Could not hold measured pose: {exc}", "error")

    def shutdown(self) -> None:
        self.stop_event.set()
        self.shutdown_event.set()
        self.worker.join(timeout=2.0)
        try:
            self.log_file.flush()
            self.log_file.close()
        finally:
            self._close_hardware()
