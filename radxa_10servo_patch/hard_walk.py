#!/usr/bin/env python3
"""Open-loop, legs-only MicroDuck stepping for FeeTech HD1910M servos.

This intentionally does not load an ONNX policy. It controls only the ten leg
joints on servo IDs 10-14 and 20-24 at 50 Hz. Head, neck, and mouth servos are
not checked, read, or commanded.

Usage examples (the global ``--gait`` option comes before the command):

    python3 hard_walk.py --gait gait.json step --speed 2.0
    python3 hard_walk.py --gait gait.json balance --side left --speed 2.0

``--speed`` is a multiplier: 2.0 halves every motion and settle duration.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import select
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path


JOINT_NAMES = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
JOINT_IDS = [10, 11, 12, 13, 14, 20, 21, 22, 23, 24]
CALIBRATION_INDICES = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
LEG_INDICES = list(range(10))
UPPER_INDICES: list[int] = []

# The calibrated init/standing pose used by the FeeTech MicroDuck runtime.
HOME_RAD = [
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
]

COUNTS_PER_REV = 4096.0
RAD_PER_COUNT = 2.0 * math.pi / COUNTS_PER_REV

INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03
INST_SYNC_WRITE = 0x83
BROADCAST_ID = 0xFE

REG_MIN_LIMIT = 9
REG_TORQUE_ENABLE = 40
REG_GOAL_POSITION = 42
REG_POSITION_GAIN = 50
REG_PRESENT_POSITION = 56
REG_VOLTAGE = 62
REG_TEMPERATURE = 63
REG_STATUS = 65


def checksum(body: bytes) -> int:
    return (~sum(body)) & 0xFF


def instruction_no_addr(servo_id: int, instruction: int) -> bytes:
    body = bytes([servo_id, 2, instruction])
    return b"\xff\xff" + body + bytes([checksum(body)])


def instruction(servo_id: int, inst: int, addr: int, data: bytes) -> bytes:
    body = bytes([servo_id, len(data) + 3, inst, addr]) + data
    return b"\xff\xff" + body + bytes([checksum(body)])


def sync_write(addr: int, rows: list[tuple[int, bytes]]) -> bytes:
    if not rows or any(len(data) != len(rows[0][1]) for _, data in rows):
        raise ValueError("SYNC_WRITE rows must have equal non-zero widths")
    width = len(rows[0][1])
    payload = b"".join(bytes([sid]) + data for sid, data in rows)
    length = len(payload) + 4
    if length > 255:
        raise ValueError("SYNC_WRITE packet is too long")
    body = bytes([BROADCAST_ID, length, INST_SYNC_WRITE, addr, width]) + payload
    return b"\xff\xff" + body + bytes([checksum(body)])


def decode_position(raw: int) -> int:
    magnitude = raw & 0x7FFF
    return -magnitude if raw & 0x8000 else magnitude


def encode_position(counts: int) -> int:
    magnitude = min(abs(int(counts)), 0x7FFF)
    return magnitude | (0x8000 if counts < 0 else 0)


def le16(value: int) -> bytes:
    return bytes([value & 0xFF, (value >> 8) & 0xFF])


def u16(data: bytes) -> int:
    return data[0] | (data[1] << 8)


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


@dataclass
class JointCal:
    zero: int
    direction: int
    low: int = 0
    high: int = 4095


class ScsBus:
    def __init__(self, port: str, baud: int, timeout: float = 0.04):
        self.port = port
        self.timeout = timeout
        try:
            self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        except OSError as exc:
            raise RuntimeError(
                f"cannot open {port}: {exc}; stop robotd first and check the port path"
            ) from exc
        try:
            self._configure(baud)
        except Exception:
            os.close(self.fd)
            raise
        self.rx = bytearray()

    def _configure(self, baud: int) -> None:
        # Import lazily so the gait and protocol tests can run on Windows.
        try:
            import termios
        except ImportError as exc:
            raise RuntimeError("hardware serial control requires Linux termios") from exc
        self.termios = termios
        speeds = {
            115200: getattr(self.termios, "B115200", None),
            1000000: getattr(self.termios, "B1000000", None),
        }
        speed = speeds.get(baud)
        if speed is None:
            raise RuntimeError(f"unsupported baud rate {baud}; use 115200 or 1000000")
        attrs = self.termios.tcgetattr(self.fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = self.termios.CS8 | self.termios.CLOCAL | self.termios.CREAD
        attrs[3] = 0
        attrs[4] = speed
        attrs[5] = speed
        attrs[6][self.termios.VMIN] = 0
        attrs[6][self.termios.VTIME] = 0
        self.termios.tcsetattr(self.fd, self.termios.TCSANOW, attrs)
        self.termios.tcflush(self.fd, self.termios.TCIOFLUSH)

    def close(self) -> None:
        if getattr(self, "fd", -1) >= 0:
            os.close(self.fd)
            self.fd = -1

    def send(self, packet: bytes) -> None:
        view = memoryview(packet)
        while view:
            _, writable, _ = select.select([], [self.fd], [], self.timeout)
            if not writable:
                raise TimeoutError("serial write timed out")
            sent = os.write(self.fd, view)
            view = view[sent:]
        self.termios.tcdrain(self.fd)

    def _next_frame(self, expected_id: int, data_len: int) -> bytes | None:
        total = data_len + 6
        expected_len = data_len + 2
        while True:
            start = self.rx.find(b"\xff\xff")
            if start < 0:
                if len(self.rx) > 1:
                    del self.rx[:-1]
                return None
            if start:
                del self.rx[:start]
            if len(self.rx) < 4:
                return None
            if self.rx[2] != expected_id or self.rx[3] != expected_len:
                del self.rx[0]
                continue
            if len(self.rx) < total:
                return None
            frame = bytes(self.rx[:total])
            del self.rx[:total]
            if checksum(frame[2:-1]) != frame[-1]:
                continue
            return frame

    def receive(self, expected_id: int, data_len: int, timeout: float | None = None) -> bytes:
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        while time.monotonic() < deadline:
            frame = self._next_frame(expected_id, data_len)
            if frame is not None:
                status = frame[4]
                if status:
                    raise RuntimeError(f"servo {expected_id} returned status 0x{status:02x}")
                return frame[5:-1]
            wait = max(0.0, deadline - time.monotonic())
            readable, _, _ = select.select([self.fd], [], [], wait)
            if readable:
                chunk = os.read(self.fd, 512)
                if chunk:
                    self.rx.extend(chunk)
        raise TimeoutError(f"no status packet from servo {expected_id}")

    def request(self, packet: bytes, expected_id: int, data_len: int, retries: int = 2) -> bytes:
        error: Exception | None = None
        for _ in range(retries + 1):
            self.rx.clear()
            self.termios.tcflush(self.fd, self.termios.TCIFLUSH)
            self.send(packet)
            try:
                return self.receive(expected_id, data_len)
            except (TimeoutError, RuntimeError) as exc:
                error = exc
        assert error is not None
        raise error

    def ping(self, servo_id: int) -> None:
        self.request(instruction_no_addr(servo_id, INST_PING), servo_id, 0)

    def read(self, servo_id: int, addr: int, length: int) -> bytes:
        packet = instruction(servo_id, INST_READ, addr, bytes([length]))
        return self.request(packet, servo_id, length)

    def write_and_verify(self, servo_id: int, addr: int, data: bytes) -> None:
        # Some return-level configurations do not acknowledge writes, so verification is a read.
        self.termios.tcflush(self.fd, self.termios.TCIFLUSH)
        self.send(instruction(servo_id, INST_WRITE, addr, data))
        time.sleep(0.003)
        got = self.read(servo_id, addr, len(data))
        if got != data:
            raise RuntimeError(
                f"servo {servo_id} register {addr} read back {got.hex()}, wrote {data.hex()}"
            )


class Duck:
    def __init__(self, bus: ScsBus, calibration: list[JointCal], gait: dict):
        self.bus = bus
        self.cal = calibration
        self.gait = gait
        self.last_ticks: list[int] | None = None
        self.upper_hold_ticks: list[int] | None = None
        self.interrupted = False

    def survey(self, verbose: bool = True) -> list[int]:
        positions: list[int] = []
        missing: list[int] = []
        if verbose:
            print("joint             id   ticks   limit       volt  temp status")
        for i, (name, sid) in enumerate(zip(JOINT_NAMES, JOINT_IDS)):
            try:
                self.bus.ping(sid)
                limits = self.bus.read(sid, REG_MIN_LIMIT, 4)
                low, high = u16(limits[:2]), u16(limits[2:])
                if not (0 <= low < high <= 0x7FFF):
                    raise RuntimeError(f"invalid limits {low}..{high}")
                self.cal[i].low, self.cal[i].high = low, high
                raw = u16(self.bus.read(sid, REG_PRESENT_POSITION, 2))
                ticks = decode_position(raw)
                voltage = self.bus.read(sid, REG_VOLTAGE, 1)[0] / 10.0
                temp = self.bus.read(sid, REG_TEMPERATURE, 1)[0]
                status = self.bus.read(sid, REG_STATUS, 1)[0]
                positions.append(ticks)
                if verbose:
                    print(
                        f"{name:<17} {sid:>2} {ticks:>7}  {low:>4}..{high:<4} "
                        f" {voltage:>4.1f}V {temp:>3}C  0x{status:02x}"
                    )
            except Exception as exc:
                missing.append(sid)
                positions.append(0)
                if verbose:
                    print(f"{name:<17} {sid:>2}   ERROR  {exc}")
        if missing:
            raise RuntimeError(f"bus check failed; missing/unreadable servo IDs: {missing}")
        return positions

    def ticks_for(self, joint: int, radians: float) -> int:
        cal = self.cal[joint]
        counts = round(cal.zero + cal.direction * radians / RAD_PER_COUNT)
        if counts < cal.low or counts > cal.high:
            raise RuntimeError(
                f"{JOINT_NAMES[joint]} target {counts} is outside servo limit "
                f"{cal.low}..{cal.high}; do not enlarge the limit to force this gait"
            )
        return counts

    def angles_to_ticks(self, angles: list[float]) -> list[int]:
        return [self.ticks_for(i, a) for i, a in enumerate(angles)]

    def send_ticks(self, ticks: list[int]) -> None:
        ticks = ticks[:]
        if len(ticks) != len(JOINT_IDS):
            raise ValueError(f"expected {len(JOINT_IDS)} leg servo targets")
        rows = [(sid, le16(encode_position(tick))) for sid, tick in zip(JOINT_IDS, ticks)]
        self.bus.send(sync_write(REG_GOAL_POSITION, rows))
        self.last_ticks = ticks[:]

    def set_torque(self, on: bool) -> None:
        value = bytes([1 if on else 0])
        failures = []
        for sid in JOINT_IDS:
            try:
                self.bus.write_and_verify(sid, REG_TORQUE_ENABLE, value)
            except Exception as exc:
                failures.append(f"{sid}: {exc}")
        if failures:
            raise RuntimeError("torque command failed: " + "; ".join(failures))

    def energize_without_jump(self, present: list[int]) -> None:
        self.send_ticks(present)
        time.sleep(0.05)
        self.set_torque(True)

    def ramp_ticks(self, start: list[int], end: list[int], duration: float) -> None:
        hz = float(self.gait["loop_hz"])
        frames = max(1, round(duration * hz))
        next_time = time.monotonic()
        for n in range(frames + 1):
            if self.interrupted:
                raise KeyboardInterrupt
            t = smoothstep(n / frames)
            target = [round(a + (b - a) * t) for a, b in zip(start, end)]
            self.send_ticks(target)
            next_time += 1.0 / hz
            time.sleep(max(0.0, next_time - time.monotonic()))

    def home(self, present: list[int]) -> list[int]:
        target = self.angles_to_ticks(HOME_RAD)
        self.energize_without_jump(present)
        self.ramp_ticks(present, target, float(self.gait["stand_ramp_s"]))
        self.upper_hold_ticks = target[:]
        return target

    def crouch_pose(self) -> list[float]:
        """Slightly flex both legs and counter-rotate the ankles to keep feet level.

        In this model the sagittal foot angle is hip - knee + ankle, so
        d_ankle = -d_hip + d_knee for a level sole.
        """
        hip = math.radians(float(self.gait["crouch_hip_deg"]))
        knee = math.radians(float(self.gait["crouch_knee_deg"]))
        pose = HOME_RAD[:]
        pose[2] += hip
        pose[3] += knee
        pose[4] += -hip + knee
        pose[7] -= hip
        pose[8] -= knee
        pose[9] += hip - knee
        return pose

    def shifted_pose(self, side: str) -> list[float]:
        pose = self.crouch_pose()
        sign = float(self.gait["lateral_sign"])
        right_pair = float(self.gait.get("right_roll_lateral_sign", 1))
        bend = math.radians(float(self.gait.get("shift_knee_bend_deg", 2.0)))
        delta = math.radians(float(self.gait["lateral_deg"]) * sign)
        # Weight shift is driven by one hip only: left shift uses the left
        # hip-roll servo, right shift uses the right hip-roll servo. The
        # same-side knee bends while its ankle compensates for a level sole.
        if side == "left":
            pose[1] += delta
            pose[3] += bend
            pose[4] += bend
        elif side == "right":
            pose[6] -= delta * right_pair
            pose[8] -= bend
            pose[9] -= bend
        else:
            raise ValueError("side must be left or right")
        return pose

    def gait_keyframes(self) -> list[tuple[str, list[float]]]:
        """Small alternating step cycle with a level-foot ankle constraint.

        The support shift happens before toe-off. The landed foot remains at its
        touchdown target through the opposite swing and double-support phase.
        During each swing the planted leg moves through its stance arc while the
        other leg advances; this is the body-through-support part of the gait.
        Positive right pitch and negative left pitch are forward. Upper-body
        joints stay at HOME_RAD.
        """
        lat = math.radians(float(self.gait["lateral_deg"]) * float(self.gait["lateral_sign"]))
        right_lat = lat * float(self.gait.get("right_roll_lateral_sign", 1))
        shift_bend = math.radians(
            float(self.gait.get("shift_knee_bend_deg", 2.0))
        )
        stride = math.radians(float(self.gait["stride_deg"]))
        knee = math.radians(float(self.gait["knee_lift_deg"]))
        stance = math.radians(float(self.gait["stance_back_deg"]))
        forward = int(self.gait["forward_sign"])
        base = self.crouch_pose()
        # name, joint offsets from crouch. The ankle offsets satisfy
        # d(hip - knee + ankle) == 0 for every leg at every keyframe.
        raw = [
            ("ready", {}),
            # Only the support-side hip-roll servo participates in each shift.
            ("load-left", {1: lat, 3: shift_bend, 4: shift_bend}),
            ("swing-right", {
                1: lat,
                # Left support leg moves backward while its sole stays level.
                2: stance, 3: shift_bend, 4: -stance + shift_bend,
                7: forward * stride, 8: -knee,
                9: -forward * stride - knee,
            }),
            ("land-right", {
                1: lat,
                2: stance, 3: shift_bend, 4: -stance + shift_bend,
                7: forward * stride, 9: -forward * stride,
            }),
            ("double-support-right", {
                2: stance, 4: -stance,
                7: forward * stride, 9: -forward * stride,
            }),
            ("load-right", {
                6: -right_lat,
                8: -shift_bend, 9: -shift_bend,
                2: stance, 4: -stance,
                7: forward * stride, 9: -forward * stride,
            }),
            ("swing-left", {
                6: -right_lat,
                8: -shift_bend, 9: stance - shift_bend,
                2: -forward * stride, 3: knee,
                4: forward * stride + knee,
                # Right support leg mirrors the backward stance arc.
                7: -stance,
            }),
            ("land-left", {
                6: -right_lat,
                8: -shift_bend, 9: stance - shift_bend,
                2: -forward * stride, 4: forward * stride,
                7: -stance,
            }),
            ("double-support-left", {
                2: -forward * stride, 4: forward * stride,
                7: -stance, 9: stance,
            }),
            # Both soles are down here. Re-centering is the deliberate slow
            # push-through that lets the body move over the feet; it replaces
            # the old end-of-cycle snap and is kept as a named phase.
            ("advance-body", {}),
        ]
        frames: list[tuple[str, list[float]]] = []
        for name, offsets in raw:
            pose = base[:]
            for idx, delta in offsets.items():
                pose[idx] += delta
            frames.append((name, pose))
        return frames

    def read_positions(self) -> list[int]:
        return [
            decode_position(u16(self.bus.read(sid, REG_PRESENT_POSITION, 2)))
            for sid in JOINT_IDS
        ]

    def verify_tracking(self, target: list[int], phase: str) -> None:
        measured = self.read_positions()
        errors = [abs(a - b) * 360.0 / COUNTS_PER_REV for a, b in zip(target, measured)]
        maximum = float(self.gait["max_tracking_error_deg"])
        bad = [(JOINT_NAMES[i], errors[i]) for i in LEG_INDICES if errors[i] > maximum]
        if bad:
            detail = ", ".join(f"{name} {err:.1f}deg" for name, err in bad)
            raise RuntimeError(f"tracking error after {phase}: {detail}")

    def hold_ticks(self, target: list[int], duration: float) -> None:
        hz = float(self.gait["loop_hz"])
        frames = max(1, round(duration * hz))
        next_time = time.monotonic()
        for _ in range(frames):
            if self.interrupted:
                raise KeyboardInterrupt
            self.send_ticks(target)
            next_time += 1.0 / hz
            time.sleep(max(0.0, next_time - time.monotonic()))

    def run_cycles(self, cycles: int, speed: float = 1.0) -> list[int]:
        if speed <= 0:
            raise ValueError("speed must be greater than zero")
        frames = self.gait_keyframes()
        move_s = float(self.gait["phase_move_s"])
        settle_s = float(self.gait["phase_settle_s"])
        current = self.angles_to_ticks(frames[0][1])
        for cycle in range(cycles):
            print(f"cycle {cycle + 1}/{cycles}")
            for phase, pose in frames[1:]:
                target = self.angles_to_ticks(pose)
                duration = move_s
                if phase in ("swing-right", "swing-left", "advance-body"):
                    duration = float(self.gait["push_move_s"])
                self.ramp_ticks(current, target, duration / speed)
                self.hold_ticks(target, settle_s / speed)
                self.verify_tracking(target, phase)
                current = target
        return current

    def balance_test(self, side: str, speed: float = 1.0) -> None:
        if speed <= 0:
            raise ValueError("speed must be greater than zero")
        start = self.angles_to_ticks(self.crouch_pose())
        target = self.angles_to_ticks(self.shifted_pose(side))
        self.ramp_ticks(start, target, 0.8 / speed)
        self.hold_ticks(target, 1.5 / speed)
        self.verify_tracking(target, f"balance-{side}")
        self.ramp_ticks(target, start, 0.8 / speed)

    def freeze_present(self) -> None:
        try:
            positions = []
            for sid in JOINT_IDS:
                positions.append(decode_position(u16(self.bus.read(sid, REG_PRESENT_POSITION, 2))))
            self.send_ticks(positions)
            print("Stopped: all joints now hold their measured current positions.")
        except Exception as exc:
            print(f"Could not refresh hold targets after stop: {exc}", file=sys.stderr)


def load_calibration(path: str) -> tuple[list[JointCal], int]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    joints = data.get("joints")
    if not isinstance(joints, list) or len(joints) not in (10, 15):
        raise RuntimeError(
            f"{path} must contain 10 leg joints or a legacy 15-joint layout"
        )
    source_indices = CALIBRATION_INDICES if len(joints) == 15 else list(range(10))
    result = []
    for source_index in source_indices:
        item = joints[source_index]
        direction = int(item["direction"])
        zero = int(item["zero_ticks"])
        if direction not in (-1, 1):
            raise RuntimeError(
                f"joint {source_index} direction must be -1 or 1"
            )
        result.append(JointCal(zero, direction))
    return result, int(data.get("baud_rate", 1000000))


def load_servo_gains(path: str) -> tuple[int, int, int]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    gains = data.get("servo_pd")
    if not isinstance(gains, dict):
        raise RuntimeError(f"{path} is missing servo_pd")
    try:
        kp = int(gains["kp"])
        kd = int(gains["kd"])
        mouth_kp = int(gains.get("mouth_kp", kp))
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{path} has invalid servo_pd.kp/kd") from exc
    if kp <= 0 or mouth_kp <= 0 or kd < 0:
        raise RuntimeError(
            "servo_pd.kp/mouth_kp must be > 0 and kd must be >= 0"
        )
    return kp, kd, mouth_kp


def load_gait(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    required = [
        "loop_hz", "stand_ramp_s", "crouch_ramp_s", "phase_move_s",
        "phase_settle_s", "push_move_s", "lateral_deg", "lateral_sign", "stride_deg",
        "stance_back_deg",
        "forward_sign", "knee_lift_deg", "crouch_hip_deg", "crouch_knee_deg",
        "max_tracking_error_deg",
    ]
    missing = [key for key in required if key not in data]
    if missing:
        raise RuntimeError(f"{path} is missing: {missing}")
    data.setdefault("shift_knee_bend_deg", 2.0)
    if data["lateral_sign"] not in (-1, 1):
        raise RuntimeError("lateral_sign must be -1 or 1")
    if data["forward_sign"] not in (-1, 1):
        raise RuntimeError("forward_sign must be -1 or 1")
    if float(data["loop_hz"]) <= 0:
        raise RuntimeError("loop_hz must be greater than zero")
    for key in (
        "lateral_deg", "stride_deg", "stance_back_deg", "knee_lift_deg",
        "crouch_hip_deg", "crouch_knee_deg", "phase_move_s",
        "phase_settle_s", "push_move_s", "stand_ramp_s",
        "crouch_ramp_s", "max_tracking_error_deg", "shift_knee_bend_deg",
    ):
        value = float(data[key])
        if not math.isfinite(value):
            raise RuntimeError(f"{key} must be finite")
        if value < 0:
            raise RuntimeError(f"{key} cannot be negative")
    for key in (
        "phase_move_s", "push_move_s", "stand_ramp_s", "crouch_ramp_s",
    ):
        if float(data[key]) <= 0:
            raise RuntimeError(f"{key} must be greater than zero")
    return data


def default_gait_path() -> Path:
    local = Path(__file__).with_name("gait.json")
    if local.exists():
        return local
    return Path(__file__).with_name("hard") / "gait.json"


def find_port(explicit: str | None) -> str:
    if explicit:
        return explicit
    toml = Path("/etc/robot/robotd.toml")
    if toml.exists():
        text = toml.read_text(encoding="utf-8", errors="ignore")
        match = re.search(r"(/dev/tty[A-Za-z0-9._-]+)", text)
        if match and Path(match.group(1)).exists():
            return match.group(1)
    for candidate in ["/dev/ttyACM0", "/dev/ttyUSB0", "/dev/ttyS2"]:
        if Path(candidate).exists():
            return candidate
    raise RuntimeError("no serial port found; pass --port /dev/ttyACM0 (or your actual port)")


def dry_run(gait: dict) -> int:
    cal = [JointCal(2048, 1) for _ in range(10)]
    class Sink:
        def send(self, packet: bytes) -> None:
            pass
    duck = Duck(Sink(), cal, gait)  # type: ignore[arg-type]
    frames = duck.gait_keyframes()
    print("Dry run only. Ten leg joints:")
    for phase, pose in frames:
        offsets = [math.degrees(pose[i] - HOME_RAD[i]) for i in range(10)]
        print(f"{phase:<22} " + " ".join(
            f"{JOINT_NAMES[i]}={offsets[i]:+.1f}deg" for i in LEG_INDICES if abs(offsets[i]) > 0.01
        ))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="HD1910M MicroDuck legs-only hard-coded gait")
    parser.add_argument("--port", help="serial port; auto-detected if omitted")
    parser.add_argument("--scs", default="/etc/robot/scs.json", help="calibration JSON")
    parser.add_argument("--gait", default=str(default_gait_path()))
    parser.add_argument("--baud", type=int, help="override baud rate from scs.json")
    parser.add_argument("--dry-run", action="store_true", help="do not open hardware")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="read all 10 leg servos; writes nothing")
    sub.add_parser("stand", help="ramp to calibrated init pose and hold")
    balance = sub.add_parser("balance", help="shift weight to one support foot and return")
    balance.add_argument("--side", required=True, choices=["left", "right"])
    balance.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="speed multiplier for the balance test",
    )
    step = sub.add_parser("step", help="perform one gait cycle at a chosen speed")
    step.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="speed multiplier; 2.0 is twice as fast",
    )
    walk = sub.add_parser("walk", help="perform time-limited small-step gait")
    walk.add_argument("--seconds", type=float, default=8.0)
    walk.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="speed multiplier; 2.0 is twice as fast",
    )
    sub.add_parser("relax", help="turn torque off on all 10 leg servos")
    args = parser.parse_args()

    gait = load_gait(args.gait)
    speed = float(getattr(args, "speed", 1.0))
    if speed <= 0:
        raise RuntimeError("--speed must be greater than zero")
    if args.dry_run:
        return dry_run(gait)
    calibration, configured_baud = load_calibration(args.scs)
    baud = args.baud or configured_baud
    port = find_port(args.port)
    print(f"Opening {port} at {baud} baud")
    bus = ScsBus(port, baud)
    duck = Duck(bus, calibration, gait)
    signal.signal(signal.SIGINT, lambda *_: setattr(duck, "interrupted", True))
    signal.signal(signal.SIGTERM, lambda *_: setattr(duck, "interrupted", True))
    try:
        if args.command == "check":
            duck.survey(verbose=True)
            print("OK: all 10 leg servo IDs answered. No motor command was sent.")
            return 0
        if args.command == "relax":
            duck.set_torque(False)
            print("OK: all 10 leg servos report torque disabled. Support the robot before this command.")
            return 0

        print("Support the robot above the table. Press Ctrl+C at any time to freeze the current pose.")
        present = duck.survey(verbose=False)
        kp, kd, _mouth_kp = load_servo_gains(args.scs)
        for sid in JOINT_IDS:
            gains = bytes([kp, kd])
            bus.write_and_verify(sid, REG_POSITION_GAIN, gains)
        print(f"Servo RAM gains: kp={kp}, kd={kd}")
        home_ticks = duck.home(present)
        print("At init pose; only leg servo IDs 10-14 and 20-24 are active.")
        if args.command == "stand":
            print("Holding init pose. The process may exit; the servos retain their targets.")
            return 0
        crouch_ticks = duck.angles_to_ticks(duck.crouch_pose())
        duck.ramp_ticks(home_ticks, crouch_ticks, float(gait["crouch_ramp_s"]))
        duck.hold_ticks(crouch_ticks, float(gait["phase_settle_s"]))
        duck.verify_tracking(crouch_ticks, "crouch")
        if args.command == "balance":
            duck.balance_test(args.side, speed=speed)
            duck.ramp_ticks(crouch_ticks, home_ticks, 1.0)
            print(f"Completed {args.side} support test; returned to init and holding torque.")
            return 0
        if args.command == "step":
            cycles = 1
        else:
            if args.seconds <= 0 or args.seconds > 60:
                raise RuntimeError("--seconds must be > 0 and <= 60")
            # Nine transitions per cycle; the two swings and the final
            # push-through use push_move_s instead of phase_move_s.
            cycle_s = 6.0 * (float(gait["phase_move_s"]) + float(gait["phase_settle_s"]))
            cycle_s += 3.0 * (float(gait["push_move_s"]) + float(gait["phase_settle_s"]))
            cycle_s /= speed
            # Do not silently run longer than the requested test window.
            cycles = max(1, int(args.seconds / cycle_s))
        ready_ticks = duck.angles_to_ticks(duck.gait_keyframes()[0][1])
        duck.ramp_ticks(crouch_ticks, ready_ticks, float(gait["push_move_s"]) / speed)
        duck.hold_ticks(ready_ticks, float(gait["phase_settle_s"]) / speed)
        duck.verify_tracking(ready_ticks, "ready")
        final_ticks = duck.run_cycles(cycles, speed=speed)
        # Stay in the final double-support pose; do not pull landed feet back
        # to HOME after the gait.
        duck.hold_ticks(final_ticks, float(gait["phase_settle_s"]) / speed)
        print(f"Completed {cycles} cycle(s); holding final double-support pose.")
        return 0
    except KeyboardInterrupt:
        duck.freeze_present()
        return 130
    except Exception:
        if args.command not in ("check", "relax"):
            duck.freeze_present()
        raise
    finally:
        bus.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
