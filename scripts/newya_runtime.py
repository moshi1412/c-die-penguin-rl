"""Run the Newya v8 ONNX on a host with NumPy and ONNX Runtime."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np


PERIOD_S = 0.020
# Physical Radxa IDs in the policy's left-then-right joint order.
SERVO_IDS = (10, 11, 12, 13, 14, 20, 21, 22, 23, 24)
JOINT_NAMES = tuple(
    f"{side}_{joint}"
    for side in ("left", "right")
    for joint in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
)
HOME = np.array([0, 0, 0, 0, 0.00126398, 0, 0, 0, 0, -0.00126398], dtype=np.float32)
DEFAULT_ONNX = (
    Path(__file__).resolve().parents[1]
    / "artifacts/periodic_walk/microduck_v8_walk_model300.onnx"
)


def vector(values, size: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return result


class NewyaPolicy:
    def __init__(self, path: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if (
            len(inputs) != 1 or len(outputs) != 1
            or inputs[0].shape != [1, 45] or outputs[0].shape != [1, 10]
            or inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)"
        ):
            raise ValueError("Expected a Newya float32 [1,45] -> [1,10] ONNX")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        metadata = self.session.get_modelmeta().custom_metadata_map
        if "joint_names" in metadata:
            names = tuple(name.strip() for name in metadata["joint_names"].split(","))
            if names != JOINT_NAMES:
                raise ValueError(f"Unexpected ONNX joint order: {names}")

    def action(self, observation) -> np.ndarray:
        obs = vector(observation, 45, "observation")
        (action,) = self.session.run([self.output_name], {self.input_name: obs[None]})
        return vector(action[0], 10, "ONNX action")


def observation(gyro, gravity, position, velocity, last_action, twist) -> np.ndarray:
    return np.concatenate((
        vector(gyro, 3, "trunk gyro"),
        vector(gravity, 3, "trunk gravity"),
        vector(position, 10, "joint position") - HOME,
        vector(velocity, 10, "joint velocity"),
        vector(last_action, 10, "last action"),
        vector(twist, 3, "twist"),
        np.zeros(6, dtype=np.float32),
    ))


class Calibration(NamedTuple):
    zero: np.ndarray
    direction: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    max_error: np.ndarray
    min_upright: float

    @classmethod
    def load(cls, path: Path) -> Calibration:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        servos = cfg["servos"]
        if set(servos) != {str(i) for i in SERVO_IDS}:
            raise ValueError(f"Calibration must cover exactly these servo IDs: {SERVO_IDS}")
        fields = [
            vector([servos[str(i)][key] for i in SERVO_IDS], 10, key)
            for key in ("zero_rad", "direction", "min_rad", "max_rad", "max_target_error_rad")
        ]
        zero, direction, lower, upper, max_error = fields
        tilt = float(cfg["max_tilt_deg"])
        if (
            not np.isin(direction, (-1, 1)).all()
            or np.any(lower >= upper)
            or np.any((HOME < lower) | (HOME > upper))
            or np.any(max_error <= 0)
            or not 0 < tilt < 90
        ):
            raise ValueError("Invalid direction, joint limits, target error or tilt calibration")
        return cls(zero, direction, lower, upper, max_error, math.cos(math.radians(tilt)))


def run_hardware(driver, policy: NewyaPolicy, cfg: Calibration, twist, seconds, arm):
    last_action = np.zeros(10, dtype=np.float32)
    previous_sample = -math.inf
    previous_write = None
    count = round(seconds / PERIOD_S)
    targets = None
    try:
        start = time.monotonic()
        for tick in range(count):
            scheduled = start + tick * PERIOD_S
            time.sleep(max(0.0, scheduled - time.monotonic()))
            state = driver.read_state(SERVO_IDS)
            now = time.monotonic()
            sampled_at = float(state["sampled_at"])
            if not previous_sample < sampled_at <= now or now - sampled_at > 2 * PERIOD_S:
                raise RuntimeError("Stale or invalid sensor timestamp")
            previous_sample = sampled_at
            servo_pos = vector(state["servo_pos_rad"], 10, "servo position")
            servo_vel = vector(state["servo_vel_rad_s"], 10, "servo velocity")
            position = (servo_pos - cfg.zero) * cfg.direction
            velocity = servo_vel * cfg.direction
            gravity = vector(state["gravity_trunk"], 3, "trunk gravity")
            if not math.isclose(float(np.linalg.norm(gravity)), 1.0, abs_tol=0.05):
                raise RuntimeError("Expected unit projected gravity from the IMU")
            raw_action = policy.action(observation(
                state["gyro_trunk_rad_s"], gravity, position, velocity, last_action, twist
            ))
            joint_targets = np.clip(HOME + raw_action, cfg.lower, cfg.upper)
            targets = vector(cfg.zero + cfg.direction * joint_targets, 10, "servo targets")
            if arm:
                if -gravity[2] < cfg.min_upright:
                    raise RuntimeError("Tilt exceeds configured limit")
                if np.any((position < cfg.lower) | (position > cfg.upper)):
                    raise RuntimeError("Measured joint position outside calibrated limits")
                if np.any(np.abs(joint_targets - position) > cfg.max_error):
                    raise RuntimeError("Target too far from measured joint position")
                if previous_write is None:
                    if time.monotonic() - sampled_at >= 2 * PERIOD_S:
                        raise RuntimeError("Sensor sample expired before arm")
                    driver.arm(SERVO_IDS, tuple(float(x) for x in servo_pos))
                    start = time.monotonic() - tick * PERIOD_S
                    if time.monotonic() - sampled_at > 2 * PERIOD_S:
                        raise RuntimeError("Sensor sample expired during arm")
                elif time.monotonic() - previous_write >= 2 * PERIOD_S:
                    raise RuntimeError("Missed control deadline")
                driver.write_targets(SERVO_IDS, tuple(float(x) for x in targets))
                previous_write = time.monotonic()
            last_action = raw_action
    finally:
        if arm:
            driver.stop(SERVO_IDS)
    return count, targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--driver", help="Importable module exposing open_driver(options)")
    parser.add_argument("--driver-config", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--twist", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--arm", action="store_true", help="Allow writes to attached hardware")
    args = parser.parse_args()

    if not math.isfinite(args.seconds) or args.seconds < PERIOD_S:
        parser.error("--seconds must be finite and at least 0.02")
    twist = vector(args.twist, 3, "twist")
    if np.any(np.abs(twist) > [0.400001, 0.300001, 1.0]):
        parser.error("--twist must be within the training ranges")
    if args.arm and not args.driver:
        parser.error("--arm requires --driver")
    if args.driver and args.calibration is None:
        parser.error("--driver requires --calibration")

    policy = NewyaPolicy(args.onnx)
    if args.self_test:
        obs = observation([0, 0, 0], [0, 0, -1], HOME, np.zeros(10), np.zeros(10), twist)
        print(dict(zip(SERVO_IDS, (HOME + policy.action(obs)).tolist())))
        return

    calibration = Calibration.load(args.calibration)
    options = (
        json.loads(args.driver_config.read_text(encoding="utf-8"))
        if args.driver_config else {}
    )
    with importlib.import_module(args.driver).open_driver(options) as driver:
        steps, targets = run_hardware(driver, policy, calibration, twist, args.seconds, args.arm)
    print(f"{steps} samples. Last targets by servo ID [rad]: {dict(zip(SERVO_IDS, targets.tolist()))}")


if __name__ == "__main__":
    main()
