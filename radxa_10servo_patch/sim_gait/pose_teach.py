#!/usr/bin/env python3
"""Relax, capture, or lock a manually posed MicroDuck."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hard_walk as hw  # noqa: E402


def robotd_active() -> bool:
    try:
        result = subprocess.run(
            ["systemctl", "is-active", "--quiet", "robotd"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return result.returncode == 0
    except OSError:
        return Path("/run/robotd.sock").exists()


def ticks_to_angles(calibration, ticks: list[int]) -> list[float]:
    return [
        (tick - joint.zero) * joint.direction * hw.RAD_PER_COUNT
        for joint, tick in zip(calibration, ticks)
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action",
        choices=("relax", "capture", "lock"),
        required=True,
    )
    parser.add_argument("--scs", default="/etc/robot/scs.json")
    parser.add_argument("--port")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if not args.yes:
        parser.error("support the robot and pass --yes")
    if robotd_active():
        parser.error("stop robotd first")

    calibration, baud = hw.load_calibration(args.scs)
    port = args.port or hw.find_port(None)
    bus = hw.ScsBus(port, baud)
    duck = hw.Duck(bus, calibration, {"loop_hz": 50.0})
    try:
        present = duck.survey(verbose=False)
        if args.action == "relax":
            duck.set_torque(False)
            print("TORQUE=OFF")
            return 0
        if args.action == "capture":
            angles = ticks_to_angles(calibration, present)
            payload = {
                "angles_rad": angles,
                "angles_deg": [math.degrees(value) for value in angles],
                "ticks": present,
            }
            print("POSE_JSON=" + json.dumps(payload, separators=(",", ":")))
            return 0
        duck.energize_without_jump(present)
        duck.hold_ticks(present, 0.25)
        print("TORQUE=ON")
        return 0
    except Exception:
        if args.action == "lock":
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
