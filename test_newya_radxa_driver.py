import math
import sys
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, call, patch

import numpy as np

from radxa_10servo_patch import hard_walk as hw
from scripts import newya_radxa_driver as radxa

with patch.object(sys, "path", [str(radxa.sensors.PATCH), *sys.path]):
    from radxa_10servo_patch.hard import tuning


class RadxaDriverTests(unittest.TestCase):
    def setUp(self):
        self.bus = Mock()
        self.ids = radxa.runtime.SERVO_IDS
        self.ticks = list(range(2000, 2010))
        self.hold = [tick * hw.RAD_PER_COUNT for tick in self.ticks]
        self.driver = radxa.RadxaDriver(
            self.bus, hw, None, None, None, None, self.ids, [(1000, 3000)] * 10
        )
        self.driver.previous_joints = self.ticks, 1.0
        self.driver.sampled_at = 1.0
        clock = patch.object(radxa.time, "monotonic", return_value=1.01)
        clock.start()
        self.addCleanup(clock.stop)

    def goal_packet(self):
        return hw.sync_write(hw.REG_GOAL_POSITION, [
            (sid, hw.le16(tick)) for sid, tick in zip(self.ids, self.ticks)
        ])

    def torque_packet(self, enabled):
        return hw.sync_write(hw.REG_TORQUE_ENABLE, [(sid, bytes([enabled])) for sid in self.ids])

    def test_arm_checks_readback_and_writes_goal_before_torque(self):
        goals = [hw.le16(tick) for tick in self.ticks]
        with (
            patch.object(self.driver, "_read", side_effect=[
                [b"\x00"] * 10, goals, [b"\x01"] * 10, [b"\x00"] * 10,
            ]) as read,
            patch.object(radxa.sensors, "read_joints_sync", return_value=(self.ticks, [1.01] * 10)),
        ):
            self.driver.arm(self.ids, self.hold)
            self.driver.write_targets(self.ids, self.hold)
            self.driver.stop(self.ids)
            self.driver.stop(self.ids)
        self.assertEqual(read.call_args_list, [
            call(hw.REG_TORQUE_ENABLE, 1), call(hw.REG_GOAL_POSITION, 2),
            call(hw.REG_TORQUE_ENABLE, 1), call(hw.REG_TORQUE_ENABLE, 1),
        ])
        self.assertEqual(self.bus.send.call_args_list, [
            call(self.goal_packet()), call(self.torque_packet(True)),
            call(self.goal_packet()), call(self.torque_packet(False)),
        ])

    def test_mismatched_goal_readback_never_enables_torque(self):
        with patch.object(self.driver, "_read", side_effect=[
            [b"\x00"] * 10, [b"\x00\x00"] * 10, [b"\x00"] * 10,
        ]):
            with self.assertRaisesRegex(RuntimeError, "goals did not read back"):
                self.driver.arm(self.ids, self.hold)
            self.driver.stop(self.ids)
        self.assertEqual(self.bus.send.call_args_list, [
            call(self.goal_packet()), call(self.torque_packet(False)),
        ])

    def test_limit_or_stale_sample_blocks_writes(self):
        self.driver.armed = True
        with self.assertRaisesRegex(RuntimeError, "register limits"):
            self.driver.write_targets(self.ids, [0.0] * 10)
        self.driver.sampled_at = 0.5
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.driver.write_targets(self.ids, self.hold)
        self.bus.send.assert_not_called()

    def test_shutdown_attempts_each_servo_after_sync_verification_failure(self):
        self.driver.needs_stop = True
        self.driver.armed = True
        with patch.object(self.driver, "_read", side_effect=TimeoutError()):
            self.driver.stop(self.ids)
        self.assertFalse(self.driver.needs_stop)
        self.assertFalse(self.driver.armed)
        self.assertEqual(self.bus.write_and_verify.call_args_list, [
            call(sid, hw.REG_TORQUE_ENABLE, b"\x00") for sid in self.ids
        ])

    def test_walking_imu_uses_gyro_for_the_reported_1466_mg_sample(self):
        self.driver.tune = tuning
        self.driver.mount = (1, 0, 0, 0)
        self.driver.bias = (0, 0, 0)
        samples = [
            (2.0, (0, 0, 0), (0, 0, 1), True, 1000),
            (2.02, (0, 100, 0), (1.466, 0, 0), True, 1466),
            (2.04, (0, 0, 0), (1.466, 0, 0), True, 1466),
        ]
        with (
            patch.object(radxa.sensors, "read_imu_sample", side_effect=samples),
            patch.object(radxa.sensors, "read_joints_sync", side_effect=[
                (self.ticks, [2.002] * 10), (self.ticks, [2.022] * 10),
            ]),
        ):
            self.driver.read_state(self.ids)
            state = self.driver.read_state(self.ids, dynamic_imu=True)
            with self.assertRaisesRegex(RuntimeError, "outside 600..1400 mg: 1466 mg"):
                self.driver.read_state(self.ids)
        angle = math.radians(2)
        np.testing.assert_allclose(state["gravity_trunk"], (math.sin(angle), 0, -math.cos(angle)))
        self.assertEqual(self.driver.walk_gravity.peak_mg, 1466)
        self.assertEqual(self.driver.walk_gravity.gyro_only_frames, 1)

    def test_walking_imu_rejects_stale_gyro_and_persistent_acceleration(self):
        gravity = (0, 0, -1)
        estimate = radxa.WalkGravity(0, gravity)
        with self.assertRaisesRegex(RuntimeError, "Fresh gyro data required"):
            estimate.update(tuning, 0.06, (0, 0, 0), gravity, 1000)
        for stamp in (0.020, 0.040, 0.060, 0.080):
            estimate.update(tuning, stamp, (0, 0, 0), gravity, 1466)
        with self.assertRaisesRegex(RuntimeError, "stayed outside 600..1400 mg for 100 ms"):
            estimate.update(tuning, 0.100, (0, 0, 0), gravity, 1466)

    def test_trial_handles_recorded_dips_and_stops_on_persistent_low_g(self):
        self.driver.imu_trial = True
        self.driver.tune = tuning
        self.driver.mount = (1, 0, 0, 0)
        self.driver.bias = (0, 0, 0)
        tilt = math.radians(10)
        gravity = (-math.sin(tilt), 0, -math.cos(tilt))
        self.driver.imu_reference = (1, gravity)
        readings = [99, 0, 1000, 281] + [320] * 9
        for i, mg in enumerate(readings, start=1):
            stamp = 1 + 0.019 * i
            accel = tuple(-mg / 1000 * v for v in gravity)
            with (
                patch.object(radxa.sensors, "read_imu_sample", return_value=(stamp, (0, 0, 0), accel, True, mg)),
                patch.object(radxa.sensors, "read_joint_telemetry",
                             return_value=(self.ticks, [stamp]*10, [8]*10, self.ids)),
            ):
                if i == 12:
                    with self.assertRaisesRegex(RuntimeError, "stayed outside"):
                        self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=True)
                    break
                state = self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=True)
                self.assertFalse(state["hold_walk_goal"])
                np.testing.assert_allclose(state["gravity_trunk"], gravity)
        self.assertEqual([mg for _, mg in self.driver.trial_accel_samples], readings[:12])
        for mg in (-1, 4001, math.nan):
            with patch.object(radxa.sensors, "read_imu_sample", return_value=(1.4, (0,)*3, (0, 0, 1), True, mg)):
                with self.assertRaisesRegex(RuntimeError, "outside supported walking bounds"):
                    self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=True)

    def test_trial_catch_uses_gyro_during_reported_103_mg_sample(self):
        self.driver.imu_trial = True
        self.driver.tune = tuning
        self.driver.mount = (1, 0, 0, 0)
        self.driver.bias = (0, 0, 0)
        self.driver.walk_gravity = radxa.WalkGravity(1.0, (0, 0, -1))
        with (
            patch.object(radxa.sensors, "read_imu_sample", return_value=(1.02, (0, 0, 0), (0.103, 0, 0), True, 103)),
            patch.object(radxa.sensors, "read_joints_sync", return_value=(self.ticks, [1.02] * 10)),
        ):
            state = self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=False)
        np.testing.assert_allclose(state["gravity_trunk"], (0, 0, -1))
        self.assertEqual(self.driver.walk_gravity.gyro_only_frames, 1)

    def test_low_accel_recheck_requires_one_fresh_recovered_sample_before_returning(self):
        self.driver.imu = Mock()
        self.driver.tune = tuning
        self.driver.mount = (1, 0, 0, 0)
        self.driver.bias = (0, 0, 0)
        self.driver.recheck_low_accel = True
        gravity = (0, 0, -1)
        for second_mg, error in ((1000, None), (345, "338 -> 345 mg"), (1550, "338 -> 1550 mg")):
            with self.subTest(second_mg=second_mg):
                self.driver.accel_recheck_mg = ()
                estimate = radxa.WalkGravity(0.96, gravity)
                estimate.update(tuning, 0.98, (0, 0, 0), gravity, 1000)
                self.driver.walk_gravity = estimate
                samples = [(1.0, (0, 0, 0), (0.338, 0, 0), True, 338),
                           (1.009, (0, 0, 0), (0, 0, second_mg / 1000), True, second_mg),
                           (1.020, (0, 0, 0), (0.338, 0, 0), True, 338)]
                self.driver.previous_joints = None
                self.driver.imu._read.return_value = bytes([3])
                with (
                    patch.object(radxa.sensors, "read_imu_sample", side_effect=samples) as read,
                    patch.object(radxa.sensors, "read_joint_telemetry",
                                 return_value=(self.ticks, [1.003] * 10, [8] * 10, self.ids)),
                ):
                    if error:
                        with self.assertRaisesRegex(RuntimeError, error):
                            self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=True)
                    else:
                        state = self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=True)
                        np.testing.assert_allclose(state["gravity_trunk"], gravity)
                        self.assertEqual(self.driver.walk_gravity.stamp, 1.009)
                        with self.assertRaisesRegex(RuntimeError, "outside supported walking bounds: 338"):
                            self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=True)
                    self.assertEqual(read.call_count, 2 if error else 3)
                    self.assertEqual(self.driver.accel_recheck_mg, (338, second_mg))
        self.bus.send.assert_not_called()

    def test_partial_accel_recovery_holds_policy_until_next_fresh_normal_sample(self):
        self.driver.imu = Mock()
        self.driver.imu._read.return_value = bytes([3])
        self.driver.tune = tuning
        self.driver.mount = (1, 0, 0, 0)
        self.driver.bias = (0, 0, 0)
        self.driver.recheck_low_accel = True
        for first, third, stamp, allowed in ((386, 800, 1.020, True), (281, 600, 1.028, True),
                                             (386, 581, 1.020, False), (386, 800, 1.040, False)):
            with self.subTest(first=first, third=third, stamp=stamp):
                self.driver.previous_joints = None
                self.driver.accel_recheck_mg = ()
                self.driver.accel_recovery_deadline = None
                self.driver.walk_gravity = radxa.WalkGravity(0.96, (0, 0, -1))
                self.driver.walk_gravity.update(tuning, 0.98, (0, 0, 0), (0, 0, -1), 1000)
                samples = [(t, (0, 0, 0), (0, 0, mg / 1000), True, mg)
                           for t, mg in ((1.0, first), (1.009, 581), (stamp, third))]
                actor = Mock()
                actor.action.return_value = np.zeros(10)
                policy = radxa.BenchPolicy(actor, (self.ids, self.ticks, [1] * 10), hw.RAD_PER_COUNT)
                walk = radxa.SupportedWalk(policy, self.driver)
                with (
                    patch.object(radxa.sensors, "read_imu_sample", side_effect=samples),
                    patch.object(radxa.sensors, "read_joint_telemetry", side_effect=[
                        (self.ticks, [t] * 10, [8] * 10, self.ids) for t in (1.003, stamp + .003)]),
                ):
                    state = self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=True)
                    self.assertTrue(state["hold_walk_goal"])
                    goal = walk.targets(state, self.ticks, self.driver.limits)
                    np.testing.assert_allclose(goal, np.array(self.ticks) * hw.RAD_PER_COUNT)
                    actor.action.assert_not_called()
                    self.assertEqual(walk.frames, 0)
                    if allowed:
                        state = self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=True)
                        self.assertFalse(state["hold_walk_goal"])
                        walk.targets(state, self.ticks, self.driver.limits)
                        actor.action.assert_called_once()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "did not recover"):
                            self.driver.read_state(self.ids, dynamic_imu=True, walking_bus=True)
                self.assertEqual(self.driver.accel_recheck_mg, (first, 581, third))

    def test_low_accel_recheck_rejects_late_and_unready_confirmation(self):
        self.driver.imu = Mock()
        self.driver.imu._read.return_value = bytes([3])
        for stamp, ready in ((1.014, True), (1.01, False), (1.0, True)):
            with self.subTest(stamp=stamp, ready=ready), patch.object(
                radxa.sensors, "read_imu_sample", return_value=(stamp, (0, 0, 0), (0, 0, 1), ready, 1000)
            ):
                with self.assertRaisesRegex(RuntimeError, "No fresh IMU confirmation"):
                    self.driver._recheck_accel(1.0, 338)

    def test_bus_diagnostics_are_read_only_and_require_verified_torque_off(self):
        self.driver.needs_stop = True
        with self.assertRaisesRegex(RuntimeError, "Torque off must be verified"):
            self.driver.report_bus_after_stop()
        self.bus.read.assert_not_called()

        self.driver.needs_stop = False

        def read(sid, address, width):
            if sid == 12:
                raise TimeoutError("no status packet from servo 12")
            return b"\x49" if address == hw.REG_VOLTAGE else b"\x00"

        self.bus.read.side_effect = read
        with patch("builtins.print") as output:
            self.driver.report_bus_after_stop()
        output.assert_any_call("servo_after_stop id=12 error=no status packet from servo 12", flush=True)
        output.assert_any_call("servo_after_stop id=13 voltage=7.3V status=0x00 torque=0", flush=True)
        self.bus.send.assert_not_called()

    def test_standalone_bus_check_opens_serial_without_the_imu_or_policy(self):
        self.bus.read.return_value = b"\x00"
        with (
            patch.object(sys, "argv", ["newya_radxa_driver.py", "--check-servo-bus"]),
            patch.object(radxa, "open_servo_bus", return_value=nullcontext((self.bus, hw))),
            patch.object(radxa, "open_driver") as open_driver,
            patch.object(radxa.runtime, "NewyaPolicy") as load_policy,
            patch("builtins.print"),
        ):
            radxa.main()
        open_driver.assert_not_called()
        load_policy.assert_not_called()
        self.assertEqual(self.bus.read.call_count, 30)
        self.bus.send.assert_not_called()

    def test_bus_watch_reports_missing_ids_without_issuing_motor_commands(self):
        self.bus.read.return_value = b"\x00"
        lost = radxa.sensors.SyncReadTimeout(self.ids[:5], self.ids[5:], 1, 1.0)
        request_order = self.ids[5:] + self.ids[:5]
        full_read = self.ticks, [1.0] * 10, [8.0] * 10, request_order
        with (
            patch.object(radxa.sensors, "read_joint_telemetry", side_effect=[lost, full_read]) as read,
            patch.object(radxa.sensors, "inspect_late_replies", return_value="late_ids=[10]") as late,
            patch.object(radxa.time, "sleep"),
            patch("builtins.print") as output,
        ):
            complete = radxa.watch_servo_bus(self.bus, hw, self.ids, 0.04, right_first_sync_read=True)

        self.assertFalse(complete)
        late.assert_called_once_with(self.bus, hw, lost)
        output.assert_any_call("bus_watch_late_check frame=1 late_ids=[10]")
        self.assertEqual(read.call_args_list,
                         [call(self.bus, hw, self.ids, radxa.WALK_SERVO_READ_S, request_ids=request_order)] * 2)
        output.assert_any_call("bus_watch_frames=1/2 bad_checksum_on_incomplete_frames=1")
        output.assert_any_call("bus_watch_missing_counts 10=1 11=1 12=1 13=1 14=1 20=0 21=0 22=0 23=0 24=0")
        output.assert_any_call(f"bus_watch_last_reply_order={list(request_order)}")
        self.bus.send.assert_not_called()

    def test_bus_watch_rejects_enabled_torque_before_sync_reads(self):
        self.bus.read.return_value = b"\x01"
        with patch.object(radxa.sensors, "read_joint_telemetry") as read:
            with self.assertRaisesRegex(RuntimeError, "Enabled IDs"):
                radxa.watch_servo_bus(self.bus, hw, self.ids, 1)
        read.assert_not_called()

    def test_nudge_moves_only_one_joint_then_returns_before_disarming(self):
        index = self.ids.index(20)
        applied = [tuple(self.hold)]

        def read_state(_):
            return {"servo_pos_rad": applied[-1], "gravity_trunk": (0, 0, -1)}

        with (
            patch.object(self.driver, "read_state", side_effect=read_state),
            patch.object(self.driver, "arm") as arm,
            patch.object(self.driver, "write_targets", side_effect=lambda _, p: applied.append(tuple(p))),
            patch.object(self.driver, "stop") as stop,
            patch.object(radxa.time, "sleep"),
        ):
            radxa.hold_test(self.driver, 2, True, (20, self.ticks[index] + 100))
        arm.assert_called_once_with(self.ids, tuple(self.hold))
        stop.assert_called_once_with(self.ids)
        self.assertEqual(len(applied), 101)
        self.assertEqual(applied[-1], applied[0])
        excursions = [goal[index] - self.hold[index] for goal in applied]
        self.assertGreater(math.degrees(max(excursions)), 2.9)
        self.assertLessEqual(math.degrees(max(excursions)), 3)
        for goal in applied:
            self.assertEqual(goal[:index], applied[0][:index])
            self.assertEqual(goal[index + 1:], applied[0][index + 1:])

    def test_nudge_endpoint_outside_register_limits_is_rejected_before_arming(self):
        index = self.ids.index(20)
        self.driver.limits[index] = 1000, self.ticks[index] + 10
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1)}
        with (
            patch.object(self.driver, "read_state", return_value=state),
            patch.object(self.driver, "arm") as arm,
        ):
            with self.assertRaisesRegex(RuntimeError, "outside register limits"):
                radxa.hold_test(self.driver, 2, True, (20, self.ticks[index] + 100))
        arm.assert_not_called()

    def test_shadow_evaluates_each_frame_without_writing_policy_targets(self):
        home_ticks = [tick + 100 for tick in self.ticks]
        directions = [1] * 9 + [-1]
        policy = Mock()
        policy.action.return_value = np.full(10, 2.0, dtype=np.float32)
        shadow = radxa.BenchPolicy(policy, (self.ids, home_ticks, directions), hw.RAD_PER_COUNT)
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1),
                 "servo_vel_rad_s": [0] * 10, "gyro_trunk_rad_s": (0, 0, 0)}

        with (
            patch.object(self.driver, "read_state", return_value=state),
            patch.object(self.driver, "arm"),
            patch.object(self.driver, "write_targets") as write,
            patch.object(self.driver, "stop") as stop,
            patch.object(radxa.time, "sleep"),
        ):
            radxa.hold_test(self.driver, 0.04, True, policy=shadow)

        self.assertEqual(write.call_args_list, [call(self.ids, self.hold)] * 2)
        stop.assert_called_once_with(self.ids)
        self.assertEqual(policy.action.call_count, 2)
        first_observation, second_observation = [args.args[0] for args in policy.action.call_args_list]
        np.testing.assert_allclose(first_observation[6:16], -100 * hw.RAD_PER_COUNT * np.array(directions))
        np.testing.assert_array_equal(first_observation[26:36], np.zeros(10))
        np.testing.assert_array_equal(second_observation[26:36], np.full(10, 2.0))
        self.assertEqual(shadow.outside_limits, set(self.ids))

    def test_limited_policy_clamps_each_goal_and_returns_to_start(self):
        self.driver.limits[0] = 1000, self.ticks[0] + 5
        self.driver.limits[-1] = self.ticks[-1] - 6, 3000
        directions = [1] * 5 + [-1] * 5
        policy = Mock()
        policy.action.return_value = np.full(10, 2.0, dtype=np.float32)
        bench = radxa.BenchPolicy(policy, (self.ids, self.ticks, directions), hw.RAD_PER_COUNT)
        applied = [self.ticks]

        def read_state(_):
            self.driver.previous_joints = applied[-1], 1.0
            return {"servo_pos_rad": np.array(applied[-1]) * hw.RAD_PER_COUNT,
                    "gravity_trunk": (0, 0, -1), "servo_vel_rad_s": [0] * 10,
                    "gyro_trunk_rad_s": (0, 0, 0)}

        def write_targets(_, positions):
            ticks, _ = self.driver._goal_values(positions)
            applied.append(ticks)

        with (
            patch.object(self.driver, "read_state", side_effect=read_state),
            patch.object(self.driver, "arm"),
            patch.object(self.driver, "write_targets", side_effect=write_targets),
            patch.object(self.driver, "stop") as stop,
            patch.object(radxa.time, "sleep"),
        ):
            radxa.hold_test(self.driver, 3, True, policy=bench, limited=True)

        stop.assert_called_once_with(self.ids)
        self.assertEqual(policy.action.call_count, 150)
        offsets = np.array(applied) - self.ticks
        np.testing.assert_array_equal(offsets.max(axis=0), [5, 34, 34, 34, 34, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(offsets.min(axis=0), [0, 0, 0, 0, 0, -34, -34, -34, -34, -6])
        self.assertLessEqual(np.max(np.abs(np.diff(offsets, axis=0))), 2)
        np.testing.assert_array_equal(offsets[-1], np.zeros(10))

    def test_supported_stand_cues_load_transfer_while_holding_the_same_goal(self):
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1)}
        joint_map = self.ids, self.ticks, [1] * 10
        applied = []
        stage_log = []

        def record(text, **kwargs):
            if text.startswith(("torque_on=", "stand_stage=")):
                stage_log.append((len(applied), text))

        with (
            patch.object(self.driver, "read_state", return_value=state),
            patch.object(self.driver, "arm") as arm,
            patch.object(self.driver, "write_targets", side_effect=lambda _, p: applied.append(p)),
            patch.object(self.driver, "stop") as stop,
            patch.object(radxa.time, "sleep"),
            patch("builtins.print", side_effect=record),
        ):
            radxa.hold_test(self.driver, 9, True, stand_map=joint_map)

        arm.assert_called_once_with(self.ids, self.hold)
        stop.assert_called_once_with(self.ids)
        self.assertEqual(applied, [self.hold] * 450)
        self.assertEqual(stage_log, [
            (0, "torque_on=verified"), (0, "stand_stage=keep_support"),
            (150, "stand_stage=partial_load"), (300, "stand_stage=take_weight_back"),
        ])

    def test_supported_stand_stops_sending_goals_when_tilt_exceeds_guard(self):
        upright = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1)}
        tilted = {"servo_pos_rad": self.hold,
                  "gravity_trunk": (math.sin(math.radians(20)), 0, -math.cos(math.radians(20)))}
        joint_map = self.ids, self.ticks, [1] * 10
        with (
            patch.object(self.driver, "read_state", side_effect=[upright, upright, tilted]),
            patch.object(self.driver, "arm"),
            patch.object(self.driver, "write_targets") as write,
            patch.object(radxa.time, "sleep"),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Trunk tilt 20.0 deg exceeded 15 deg"):
                radxa.hold_test(self.driver, 9, True, stand_map=joint_map)
        write.assert_called_once_with(self.ids, self.hold)

    def test_supported_home_alignment_reaches_home_before_loading(self):
        stand_home = np.array(self.ticks) + np.array([-210, 225, -35, 0, 15] * 2)
        joint_map = self.ids, stand_home, [1] * 10
        applied = [self.ticks]
        stage_log = []

        def read_state(_):
            return {"servo_pos_rad": np.array(applied[-1]) * hw.RAD_PER_COUNT,
                    "gravity_trunk": (0, 0, -1)}

        def write_targets(_, positions):
            applied.append(self.driver._goal_values(positions)[0])

        def record(text, **kwargs):
            if text.startswith("stand_stage="):
                stage_log.append((len(applied) - 1, text, applied[-1]))

        with (
            patch.object(self.driver, "read_state", side_effect=read_state),
            patch.object(self.driver, "arm") as arm,
            patch.object(self.driver, "write_targets", side_effect=write_targets),
            patch.object(self.driver, "stop") as stop,
            patch.object(radxa.time, "sleep"),
            patch("builtins.print", side_effect=record),
        ):
            radxa.hold_test(self.driver, 12, True, stand_map=joint_map, align_home=True)

        arm.assert_called_once()
        stop.assert_called_once_with(self.ids)
        self.assertEqual(len(applied), 601)
        self.assertLessEqual(np.max(np.abs(np.diff(applied, axis=0))), 2)
        self.assertEqual(stage_log, [
            (0, "stand_stage=align_home", self.ticks),
            (150, "stand_stage=lower_feet", stand_home.tolist()),
            (300, "stand_stage=partial_load", stand_home.tolist()),
            (450, "stand_stage=take_weight_back", stand_home.tolist()),
        ])
        np.testing.assert_array_equal(applied[151:], np.tile(stand_home, (450, 1)))

    def test_candidate_home_reports_body_imu_during_feet_only_window(self):
        self.driver.tune = tuning
        self.driver.mount = (0, 0, 0, 1)  # 180 degrees around z
        accel = (0.1, 0, 1.0)
        gravity = tuning.projected_gravity((-0.1, 0, 1.0))
        state = {"servo_pos_rad": self.hold, "gravity_trunk": gravity, "accel_sensor_g": accel,
                 "gyro_trunk_rad_s": (0, math.pi / 180, 0)}
        phases = (4, 4, 4, 5, 4)
        with (
            patch.object(self.driver, "read_state", return_value=state),
            patch.object(self.driver, "arm"),
            patch.object(self.driver, "write_targets") as write,
            patch.object(self.driver, "stop") as stop,
            patch.object(radxa.time, "sleep"),
            patch("builtins.print") as output,
        ):
            radxa.hold_test(self.driver, sum(phases), True,
                            stand_map=(self.ids, self.ticks, [1] * 10), align_home=True,
                            stand_phase_seconds=phases, test_feet_only=True)
        messages = [call.args[0] for call in output.call_args_list]
        feet = [msg for msg in messages if msg.startswith("stance stage=feet_only ")]
        self.assertEqual(len(feet), 5)
        self.assertIn("forward_deg=+5.7", feet[0])
        self.assertIn("accel_mg=1005 accel_xyz_mg=(-100, 0, 1000)", feet[0])
        self.assertIn("gyro_xyz_deg_s=(0.0, 1.0, 0.0)", feet[0])
        self.assertIn("feet_only_peak_tilt_deg=5.71 feet_only_peak_joint_error_deg=0.00", messages)
        self.assertEqual(write.call_count, 1050)
        stop.assert_called_once_with(self.ids)

    def test_supported_home_alignment_checks_reachable_travel_before_arming(self):
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1)}
        joint_map = self.ids, np.array(self.ticks) + 300, [1] * 10
        with (
            patch.object(self.driver, "read_state", return_value=state),
            patch.object(self.driver, "arm") as arm,
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(RuntimeError, "too far from HOME"):
                radxa.hold_test(self.driver, 12, True, stand_map=joint_map, align_home=True)
        arm.assert_not_called()

    def test_forward_stand_trim_uses_calibrated_direction_and_preserves_home(self):
        home = np.array(self.ticks)
        directions = np.ones(10, dtype=int)
        directions[4] = -1
        expected = home.copy()
        expected[[4, 9]] += 3
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1)}
        with (
            patch.object(self.driver, "read_state", return_value=state),
            patch.object(self.driver, "arm"), patch.object(self.driver, "stop"),
            patch.object(self.driver, "write_targets") as write,
            patch.object(radxa.time, "sleep"), patch("builtins.print"),
        ):
            radxa.hold_test(self.driver, 12, True, stand_map=(self.ids, home, directions),
                            align_home=True, stand_forward_trim=True)
        ticks, _ = self.driver._goal_values(write.call_args.args[1])
        np.testing.assert_array_equal(ticks, expected)
        np.testing.assert_array_equal(home, self.ticks)

    def test_supported_walk_only_runs_policy_after_confirmation(self):
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1),
                 "servo_vel_rad_s": [0] * 10, "gyro_trunk_rad_s": (0, 0, 0), "accel_sensor_g": (0, 0, 1)}
        joint_map = self.ids, self.ticks, [1] * 10
        for start, seconds in ((False, 1), (True, 1), (True, 0.5)):
            with self.subTest(start=start, seconds=seconds):
                actor = Mock()
                actor.action.return_value = np.full(10, 2.0, dtype=np.float32)
                policy = radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT)
                walk = radxa.SupportedWalk(policy, self.driver, seconds=seconds)
                trace = []
                goals = []
                walk_goals = []

                def write_targets(_, positions):
                    goals.append(self.driver._goal_values(positions)[0])
                    if len(walk_goals) < walk.frames:
                        walk_goals.append(goals[-1])

                with (
                    patch.object(walk, "ready") as ready,
                    patch.object(walk, "start_requested", return_value=start),
                    patch.object(self.driver, "read_state", return_value=state),
                    patch.object(self.driver, "arm"),
                    patch.object(self.driver, "write_targets", side_effect=write_targets),
                    patch.object(self.driver, "stop") as stop,
                    patch.object(radxa.time, "sleep"),
                    patch("builtins.print"),
                ):
                    radxa.hold_test(self.driver, 16, True, stand_map=joint_map, align_home=True,
                                    walk=walk, start_trace=trace)

                ready.assert_called_once()
                stop.assert_called_once_with(self.ids)
                self.assertEqual(actor.action.call_count, round(50 * seconds) if start else 0)
                self.assertEqual([row[1] for row in trace], list(range(len(walk_goals) + 1)) if start else [])
                if start:
                    np.testing.assert_array_equal([row[5] for row in trace], [self.ticks, *walk_goals])
                offsets = np.rad2deg((np.array(goals) - self.ticks) * hw.RAD_PER_COUNT)
                if start:
                    entry = np.rad2deg((np.array(walk_goals) - self.ticks) * hw.RAD_PER_COUNT)
                    self.assertLess(np.max(np.abs(entry[0])), 0.2)
                    self.assertLess(np.max(np.abs(entry[:6])), 4.0)
                    self.assertGreater(np.max(entry[-1]), 15)
                else:
                    self.assertFalse(np.any(offsets))
                self.assertLessEqual(np.max(np.abs(offsets)), 16)
                np.testing.assert_array_equal(offsets[-1], np.zeros(10))

    def test_supported_walk_blends_from_trimmed_stance_to_calibrated_policy_goal(self):
        actor = Mock()
        actor.action.return_value = np.zeros(10, dtype=np.float32)
        joint_map = self.ids, self.ticks, [1] * 10
        policy = radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT)
        walk = radxa.SupportedWalk(policy, self.driver, gentle_start=True)
        ticks = np.array(self.ticks)
        stance = ticks.copy()
        stance[[4, 9]] += [-3, 3]
        writes = []

        def read_state(_, **kwargs):
            self.driver.previous_joints = ticks.copy(), 1.0
            return {"servo_pos_rad": ticks * hw.RAD_PER_COUNT, "gravity_trunk": (0, 0, -1),
                    "servo_vel_rad_s": np.zeros(10), "gyro_trunk_rad_s": (0, 0, 0)}

        def write_targets(_, positions):
            ticks[:] = self.driver._goal_values(positions)[0]
            writes.append((walk.frames, ticks.copy()))

        with (
            patch.object(walk, "ready"), patch.object(walk, "start_requested", return_value=True),
            patch.object(self.driver, "read_state", side_effect=read_state),
            patch.object(self.driver, "arm"), patch.object(self.driver, "stop"),
            patch.object(self.driver, "write_targets", side_effect=write_targets),
            patch.object(radxa.time, "sleep"), patch("builtins.print"),
        ):
            radxa.hold_test(self.driver, 16, True, stand_map=joint_map, align_home=True,
                            walk=walk, stand_forward_trim=True)
        entry = next(i for i, (frames, _) in enumerate(writes) if frames == 1)
        np.testing.assert_array_equal(writes[entry - 1][1], stance)
        np.testing.assert_array_equal(writes[entry][1], stance)
        np.testing.assert_array_equal(writes[entry + 49][1], self.ticks)
        np.testing.assert_array_equal(policy.home_ticks, self.ticks)

    def test_supported_walk_bounds_reversals_and_rejects_incompatible_feedback(self):
        joint_map = self.ids, self.ticks, [1] * 10
        actor = Mock()
        actor.action.side_effect = [np.full(10, sign) for sign in ([1] * 24 + [-1] * 10 + [1])]
        policy = radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT)
        walk = radxa.SupportedWalk(policy, self.driver)
        state = {"gravity_trunk": (0, 0, -1), "gyro_trunk_rad_s": (0, 0, 0),
                 "servo_vel_rad_s": np.zeros(10)}
        measured = np.array(self.ticks)
        for frame in range(34):
            goal = np.rint(walk.targets(state, measured, self.driver.limits) / hw.RAD_PER_COUNT)
            self.assertLessEqual(np.max(np.abs(goal - measured)), walk.max_step)
            if frame == 24:
                self.assertTrue(np.all(goal < measured))
            measured = goal
        measured[3] = walk.maximum[3]
        with self.assertRaisesRegex(RuntimeError, "command step and tracking limits"):
            walk.targets(state, measured, self.driver.limits)

    def test_gentle_start_caps_reversals_through_the_first_half_second(self):
        state = {"gravity_trunk": (0, 0, -1), "gyro_trunk_rad_s": (0, 0, 0),
                 "servo_vel_rad_s": np.zeros(10)}
        actor = Mock()
        joint_map = self.ids, self.ticks, [1] * 10
        walk = radxa.SupportedWalk(radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT),
                                   self.driver, gentle_start=True)
        measured = np.array(self.ticks)
        for frame in range(50):
            actor.action.return_value = np.full(10, (-1) ** frame)
            goal = np.rint(walk.targets(state, measured, self.driver.limits) / hw.RAD_PER_COUNT)
            limit_deg = 2 + 2 * min(frame / 25, 1)
            limit_ticks = int(np.deg2rad(limit_deg) / hw.RAD_PER_COUNT)
            delta = np.max(np.abs(goal - measured))
            self.assertLessEqual(delta, limit_ticks)
            if frame in (12, 25, 49):
                self.assertEqual(delta, limit_ticks)
            measured = goal

    def test_supported_walk_accepts_later_enter_and_skips_one_late_cycle(self):
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1),
                 "servo_vel_rad_s": [0] * 10, "gyro_trunk_rad_s": (0, 0, 0)}
        joint_map = self.ids, self.ticks, [1] * 10
        actor = Mock()
        actor.action.return_value = np.full(10, 0.2, dtype=np.float32)
        walk = radxa.SupportedWalk(radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT), self.driver)
        clock = [0.0]
        policy_write_times = []
        events = []

        def sleep(duration):
            clock[0] += duration

        def write_targets(_, positions):
            if len(policy_write_times) < walk.frames:
                policy_write_times.append(clock[0])
            clock[0] += 0.0218 if len(policy_write_times) == 1 else 0.010

        def record(text, **kwargs):
            events.append((clock[0], text))

        with (
            patch.object(walk, "ready") as ready,
            patch.object(walk, "start_requested", side_effect=lambda: clock[0] >= 17.0),
            patch.object(self.driver, "read_state", return_value=state),
            patch.object(self.driver, "arm"),
            patch.object(self.driver, "write_targets", side_effect=write_targets),
            patch.object(self.driver, "stop") as stop,
            patch.object(radxa.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(radxa.time, "sleep", side_effect=sleep),
            patch("builtins.print", side_effect=record),
        ):
            radxa.hold_test(self.driver, 30, True, stand_map=joint_map, align_home=True,
                            walk=walk, stand_phase_seconds=radxa.LONG_WALK_PHASES_S)

        ready.assert_called_once()
        stop.assert_called_once_with(self.ids)
        self.assertEqual(len(policy_write_times), 50)
        accepted_at = next(t for t, value in events if value == "walk_stage=walking")
        self.assertAlmostEqual(policy_write_times[0] + 0.0218, accepted_at)
        self.assertAlmostEqual(policy_write_times[1] - policy_write_times[0], 0.04)
        self.assertIn("walk_frames=50/50 deadline_overruns=1", [value for _, value in events])
        self.assertLess(clock[0], 23)

    def test_two_second_walk_reports_successful_writes_and_reason(self):
        args = ["driver", "--supported-walk", "--walk-seconds", "2", "--seconds", "30",
                "--joints", "home.csv", "--arm"]
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1),
                 "servo_vel_rad_s": np.zeros(10), "gyro_trunk_rad_s": (0, 0, 0)}
        for result in ("completed", "aborted", "not_started"):
            with self.subTest(result=result):
                actor = Mock()
                actor.action.return_value = np.zeros(10)
                walking_sample = False
                attempts = 0
                sent = 0

                def read_state(_, **kwargs):
                    nonlocal walking_sample, attempts
                    walking_sample = kwargs.get("walking_bus", False)
                    if walking_sample:
                        attempts += 1
                        if attempts in (10, 70):
                            raise radxa.JointReadTimeout("missing sample")
                        if result == "completed" and attempts == 17:
                            return {**state, "hold_walk_goal": True}
                    return state

                def write_targets(_, positions):
                    nonlocal sent
                    if walking_sample:
                        if result == "aborted" and sent == 65:
                            raise OSError("write failed")
                        sent += 1

                with (
                    patch.object(sys, "argv", args), patch.object(sys.stdin, "isatty", return_value=True),
                    patch.object(radxa.signal, "signal"), patch.object(radxa.time, "sleep"),
                    patch.object(radxa.runtime, "NewyaPolicy", return_value=actor),
                    patch.object(radxa.sensors, "load_map", return_value=(self.ids, self.ticks, [1] * 10)),
                    patch.object(radxa, "open_driver", return_value=nullcontext(self.driver)),
                    patch.object(self.driver, "read_state", side_effect=read_state),
                    patch.object(self.driver, "arm"), patch.object(self.driver, "stop"),
                    patch.object(self.driver, "write_targets", side_effect=write_targets),
                    patch.object(radxa.SupportedWalk, "ready"),
                    patch.object(radxa.SupportedWalk, "start_requested", return_value=result != "not_started"),
                    patch("builtins.print") as output,
                ):
                    if result == "aborted":
                        with self.assertRaisesRegex(OSError, "write failed"):
                            radxa.main()
                        self.assertEqual(sent, 65)
                        output.assert_any_call("walk_result=aborted walk_frames_sent=65/100 reason=write failed",
                                               flush=True)
                    else:
                        radxa.main()
                        expected = 100 if result == "completed" else 0
                        self.assertEqual(sent, expected + int(result == "completed"))
                        output.assert_any_call(f"walk_result={result} walk_frames_sent={expected}/100", flush=True)
                        if sent:
                            output.assert_any_call("walk_dropped_samples=2")

    def test_trial_preparation_late_write_at_frame_545(self):
        self.driver.imu_trial = True
        joint_map = self.ids, self.ticks, [1] * 10
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1),
                 "servo_vel_rad_s": [0] * 10, "gyro_trunk_rad_s": (0, 0, 0)}
        for delays, abort_frame in (({545: 0.0212}, None), ({545: 0.031}, 545),
                                    ({545: 0.0212, 550: 0.0212}, 550)):
            with self.subTest(delays=delays):
                clock = [0.0]
                actor = Mock()
                actor.action.return_value = np.zeros(10)
                walk = radxa.SupportedWalk(radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT),
                                           self.driver, seconds=0.5)

                def read_state(_, **kwargs):
                    frame = 1 + round(clock[0] / radxa.runtime.PERIOD_S)
                    clock[0] += delays.get(frame, 0)
                    return state

                def sleep(duration):
                    clock[0] += duration

                with (
                    patch.object(walk, "ready"),
                    patch.object(walk, "start_requested", side_effect=lambda: clock[0] >= 12),
                    patch.object(self.driver, "read_state", side_effect=read_state),
                    patch.object(self.driver, "arm"), patch.object(self.driver, "write_targets"),
                    patch.object(self.driver, "stop"), patch.object(radxa.time, "sleep", side_effect=sleep),
                    patch.object(radxa.time, "monotonic", side_effect=lambda: clock[0]), patch("builtins.print"),
                ):
                    if abort_frame:
                        with self.assertRaisesRegex(RuntimeError, f"frame {abort_frame}/1500 missed its deadline"):
                            radxa.hold_test(self.driver, 30, True, stand_map=joint_map, align_home=True,
                                            walk=walk, stand_phase_seconds=radxa.LONG_WALK_PHASES_S)
                        self.assertEqual(walk.sent_frames, 0)
                    else:
                        radxa.hold_test(self.driver, 30, True, stand_map=joint_map, align_home=True,
                                        walk=walk, stand_phase_seconds=radxa.LONG_WALK_PHASES_S)
                        self.assertEqual(walk.sent_frames, 25)

    def test_four_second_trial_handles_one_late_first_inference(self):
        self.driver.imu_trial = True
        joint_map = self.ids, self.ticks, [1] * 10
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1),
                 "servo_vel_rad_s": [0] * 10, "gyro_trunk_rad_s": (0, 0, 0)}
        for latency in (0.027, 0.037):
            with self.subTest(latency=latency):
                clock = [0.0]
                actor = Mock()
                def infer(_):
                    if actor.action.call_count == 1:
                        clock[0] += latency
                    return np.zeros(10)
                actor.action.side_effect = infer
                def sleep(duration):
                    clock[0] += duration
                policy = radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT)
                walk = radxa.SupportedWalk(policy, self.driver, gentle_start=True, seconds=4)
                with (
                    patch.object(walk, "ready"), patch.object(walk, "start_requested", return_value=True),
                    patch.object(self.driver, "read_state", return_value=state),
                    patch.object(self.driver, "arm"), patch.object(self.driver, "write_targets"),
                    patch.object(self.driver, "stop"), patch.object(radxa.time, "sleep", side_effect=sleep),
                    patch.object(radxa.time, "monotonic", side_effect=lambda: clock[0]), patch("builtins.print"),
                ):
                    if latency > radxa.TRIAL_CYCLE_LIMIT_S:
                        with self.assertRaisesRegex(RuntimeError, "missed its deadline before writing"):
                            radxa.hold_test(self.driver, 30, True, stand_map=joint_map, align_home=True,
                                            walk=walk, stand_phase_seconds=radxa.LONG_WALK_PHASES_S)
                        self.assertEqual(walk.sent_frames, 0)
                    else:
                        radxa.hold_test(self.driver, 30, True, stand_map=joint_map, align_home=True,
                                        walk=walk, stand_phase_seconds=radxa.LONG_WALK_PHASES_S)
                        self.assertEqual(walk.sent_frames, 200)

    def test_first_walking_sample_uses_selected_motion_tilt_guard(self):
        joint_map = self.ids, self.ticks, [1] * 10
        for trial, degrees in ((False, 11.1), (False, 15.0), (False, 15.1), (True, 25.9), (True, 40.1)):
            with self.subTest(trial=trial, degrees=degrees):
                self.driver.imu_trial = trial
                limit = 40 if trial else 15
                tilt = math.radians(degrees)
                leaned_back = (-math.sin(tilt), 0, -math.cos(tilt))
                actor = Mock()
                actor.action.return_value = np.zeros(10)
                walk = radxa.SupportedWalk(radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT), self.driver)
                def read_state(_, **kwargs):
                    gravity = leaned_back if kwargs.get("dynamic_imu") else (0, 0, -1)
                    return {"servo_pos_rad": self.hold, "gravity_trunk": gravity,
                            "servo_vel_rad_s": [0] * 10, "gyro_trunk_rad_s": (0, 0, 0)}

                with (
                    patch.object(walk, "ready"),
                    patch.object(walk, "start_requested", return_value=True),
                    patch.object(self.driver, "read_state", side_effect=read_state),
                    patch.object(self.driver, "arm"), patch.object(self.driver, "write_targets"),
                    patch.object(self.driver, "stop"), patch.object(radxa.time, "sleep"),
                    patch("builtins.print"),
                ):
                    if degrees > limit:
                        with self.assertRaisesRegex(RuntimeError, f"Trunk tilt {degrees:.1f} deg exceeded {limit} deg"):
                            radxa.hold_test(self.driver, 16, True, stand_map=joint_map, align_home=True, walk=walk)
                    else:
                        radxa.hold_test(self.driver, 16, True, stand_map=joint_map, align_home=True, walk=walk)
                self.assertEqual(actor.action.call_count, 0 if degrees > limit else 50)

    def test_supported_walk_stops_before_checking_a_dropped_servo(self):
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1),
                 "servo_vel_rad_s": [0] * 10, "gyro_trunk_rad_s": (0, 0, 0)}
        joint_map = self.ids, self.ticks, [1] * 10
        actor = Mock()
        actor.action.return_value = np.full(10, 0.2, dtype=np.float32)
        walk = radxa.SupportedWalk(radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT), self.driver)
        events = []

        def state_or_timeout(_, **kwargs):
            if walk.frames:
                raise radxa.JointReadTimeout("no status packet from servo 13")
            return state

        with (
            patch.object(walk, "ready"),
            patch.object(walk, "start_requested", return_value=True),
            patch.object(self.driver, "read_state", side_effect=state_or_timeout),
            patch.object(self.driver, "arm"),
            patch.object(self.driver, "write_targets") as write,
            patch.object(self.driver, "stop", side_effect=lambda _: events.append("stop")),
            patch.object(self.driver, "report_bus_after_stop", side_effect=lambda: events.append("report")),
            patch.object(radxa.time, "sleep"),
            patch("builtins.print") as output,
        ):
            with self.assertRaisesRegex(radxa.JointReadTimeout, "no status packet from servo 13"):
                radxa.hold_test(self.driver, 16, True, stand_map=joint_map, align_home=True, walk=walk)
        self.assertEqual(events, ["stop", "report"])
        self.assertEqual(write.call_count, 402)
        output.assert_any_call("walk_abort_frame=404/800 walk_frames_sent=1/50", flush=True)

    def test_supported_walk_holds_last_command_for_one_incomplete_joint_read(self):
        state = {"servo_pos_rad": self.hold, "gravity_trunk": (0, 0, -1),
                 "servo_vel_rad_s": [0] * 10, "gyro_trunk_rad_s": (0, 0, 0)}
        joint_map = self.ids, self.ticks, [1] * 10
        actor = Mock()
        actor.action.return_value = np.full(10, 0.2, dtype=np.float32)
        walk = radxa.SupportedWalk(radxa.BenchPolicy(actor, joint_map, hw.RAD_PER_COUNT), self.driver)
        missing = []

        def read_state(_, **kwargs):
            if walk.frames == 7 and not missing:
                missing.append(walk.frames)
                timeout = radxa.sensors.SyncReadTimeout([12], [13], 1, 1.0)
                raise radxa.JointReadTimeout(str(timeout)) from timeout
            return state

        with (
            patch.object(walk, "ready"),
            patch.object(walk, "start_requested", return_value=True),
            patch.object(self.driver, "read_state", side_effect=read_state),
            patch.object(radxa.sensors, "inspect_late_replies", return_value="late_ids=[12]") as late,
            patch.object(self.driver, "arm"),
            patch.object(self.driver, "write_targets"),
            patch.object(self.driver, "stop") as stop,
            patch.object(radxa.time, "sleep"),
            patch("builtins.print") as output,
        ):
            radxa.hold_test(self.driver, 16, True, stand_map=joint_map, align_home=True, walk=walk)
        self.assertEqual(actor.action.call_count, 50)
        self.assertEqual(missing, [7])
        late.assert_called_once()
        output.assert_any_call("walk_late_check frame=409 late_ids=[12]", flush=True)
        stop.assert_called_once_with(self.ids)
        output.assert_any_call("walk_first_read_dropout frame=409 sync read missing=[12] "
                               "received=[13] bad_checksum=1", flush=True)
