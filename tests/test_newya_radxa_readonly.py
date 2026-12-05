import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from radxa_10servo_patch import hard_walk
from scripts import newya_radxa_readonly as probe


class NewyaRadxaTests(unittest.TestCase):
    def test_motion_read_preserves_out_of_order_packets_and_reports_checksum_errors(self):
        def status_packet(sid, data):
            body = bytes([sid, len(data) + 2, 0]) + data
            return b"\xff\xff" + body + bytes([hard_walk.checksum(body)])

        twelve = status_packet(12, b"\x96\x07\x00\x00\x00\x00\x50")
        thirteen = status_packet(13, b"\x48\x08\x00\x00\x00\x00\x53")
        corrupt = twelve[:-1] + bytes([twelve[-1] ^ 0x01])
        bus = Mock(fd=3, rx=bytearray())
        with (
            patch.object(probe.select, "select", return_value=([3], [], [])),
            patch.object(probe.os, "read", side_effect=(thirteen[:8], thirteen[8:] + corrupt)),
            patch.object(probe.time, "monotonic", side_effect=(1.0, 1.001, 1.002, 1.003, 1.004, 1.009)),
        ):
            with self.assertRaises(probe.SyncReadTimeout) as error:
                probe.read_joint_telemetry(bus, hard_walk, (12, 13), 0.008)
        self.assertEqual(error.exception.received, (13,))
        self.assertEqual(error.exception.missing, (12,))
        self.assertEqual(error.exception.bad_checksum, 1)

        with (
            patch.object(probe.select, "select", return_value=([3], [], [])),
            patch.object(probe.os, "read", return_value=thirteen + twelve),
            patch.object(probe.time, "monotonic", side_effect=(1.0, 1.001, 1.002, 1.003)),
        ):
            ticks, _, volts, replies = probe.read_joint_telemetry(bus, hard_walk, (12, 13), 0.008)
        self.assertEqual(ticks, [1942, 2120])
        self.assertEqual(volts, [8.0, 8.3])
        self.assertEqual(replies, (13, 12))

        with (
            patch.object(probe.select, "select", return_value=([3], [], [])),
            patch.object(probe.os, "read", return_value=thirteen + twelve),
            patch.object(probe.time, "monotonic", side_effect=(1.0, 1.001, 1.002, 1.003)),
        ):
            ticks, _, volts, replies = probe.read_joint_telemetry(
                bus, hard_walk, (12, 13), 0.008, request_ids=(13, 12),
            )
        self.assertEqual(bus.send.call_args.args[0][-3:-1], bytes([13, 12]))
        self.assertEqual(ticks, [1942, 2120])
        self.assertEqual(volts, [8.0, 8.3])
        self.assertEqual(replies, (13, 12))

    def test_left_first_late_packet_is_diagnostic_only(self):
        ids = (10, 11, 12, 13, 14, 20, 21, 22, 23, 24)
        packets = []
        for sid in ids:
            body = bytes([sid, 9, 0]) + bytes(7)
            packets.append(b"\xff\xff" + body + bytes([hard_walk.checksum(body)]))
        bus = Mock(fd=3, rx=bytearray())
        with (
            patch.object(probe.select, "select", return_value=([3], [], [])),
            patch.object(probe.os, "read", side_effect=(b"".join(packets[:8]) + packets[8][:5],
                                                       packets[8][5:], BlockingIOError())),
            patch.object(probe.time, "monotonic", side_effect=(1.0, 1.001, 1.004, 1.005, 1.010, 1.019)),
        ):
            with self.assertRaises(probe.SyncReadTimeout) as error:
                probe.read_joint_telemetry(bus, hard_walk, ids, 0.008)
            self.assertEqual(error.exception.received, ids[:8])
            self.assertEqual(error.exception.missing, (23, 24))
            self.assertEqual(probe.inspect_late_replies(bus, hard_walk, error.exception),
                             "late_ids=[23] still_missing=[24] checked_at_ms=19.00 late_bad_checksum=0")
        bus.send.assert_called_once()
        self.assertEqual(bus.send.call_args.args[0][-11:-1], bytes(ids))

    def test_sync_read_requests_all_ids_once(self):
        bus = Mock(timeout=0.040)
        bus.request.return_value = b"\x23\x01"
        bus.receive.return_value = b"\x12\x80"

        with patch.object(probe.time, "monotonic", side_effect=(1.0, 1.001, 1.002)):
            ticks, timestamps = probe.read_joints_sync(bus, hard_walk, (10, 20))

        bus.request.assert_called_once_with(
            b"\xff\xff\xfe\x06\x82\x38\x02\x0a\x14\x21", 10, 2, retries=0
        )
        self.assertEqual(bus.receive.call_args.args, (20, 2))
        self.assertAlmostEqual(bus.receive.call_args.kwargs["timeout"], 0.039)
        self.assertEqual(ticks, [0x123, -0x12])
        self.assertEqual(timestamps[0], timestamps[1])

    def test_readonly_map_uses_joint_names_and_rejects_duplicate_ids(self):
        ids = tuple(reversed(probe.ID_SCAN_ORDER))
        rows = [f"{name},{sid},-1,2000" for name, sid in zip(probe.runtime.JOINT_NAMES, ids)]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "joints.csv"
            header = "joint,id,direction,home_ticks\n"
            path.write_text(header + "\n".join(reversed(rows)), encoding="utf-8")
            self.assertEqual(probe.load_map(path)[0], ids)
            rows[0] = f"{probe.runtime.JOINT_NAMES[0]},{ids[1]},-1,2000"
            path.write_text(header + "\n".join(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "physical ID"):
                probe.load_map(path)

    def test_velocity_wrap_direction_and_per_joint_sample_time(self):
        previous = ([4095] * 10, [1.0] * 10)
        times = [1.01, 1.02] + [1.01] * 8
        home_ticks = [4095] * 10
        direction = [-1] * 10
        position, velocity = probe.joint_state(
            [1] * 10, times, previous, home_ticks, direction, 0.001
        )
        self.assertAlmostEqual(position[4], float(probe.runtime.HOME[4]) - 0.002)
        self.assertAlmostEqual(velocity[0], -0.2)
        self.assertAlmostEqual(velocity[1], -0.1)
        with self.assertRaisesRegex(RuntimeError, "distinct"):
            probe.joint_state([1] * 10, [1.0] * 10, previous, home_ticks, direction, 0.001)
