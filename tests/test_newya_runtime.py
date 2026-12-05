import unittest
from unittest.mock import patch

import numpy as np

from scripts import newya_runtime as runtime


class NewyaRuntimeTests(unittest.TestCase):
    def test_observation_layout(self):
        obs = runtime.observation(
            [1, 2, 3], [0, 0, -1], runtime.HOME + 0.25, range(10),
            range(10, 20), [0.10, 0.20, 0.30],
        )
        self.assertEqual(obs.dtype, np.float32)
        np.testing.assert_allclose(obs, [
            1, 2, 3, 0, 0, -1, *([0.25] * 10), *range(20),
            0.1, 0.2, 0.3, *([0] * 6),
        ])

    def test_sensor_mapping_and_stop_on_stale_sample(self):
        from unittest.mock import Mock

        driver = Mock()
        policy = Mock()
        directions = np.array([-1, 1] * 5)
        zeros = np.arange(10) * 0.1
        config = runtime.Calibration(
            zeros, directions, np.full(10, -0.2), np.full(10, 0.2),
            np.full(10, 0.3), 0.9,
        )
        driver.read_state.return_value = {
            "sampled_at": 1.0,
            "servo_pos_rad": zeros + directions * runtime.HOME,
            "servo_vel_rad_s": directions * 0.1,
            "gyro_trunk_rad_s": [0, 0, 0],
            "gravity_trunk": [0, 0, -1],
        }
        policy.action.return_value = np.full(10, 0.25)
        with patch.object(runtime.time, "monotonic", return_value=1.0):
            with patch.object(runtime.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "Stale"):
                    runtime.run_hardware(driver, policy, config, [0, 0, 0], 0.04, True)
        expected_ids = (10, 11, 12, 13, 14, 20, 21, 22, 23, 24)
        ids, targets = driver.write_targets.call_args.args
        self.assertEqual(ids, expected_ids)
        driver.read_state.assert_called_with(expected_ids)
        self.assertEqual(driver.arm.call_args.args[0], expected_ids)
        np.testing.assert_allclose(targets, zeros + directions * 0.2)
        obs = policy.action.call_args.args[0]
        np.testing.assert_allclose(obs[6:16], 0, atol=1e-7)
        np.testing.assert_allclose(obs[16:26], 0.1)
        driver.write_targets.assert_called_once()
        driver.stop.assert_called_once_with(expected_ids)


if __name__ == "__main__":
    unittest.main()
