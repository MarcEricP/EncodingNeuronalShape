"""Run with: python -m unittest discover -s SimulationTree/tests."""
from pathlib import Path
import sys
import unittest

import numpy as np

SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR / "src"))
sys.path.insert(0, str(SIMULATION_DIR / "run_simulations"))
from simulation_tree.branch_program import arfima
from simulation_tree.run_simu import alpha_schedule_to_d
from script_launch_class_I_alpha_schedule import build_config


class AlphaScheduleTests(unittest.TestCase):
    def generate(self, d, mixture_probability=0):
        np.random.seed(123)
        return arfima(d, np.ones(12), np.zeros(12), np.linspace(0.7, 0.4, 12),
                      12, 1.0, mixture_probability, 0.1)

    def test_constant_schedule_matches_scalar(self):
        for d in [-0.3, 0.0, 0.2]:
            np.testing.assert_array_equal(self.generate(d), self.generate(np.full(12, d)))

    def test_switch_uses_same_history_as_fixed_filters(self):
        early, late = self.generate(-0.3), self.generate(-0.1)
        scheduled = self.generate(np.r_[np.full(5, -0.3), np.full(7, -0.1)])
        np.testing.assert_array_equal(scheduled[:5], early[:5])
        np.testing.assert_array_equal(scheduled[5:], late[5:])

    def test_mixture_override_still_applies(self):
        np.testing.assert_array_equal(self.generate(-0.3, 1),
                                      self.generate(np.linspace(-0.3, -0.1, 12), 1))

    def test_global_time_boundaries_and_late_branch(self):
        schedule = ([0, 150], [0.4, 0.6])
        times = np.array([0, 149, 150, 151, 300, 360])
        np.testing.assert_allclose(alpha_schedule_to_d(schedule, times),
                                   [-0.3, -0.3, -0.2, -0.2, -0.2, -0.2])
        # A branch born before the switch receives both values in its program.
        program = alpha_schedule_to_d(schedule, np.arange(140, 200))
        np.testing.assert_allclose(program[:10], -0.3)
        np.testing.assert_allclose(program[10:], -0.2)

    def test_invalid_schedules(self):
        for schedule in [([], []), ([1], [0.4]), ([0, 0], [0.4, 0.5]),
                         ([0, 1], [0.4]), ([0], [np.nan]), ([0], [0]), ([0], [2])]:
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                alpha_schedule_to_d(schedule, np.array([0]))

    def test_launcher_conversion_and_step_alignment(self):
        config = build_config([16, 18.5], [0.4, 0.6], 21, 1)
        self.assertEqual(config["schedule_arfima_alpha"], ([0.0, 150.0], [0.4, 0.6]))
        self.assertEqual(config["max_t"], 300)
        with self.assertRaises(ValueError):
            build_config([16, 18.51], [0.4, 0.6], 21, 1)


if __name__ == "__main__":
    unittest.main()
