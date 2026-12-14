"""Positive starts condition whole programs once per branch lineage."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from simulation_tree import branch_program as bp


class PositiveStartTests(unittest.TestCase):
    def step(self, buffers, initial=False, contact=False, **options):
        zeros, ones = np.zeros(3), np.ones(3)
        args = dict(program_type=bp.PROGRAM_ARFIMA, tip_keys=[7], prog_data=buffers,
                    is_contact_flags=[contact], horizon=3, dt=1.,
                    contact_memory_time=ones, contact_mean_retraction=-ones,
                    contact_std_retraction=zeros, gennorm_beta=ones,
                    gennorm_loc=zeros, gennorm_scale=ones, arfima_d=-0.27,
                    arfima_kappa_eps=ones, arfima_scale_eps=ones, arfima_loc_eps=zeros,
                    arfima_p_mb=0., arfima_d_mb=0., pal_von=zeros, pal_voff=zeros,
                    pal_kon=zeros, pal_koff=zeros, initialization=initial,
                    positive_start_new_branches=True, positive_start_initial_tips=False,
                    positive_start_max_attempts=3)
        args.update(options)
        return bp.get_next_increment(**args)

    def test_new_branch_accepts_whole_positive_start_program(self):
        with patch.object(bp, "arfima", side_effect=[np.array([-2., 4., 5.]),
                                                     np.array([1., -3., 8.])]) as generate:
            increments, buffers = self.step({})
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(increments[0], 1.)
        np.testing.assert_array_equal(buffers[7], [-3., 8.])

    def test_initial_tips_have_independent_switch(self):
        with patch.object(bp, "arfima", return_value=np.array([-1., 2., 3.])) as generate:
            increments, _ = self.step({}, initial=True)
        self.assertEqual(increments[0], -1.)
        self.assertEqual(generate.call_count, 1)
        with patch.object(bp, "arfima", side_effect=[np.array([-1., 2., 3.]),
                                                     np.array([2., -4., 3.])]):
            increments, _ = self.step({}, initial=True, positive_start_initial_tips=True,
                                      positive_start_new_branches=False)
        self.assertEqual(increments[0], 2.)

    def test_existing_buffer_and_renewal_are_unconditioned(self):
        with patch.object(bp, "arfima") as generate:
            increments, _ = self.step({7: np.array([-1., 2., 3.])})
            generate.assert_not_called()
            self.assertEqual(increments[0], -1.)
        with patch.object(bp, "arfima", return_value=np.array([-2., 1., 3.])) as generate:
            increments, _ = self.step({7: np.array([])})
        self.assertEqual(increments[0], -2.)
        self.assertEqual(generate.call_count, 1)

    def test_disabled_new_branch_setting(self):
        with patch.object(bp, "arfima", return_value=np.array([-2., 1., 3.])):
            increments, _ = self.step({}, positive_start_new_branches=False)
        self.assertEqual(increments[0], -2.)

    def test_contact_retraction_overrides(self):
        with patch.object(bp, "arfima", return_value=np.array([2., 3., 4.])) as generate:
            increments, _ = self.step({}, contact=True)
        self.assertEqual(increments[0], -1.)
        self.assertEqual(generate.call_count, 1)

    def test_bounded_rejection_of_zero_or_negative_starts(self):
        for first in [0., -1., np.nan]:
            with self.subTest(first=first):
                with patch.object(bp, "arfima", return_value=np.array([first, 1., 2.])) as generate:
                    with self.assertRaisesRegex(RuntimeError, "after 3 attempts"):
                        self.step({})
                self.assertEqual(generate.call_count, 3)

    def test_real_scheduled_generator_starts_positive(self):
        for seed in range(10):
            np.random.seed(seed)
            increments, _ = self.step({}, arfima_d=np.array([-0.3, -0.3, -0.2]),
                                      positive_start_max_attempts=1000)
            self.assertGreater(increments[0], 0.)


if __name__ == "__main__":
    unittest.main()
