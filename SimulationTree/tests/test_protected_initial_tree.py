"""Regression tests for the class-I-only protected initial scaffold option."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np


SIMULATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATION_DIR / "src"))

from simulation_tree import sim_core


STATE_KEYS = (
    "unit_size", "elem2box", "box2elem",
    "position", "width", "birth_time", "tip_id", "is_contact",
    "is_protected_scaffold", "parent", "children", "alive",
    "alive_nodes", "alive_pos", "tip_list", "simulation_time",
    "max_tip_id", "root_idx", "center", "dist_to_center", "angle_bin",
    "max_dist_list",
)


def primary_state():
    swc = "1 1 0 0 0 0.25 -1\n2 3 -30 0 0 0.25 1\n"
    values = sim_core.init_state_from_swc_string(0.5, 0.5, swc)
    state = dict(zip(STATE_KEYS, values))
    for idx in state["alive_nodes"]:
        state["is_protected_scaffold"][idx] = True
    return state


def shrink(state, node_idx, length):
    return sim_core.shrink_tip(
        state["unit_size"], state["box2elem"], state["elem2box"],
        state["position"], state["width"], state["birth_time"],
        state["tip_id"], state["is_contact"], state["is_protected_scaffold"],
        state["parent"], state["children"], state["alive"],
        state["alive_nodes"], state["alive_pos"], state["center"],
        state["dist_to_center"], state["angle_bin"], state["max_dist_list"],
        0, node_idx, length, 0.1, 0.25, math.pi,
        0, 0.0, 0.0, 0.0, True,
    )


class ProtectedInitialTreeTests(unittest.TestCase):
    def test_initial_primary_cannot_shrink(self):
        state = primary_state()
        original_positions = list(state["position"])
        new_idx, remaining, tip_alive = shrink(state, 1, 10.0)
        self.assertEqual(new_idx, 1)
        self.assertEqual(remaining, 10.0)
        self.assertTrue(tip_alive)
        self.assertEqual(list(state["position"]), original_positions)
        self.assertEqual(list(state["alive"]), [True, True])

    def test_new_extension_can_retract_to_primary_tip(self):
        state = primary_state()
        extension_idx = sim_core.add_child_node(
            state["unit_size"], state["box2elem"], state["elem2box"],
            state["position"], state["width"], state["birth_time"],
            state["tip_id"], state["is_contact"], state["is_protected_scaffold"],
            state["parent"], state["children"], state["alive"],
            state["alive_nodes"], state["alive_pos"], state["center"],
            state["dist_to_center"], state["angle_bin"], state["max_dist_list"],
            0, 1, -35.0 + 0.0j, 0.5, 1.0, 1,
        )
        self.assertFalse(state["is_protected_scaffold"][extension_idx])
        new_idx, remaining, tip_alive = shrink(state, extension_idx, 10.0)
        self.assertEqual(new_idx, 1)
        self.assertAlmostEqual(remaining, 5.0)
        self.assertTrue(tip_alive)
        self.assertFalse(state["alive"][extension_idx])
        self.assertEqual(state["position"][1], -30.0 + 0.0j)

    def test_side_branch_split_preserves_primary_scaffold(self):
        state = primary_state()
        new_tip_idx, _contact, _overlap = sim_core.make_new_branch(
            state["unit_size"], state["box2elem"], state["elem2box"],
            state["position"], state["width"], state["birth_time"],
            state["tip_id"], state["is_contact"], state["is_protected_scaffold"],
            state["parent"], state["children"], state["alive"],
            state["alive_nodes"], state["alive_pos"], state["center"],
            state["dist_to_center"], state["angle_bin"], state["max_dist_list"],
            0, 1, 0.5, math.pi / 2.0, 1.0, 1.0, 2, 0.5, 1,
            0.0, 0.1, 0, 0.0, 0.0, 0.0, True,
        )
        middle_idx = state["parent"][1]
        self.assertTrue(state["is_protected_scaffold"][0])
        self.assertTrue(state["is_protected_scaffold"][middle_idx])
        self.assertTrue(state["is_protected_scaffold"][1])
        self.assertFalse(state["is_protected_scaffold"][new_tip_idx])
        primary_length = (
            abs(state["position"][middle_idx] - state["position"][0])
            + abs(state["position"][1] - state["position"][middle_idx])
        )
        self.assertAlmostEqual(primary_length, 30.0)

    def test_default_initial_swc_is_not_protected(self):
        swc = "1 1 0 0 0 0.25 -1\n2 3 -30 0 0 0.25 1\n"
        state = dict(zip(STATE_KEYS, sim_core.init_state_from_swc_string(0.5, 0.5, swc)))
        self.assertFalse(any(state["is_protected_scaffold"]))


if __name__ == "__main__":
    unittest.main()
