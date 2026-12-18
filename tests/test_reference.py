"""Reference comparators against closed-form cases with arithmetic roundoff bounds."""

from __future__ import annotations

import math
import unittest

import numpy as np

from socnav_metrology.engine import compute
from socnav_metrology.metrics import reference
from socnav_metrology.models import AgentTrack, Episode


class ReferenceMathematicsTests(unittest.TestCase):
    def test_jerk_vector_exact_on_cubic_with_midpoints(self) -> None:
        h_ns = 50_000_000
        t_ns = np.arange(21, dtype=np.int64) * h_ns
        t = t_ns / 1e9
        xy = np.column_stack((t**3 / 6.0, 2.0 + 0.0 * t))
        result = reference.jerk_vector(t_ns, xy)
        np.testing.assert_allclose(result.jerk_xy[:, 0], 1.0, atol=64 * np.finfo(float).eps * 1.34 / 0.05**3)
        np.testing.assert_array_equal(result.jerk_xy[:, 1], 0.0)
        np.testing.assert_array_equal(result.midpoint_ns, t_ns[:-3] + 75_000_000)

    def test_jerk_vector_rejects_irregular_grid(self) -> None:
        with self.assertRaises(ValueError):
            reference.jerk_vector(np.asarray([0, 1, 3, 4], dtype=np.int64), np.zeros((4, 2)))

    def test_path_ratio_and_undefined_denominator(self) -> None:
        self.assertAlmostEqual(reference.path_ratio(np.asarray([[1, 1], [2, 2], [3, 1]], float)), math.sqrt(2), places=15)
        self.assertIsNone(reference.path_ratio(np.asarray([[0, 0], [1, 0], [0, 0]], float)))
        self.assertEqual(reference.path_length(np.asarray([[0, 0]], float)), 0.0)

    def test_min_segment_exact_for_linear_relative_motion(self) -> None:
        # Opposing pass sampled coarsely: closest approach falls between samples.
        t = np.asarray([3.7, 4.3])
        robot = np.column_stack((1.2 * t, np.full(2, 2.0)))
        person = np.column_stack((9.6 - 1.2 * t, np.full(2, 2.8)))
        segment = reference.min_segment(robot, 0.3, [(person, 0.3)])
        sampled = reference.min_sampled(robot, 0.3, [(person, 0.3)])
        self.assertAlmostEqual(segment, 0.2, places=14)
        self.assertGreater(sampled, 0.2 + 0.1)
        self.assertAlmostEqual(reference.min_segment(robot, 0.3, [(person, 0.3)], mode="centre"), 0.8, places=14)

    def test_signed_clearance_and_clip_policy(self) -> None:
        robot = np.asarray([[0.0, 0.0]])
        person = np.asarray([[0.4, 0.0]])
        self.assertAlmostEqual(reference.min_sampled(robot, 0.3, [(person, 0.3)]), -0.2, places=15)
        self.assertEqual(reference.min_sampled(robot, 0.3, [(person, 0.3)], clip="zero"), 0.0)
        self.assertIsNone(reference.min_sampled(robot, 0.3, []))


class ReferenceProfileTests(unittest.TestCase):
    def _episode(self, humans=()) -> Episode:
        t_ns = np.arange(5, dtype=np.int64) * 100_000_000
        robot = AgentTrack("robot", "robot", t_ns, np.column_stack((np.zeros(5), np.zeros(5))), radius_m=0.3)
        return Episode("stationary", robot, tuple(humans))

    def test_undefined_status_is_explicit(self) -> None:
        result = compute(self._episode(), "ref.path_ratio@snm:v1")
        self.assertEqual(result.status, "undefined")
        self.assertIsNone(result.native_value)
        self.assertEqual(compute(self._episode(), "ref.min_sampled@snm:v1").status, "undefined")

    def test_unavailable_upstream_stub(self) -> None:
        result = compute(self._episode(), "hunav.path_efficiency@35c2d81fc0e8:contract1")
        self.assertEqual(result.status, "unsupported")
        self.assertIn("stub", result.diagnostics[0].message)

    def test_unknown_parameter_is_invalid_input(self) -> None:
        result = compute(self._episode(), "ref.path_ratio@snm:v1", params={"denominator": "median"})
        self.assertEqual(result.status, "invalid_input")


if __name__ == "__main__":
    unittest.main()
