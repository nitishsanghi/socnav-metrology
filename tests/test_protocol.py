"""Protocol core-v1: schema/semantic validation, dry-run counts and generator mathematics."""

from __future__ import annotations

import copy
import math
import unittest
from pathlib import Path

import numpy as np

from socnav_metrology.experiments import noise, scenarios
from socnav_metrology.experiments.protocol import dry_run, enumerate_cases, load_protocol, validate_protocol

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "core-v1.yaml"
SCHEMA = ROOT / "experiments" / "core-v1.schema.json"


class ProtocolValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_protocol(CONFIG)

    def test_frozen_protocol_validates(self) -> None:
        errors = validate_protocol(self.config, root=ROOT, schema_path=SCHEMA)
        errors = [e for e in errors if "jsonschema is not installed" not in e]
        self.assertEqual(errors, [])

    def test_dry_run_counts_match_v6(self) -> None:
        report = dry_run(self.config)
        self.assertEqual(report["e1-position"]["main"], {"unique": 35_000, "nominal": 42_000})
        self.assertEqual(report["e1-velocity"]["main"], {"unique": 21_000, "nominal": 25_200})
        self.assertEqual(report["e3"]["main"], {"unique": 8_400, "nominal": 12_600})
        self.assertEqual(report["core_totals_main"], {"nominal": 79_800, "unique": 64_400})
        self.assertEqual(report["e1-position"]["pilot_trial_ids"], list(range(10_000, 10_010)))

    def test_pilot_and_main_ids_are_disjoint(self) -> None:
        for stage in ("e1-position", "e1-velocity", "e3"):
            main = {c.trial_id for c in enumerate_cases(self.config, stage)}
            pilot = {c.trial_id for c in enumerate_cases(self.config, stage, pilot=True)}
            self.assertEqual(main, set(range(100)))
            self.assertFalse(main & pilot)

    def test_validator_rejects_changed_protocol(self) -> None:
        mutations = {
            "count": lambda c: c["position_branch"].__setitem__("nominal_realizations", 210_000),
            "rate": lambda c: c["sampling"]["rates_hz"].__setitem__(0, 2.0),
            "sigma": lambda c: c["scalar_speed_branch"]["sigma_mps"].__setitem__(3, 0.2),
            "threshold": lambda c: c["decision_demo"].__setitem__("threshold_m", 0.25),
            "pilots": lambda c: c["trials"].__setitem__("pilot_ids", list(range(10))),
            "profile": lambda c: c["position_branch"]["evaluations"][0].__setitem__("profile", "unknown.x@abc:contract1"),
            "param": lambda c: c["position_branch"]["evaluations"][2]["params"].__setitem__("goal_policy", "median"),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                changed = copy.deepcopy(self.config)
                mutate(changed)
                self.assertTrue(validate_protocol(changed, root=ROOT), f"{name} mutation was accepted")


class SamplingTests(unittest.TestCase):
    def test_exact_sample_counts_and_paired_durations(self) -> None:
        for step, count in zip([400, 200, 100, 50, 40, 20, 10], [21, 41, 81, 161, 201, 401, 801], strict=True):
            grid = noise.time_grid_ns(123_456_789, step * 1_000_000)
            self.assertEqual(len(grid), count)
            self.assertEqual(grid[0], 123_456_789)
            self.assertEqual(grid[-1] - grid[0], 8_000_000_000)
            self.assertEqual(grid.dtype, np.dtype("int64"))

    def test_rates_are_subsets_of_base_grid(self) -> None:
        base = noise.time_grid_ns(7, 10_000_000)
        for step in (400, 200, 100, 50, 40, 20, 10):
            grid = noise.time_grid_ns(7, step * 1_000_000)
            np.testing.assert_array_equal(base[noise.base_indices(step * 1_000_000)], grid)

    def test_phase_seed_replay_and_range(self) -> None:
        values = [noise.phase_ns(code, trial) for code in (1, 5, 101, 201) for trial in (0, 99, 10_000)]
        again = [noise.phase_ns(code, trial) for code in (1, 5, 101, 201) for trial in (0, 99, 10_000)]
        self.assertEqual(values, again)
        self.assertTrue(all(0 <= v < 400_000_000 for v in values))
        self.assertEqual(len(set(values)), len(values))


class GeneratorMathematicsTests(unittest.TestCase):
    DOMAIN_S = (0.0, 8.4)  # generators.definitions_domain_s in core-v1

    def _closest(self, scenario):
        """Global minimum of the centre distance over the whole generator domain.

        A coarse scan bounds the distance between samples by the maximum relative speed
        (Lipschitz constant), so every region that could hold the global minimum is found;
        each such region is refined densely. The minimum must be interior to the domain.
        """

        def distance(t):
            rel = scenario.person.position(t) - scenario.robot.position(t)
            return np.hypot(rel[:, 0], rel[:, 1])

        t0, t1 = self.DOMAIN_S
        coarse_t = np.linspace(t0, t1, 840_001)
        step = coarse_t[1] - coarse_t[0]
        velocity = scenario.person.velocity(coarse_t) - scenario.robot.velocity(coarse_t)
        lipschitz = 1.05 * float(np.max(np.hypot(velocity[:, 0], velocity[:, 1])))
        coarse = distance(coarse_t)
        candidates = np.flatnonzero(coarse <= coarse.min() + lipschitz * step)
        best = (math.inf, math.nan)
        for group in np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1):
            lo = coarse_t[max(group[0] - 1, 0)]
            hi = coarse_t[min(group[-1] + 1, len(coarse_t) - 1)]
            fine_t = np.linspace(lo, hi, 2_000_001)
            fine = distance(fine_t)
            index = int(np.argmin(fine))
            if fine[index] < best[0]:
                best = (float(fine[index]), float(fine_t[index]))
        self.assertTrue(t0 < best[1] < t1, f"{scenario.scenario_id}: minimum at the domain edge ({best[1]} s)")
        return best

    def test_five_analytic_closest_distances(self) -> None:
        for scenario in scenarios.POSITION_SCENARIOS.values():
            with self.subTest(scenario=scenario.scenario_id):
                distance, when = self._closest(scenario)
                self.assertAlmostEqual(distance, 0.8, places=9)
                self.assertAlmostEqual(when, scenario.analytic_closest_time_s, places=5)
                self.assertAlmostEqual(scenarios.analytic_min_clearance(scenario), 0.20, places=12)

    def test_decision_geometries(self) -> None:
        for case_id, clearance in (("D075", 0.15), ("D080", 0.20), ("D085", 0.25)):
            scenario = scenarios.DECISION_SCENARIOS[case_id]
            distance, when = self._closest(scenario)
            self.assertAlmostEqual(distance - 0.6, clearance, places=9)
            self.assertAlmostEqual(when, 4.0, places=5)

    def test_derivatives_are_consistent(self) -> None:
        """Analytic velocity/acceleration/jerk agree with central differences of the analytic generators."""

        t = np.linspace(0.05, 8.35, 997)
        eps = 1e-5
        motions = {"P01": scenarios.ROBOT_P01, "P04": scenarios.SMOOTH_STOP, "P05": scenarios.ARC,
                   "V01": scenarios.V01_ROBOT, "V02": scenarios.V02_ROBOT}
        # P04 snap (d jerk/dt) jumps at the knots t=2 and t=4; a central difference that
        # straddles a knot has O(eps * snap) error, so those points are excluded here and
        # continuity at the knots is tested separately.
        away_from_knots = (np.abs(t - 2.0) > 2 * eps) & (np.abs(t - 4.0) > 2 * eps)
        for name, motion in motions.items():
            with self.subTest(motion=name):
                s = t[away_from_knots] if name == "P04" else t
                for lower, upper, tol in ((motion.position, motion.velocity, 1e-8),
                                          (motion.velocity, motion.acceleration, 1e-8),
                                          (motion.acceleration, motion.jerk, 1e-7)):
                    numeric = (lower(s + eps) - lower(s - eps)) / (2 * eps)
                    np.testing.assert_allclose(numeric, upper(s), atol=tol)

    def test_zero_and_curved_physical_jerk(self) -> None:
        t = np.linspace(0, 8.4, 101)
        np.testing.assert_array_equal(scenarios.V01_ROBOT.jerk(t), 0.0)
        np.testing.assert_allclose(np.hypot(*scenarios.ARC.jerk(t).T), 0.128, rtol=1e-15)
        np.testing.assert_allclose(scenarios.V02_ROBOT.jerk(t)[:, 0], 0.02)
        speed = np.hypot(*scenarios.ARC.velocity(t).T)
        np.testing.assert_allclose(speed, 0.8, rtol=1e-15)

    def test_smooth_stop_continuity(self) -> None:
        motion = scenarios.SMOOTH_STOP
        for boundary in (2.0, 4.0):
            for channel in (motion.position, motion.velocity, motion.acceleration, motion.jerk):
                left, right = channel(np.asarray([boundary - 1e-9, boundary + 1e-9]))
                np.testing.assert_allclose(left, right, atol=1e-7)
        self.assertEqual(motion.velocity(np.asarray([4.0]))[0, 0], 0.0)
        self.assertEqual(motion.position(np.asarray([8.4]))[0, 0], 3.6)

    def test_heading_rules(self) -> None:
        t = np.linspace(0, 8.4, 50)
        np.testing.assert_array_equal(scenarios.heading(scenarios.SMOOTH_STOP, t), 0.0)
        np.testing.assert_array_equal(scenarios.heading(scenarios.POSITION_SCENARIOS["P05"].person, t), 0.0)
        np.testing.assert_allclose(scenarios.heading(scenarios.POSITION_SCENARIOS["P01"].person, t), math.pi)

    def test_analytic_path_ratio(self) -> None:
        self.assertAlmostEqual(scenarios.analytic_path_ratio(scenarios.ROBOT_P01, 0.2, 8.2), 1.0, places=12)
        expected = 6.4 / (4.0 * math.sin(1.6))
        self.assertAlmostEqual(scenarios.analytic_path_ratio(scenarios.ARC, 0.1, 8.1), expected, places=9)


if __name__ == "__main__":
    unittest.main()
