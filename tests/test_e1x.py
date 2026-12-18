"""E1-X (protocol core-v2-e1x): pairing with E1-P, case counts, zero-noise identity, targets, derived heading."""

from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from socnav_metrology.experiments import noise, runner, scenarios
from socnav_metrology.experiments.protocol import count_cases, enumerate_cases
from socnav_metrology.registry import get_profile

ROOT = Path(__file__).resolve().parents[1]
E1P = ROOT / "results" / "core-v1" / "e1-position"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_e1x", ROOT / "scripts" / "run_e1x.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = _load_script()
E1X, RUN_CONFIG, DERIVED = RUN.load()


def _task(scenario_id: str, trial_id: int) -> dict:
    return RUN.run_task((RUN_CONFIG, E1X["evaluations"], DERIVED, scenario_id, trial_id, 0))


class ProtocolTests(unittest.TestCase):
    def test_pairing_block_equals_core_v1_and_counts_match(self) -> None:
        import yaml

        base = yaml.safe_load((ROOT / "experiments" / "core-v1.yaml").read_text(encoding="utf-8"))
        self.assertEqual(RUN.pairing_errors(E1X, base), [])
        counts = count_cases(enumerate_cases(RUN_CONFIG, "e1-position"))
        self.assertEqual(counts, E1X["pairing_with_e1p"]["counts"])
        self.assertEqual(counts, {"unique": 35000, "nominal": 42000})

    def test_evaluation_split_and_profiles(self) -> None:
        supplied = [e["key"] for e in RUN_CONFIG["position_branch"]["evaluations"]]
        self.assertEqual(len(supplied), 9)
        self.assertEqual(sorted(s.key for s in DERIVED),
                         ["hunav_chc_dyaw", "srpb_chc_dyaw", "srpb_headsmooth_dyaw", "srpb_velsmooth_dyaw"])
        for spec in DERIVED:  # every variant has its supplied-heading twin
            self.assertIn(spec.key.removesuffix("_dyaw"), supplied)
        for evaluation in E1X["evaluations"]:
            self.assertEqual(get_profile(evaluation["profile"]).conformance_status, "faithful")
        for excluded in E1X["excluded"]:
            get_profile(excluded["profile"])  # recorded exclusions name registered profiles


class TargetTests(unittest.TestCase):
    def test_path_length_equals_numeric_arc_of_the_generator(self) -> None:
        for scenario_id, scenario in scenarios.POSITION_SCENARIOS.items():
            for trial in (0, 1, 57):
                phase = noise.phase_ns(scenario.rng_scenario_code, trial)
                with self.subTest(scenario=scenario_id, trial=trial):
                    arc = runner.window_geometry(scenario, phase)["arc"]
                    target = RUN.target_values(scenario_id, phase, 100_000_000)["continuous_path_length"]
                    self.assertAlmostEqual(target, arc, delta=1e-9)

    def test_acceleration_and_heading_targets(self) -> None:
        for scenario_id in ("P01", "P02", "P03"):
            targets = RUN.target_values(scenario_id, 123_456_789, 400_000_000)
            self.assertEqual(targets["physical_acceleration_rms_at_stencil_centres"], 0.0)
            self.assertEqual(targets["continuous_total_heading_change"], 0.0)
        p05 = RUN.target_values("P05", 0, 10_000_000)
        self.assertAlmostEqual(p05["physical_acceleration_rms_at_stencil_centres"], 0.32, delta=1e-12)
        self.assertEqual(p05["continuous_total_heading_change"], 3.2)
        self.assertIsNone(p05["none"])


class DerivedHeadingTests(unittest.TestCase):
    def test_rule_on_clean_paths(self) -> None:
        t_ns = noise.time_grid_ns(0, 100_000_000)
        t = scenarios.seconds(t_ns)
        straight = scenarios.POSITION_SCENARIOS["P01"].robot.position(t)
        self.assertTrue(np.all(RUN.derived_heading(straight, t_ns) == 0.0))
        stopped = np.tile([[3.6, 2.0]], (len(t_ns), 1))
        self.assertTrue(np.all(RUN.derived_heading(stopped, t_ns) == 0.0))
        arc = scenarios.ARC
        heading = RUN.derived_heading(arc.position(t), t_ns)
        analytic = scenarios.heading(arc, t)
        # Central differences on uniformly sampled circle points are tangent: interior samples match.
        interior = np.angle(np.exp(1j * (heading[1:-1] - analytic[1:-1])))
        self.assertLess(float(np.max(np.abs(interior))), 1e-9)

    def test_derived_velocity_uniform_form(self) -> None:
        from socnav_metrology.adapters_ext import derived_velocity

        self.assertEqual(E1X["heading_channel_variants"]["derived_velocity_form"], "uniform_scalar_interval")
        t_ns = noise.time_grid_ns(123_456_789, 10_000_000)
        stopped = np.tile([[3.6, 2.0]], (len(t_ns), 1))
        # Float sample times select numpy's non-uniform formula: rounding velocities on constant coordinates.
        self.assertGreater(float(np.abs(derived_velocity(stopped, t_ns / 1e9)).max()), 0.0)
        p04 = scenarios.POSITION_SCENARIOS["P04"].robot.position(scenarios.seconds(t_ns))
        self.assertTrue(np.all(RUN.derived_heading(p04, t_ns) == 0.0))
        # On a moving noisy path the two forms agree up to rounding.
        unit = noise.unit_process(1, 3, 5, "iid", 0, 2)
        for step in (400_000_000, 10_000_000):
            t_ns = noise.time_grid_ns(0, step)
            xy = scenarios.POSITION_SCENARIOS["P03"].robot.position(scenarios.seconds(t_ns))
            xy = xy + 0.05 * unit[noise.base_indices(step)]
            v = derived_velocity(xy, t_ns / 1e9)
            reference = np.arctan2(v[:, 1], v[:, 0])
            difference = np.angle(np.exp(1j * (RUN.derived_heading(xy, t_ns) - reference)))
            self.assertLess(float(np.max(np.abs(difference))), 1e-9)


class TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.results = {(s, t): _task(s, t) for s, t in (("P05", 0), ("P04", 7))}
        reference = pd.read_csv(E1P / "rows.csv.gz", usecols=[*RUN.CASE_KEYS, "phase_ns", "observed_sha256"],
                                float_precision="round_trip")
        cls.e1p = reference[reference["scenario_id"].isin(["P04", "P05"])]

    def test_case_count_per_task(self) -> None:
        for result in self.results.values():
            self.assertEqual(len(result["rows"]), 7 * (1 + 3 * 3))

    def test_zero_noise_rows_equal_clean_values(self) -> None:
        keys = [e["key"] for e in E1X["evaluations"]]
        for result in self.results.values():
            for row in result["rows"]:
                if row["sigma"] != 0.0:
                    continue
                for key in keys:
                    if row[f"{key}__status"] == "ok":
                        self.assertEqual(row[f"{key}__observed"], row[f"{key}__clean"])
                        self.assertEqual(row[f"{key}__obs_error"], 0.0)

    def test_observed_inputs_equal_e1p_cases(self) -> None:
        for (scenario_id, trial), result in self.results.items():
            mine = pd.DataFrame(result["rows"])[[*RUN.CASE_KEYS, "phase_ns", "observed_sha256"]]
            theirs = self.e1p[(self.e1p["scenario_id"] == scenario_id) & (self.e1p["trial_id"] == trial)]
            merged = mine.merge(theirs, on=RUN.CASE_KEYS, suffixes=("", "_e1p"))
            self.assertEqual(len(merged), 70)
            self.assertTrue((merged["phase_ns"] == merged["phase_ns_e1p"]).all())
            self.assertTrue((merged["observed_sha256"] == merged["observed_sha256_e1p"]).all())

    def test_noise_realisations_equal_e1p_traces(self) -> None:
        traces = self.results[("P05", 0)]["traces"]
        with np.load(E1P / "traces.npz") as saved:
            for process, sigma, rate in (("iid", 0.05, 2.5), ("iid", 0.05, 10), ("iid", 0.05, 100),
                                         ("exp_tau1", 0.1, 25)):
                key = f"P05|{process}|{sigma}|{rate}|0"
                prefix = key.replace("|", "__")
                with self.subTest(key=key):
                    for field in ("t_ns", "robot_xy", "person_xy"):
                        np.testing.assert_array_equal(traces[key][field], saved[f"{prefix}__{field}"])

    def test_targets_and_failures_are_recorded_not_replaced(self) -> None:
        for result in self.results.values():
            rows = result["rows"]
            slow = [row for row in rows if row["rate_hz"] == 2.5]
            self.assertTrue(all(row["cnpp_length__status"] == "unsupported" for row in slow))
            self.assertTrue(all(row["cnpp_length__observed"] is None for row in slow))
            non_ok = [row for row in rows if any(v != "ok" for k, v in row.items()
                                                 if k.endswith(("__status", "__clean_status")))]
            self.assertEqual(len(result["failures"]), len(non_ok))
            self.assertTrue(all(row in non_ok for row in slow))
            for row in rows:
                self.assertIsNone(row["cnpp_length__target"])
                clean = row["snb_length__clean"]
                self.assertEqual(row["snb_length__sampling_error"], clean - row["snb_length__target"])
                self.assertTrue(math.isfinite(row["srpb_chc_dyaw__clean"]))


if __name__ == "__main__":
    unittest.main()
