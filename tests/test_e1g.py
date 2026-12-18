"""E1-G (protocol core-v2-e1g): pairing with E1-P, goals and tolerances, analytic arrival, zero-noise identity."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from socnav_metrology.experiments import noise, runner, scenarios
from socnav_metrology.experiments.protocol import count_cases, enumerate_cases

ROOT = Path(__file__).resolve().parents[1]
E1P_ROWS = ROOT / "results" / "core-v1" / "e1-position" / "rows.csv.gz"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_e1g", ROOT / "scripts" / "run_e1g.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_e1g"] = module  # dataclasses in the script resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


RUN = _load_script()
E1G, BASE, CONFIG = RUN.load()


class ProtocolTests(unittest.TestCase):
    def test_pairing_block_equals_core_v1_and_counts_match(self) -> None:
        base = yaml.safe_load((ROOT / "experiments" / "core-v1.yaml").read_text(encoding="utf-8"))
        self.assertEqual(RUN.pairing_errors(E1G, base), [])
        self.assertEqual(count_cases(enumerate_cases(BASE, "e1-position")), {"unique": 35000, "nominal": 42000})

    def test_tolerances_match_the_ports(self) -> None:
        from socnav_metrology.metrics import crowdnav_pp, srpb

        self.assertEqual(CONFIG["tol"]["cn"], scenarios.RADIUS_M)  # CrowdNav goal radius = robot radius
        self.assertEqual(CONFIG["tol"]["cnpp"], crowdnav_pp.CrowdNavPPParams(time_step=0.1).goal_radius)
        self.assertEqual(CONFIG["tol"]["ig"], CONFIG["params"]["ig"]["dist_tol_m"])
        self.assertEqual(CONFIG["tol"]["srpb"], srpb.GOAL_TOLERANCE_XY)
        for key, offsets in CONFIG["offsets"].items():
            tol = CONFIG["tol"][key]
            self.assertAlmostEqual(offsets["dm2"], tol - 0.02, places=12)
            self.assertEqual(offsets["d0"], tol)
            self.assertAlmostEqual(offsets["dp2"], tol + 0.02, places=12)

    def test_time_limits_do_not_pre_empt_the_recording(self) -> None:
        self.assertGreaterEqual(CONFIG["params"]["cn"]["time_limit_s"] - 1, 9)
        self.assertGreaterEqual(CONFIG["params"]["cnpp"]["time_limit_s"] - 1, 9)
        self.assertEqual(CONFIG["params"]["ig"]["max_step"], "recording")


class GoalTests(unittest.TestCase):
    def test_goals_ahead_of_true_final_position(self) -> None:
        scenario = scenarios.POSITION_SCENARIOS["P05"]
        phase = noise.phase_ns(scenario.rng_scenario_code, 3)
        clean = runner.clean_channels(scenario, noise.time_grid_ns(phase, 100_000_000))
        goals = RUN.goal_points(clean, {"dm2": 0.18, "d0": 0.2, "dp2": 0.22})
        np.testing.assert_array_equal(goals["g0"], scenario.robot.position(np.array([(phase + 8e9) / 1e9]))[0])
        for name, d in (("dm2", 0.18), ("d0", 0.2), ("dp2", 0.22)):
            self.assertAlmostEqual(float(np.hypot(*(goals[name] - goals["g0"]))), d, places=12)
            # the closest true approach of the arc to a goal on its forward tangent is the final position
            t = np.linspace(phase / 1e9, (phase + 8e9) / 1e9, 20001)
            distance = np.hypot(*(scenario.robot.position(t) - goals[name]).T)
            self.assertEqual(int(np.argmin(distance)), len(t) - 1)

    def test_analytic_arrival_closed_forms(self) -> None:
        tol = 0.30
        for scenario_id in ("P01", "P02", "P03", "P05"):
            scenario = scenarios.POSITION_SCENARIOS[scenario_id]
            phase = noise.phase_ns(scenario.rng_scenario_code, 0)
            clean = runner.clean_channels(scenario, noise.time_grid_ns(phase, 10_000_000))
            goals = RUN.goal_points(clean, {"dm2": 0.28, "dp2": 0.32})
            expected = 8.0 - 0.3 / 1.2 if scenario_id != "P05" else 8.0 - 2.0 * math.asin(0.075) / 0.4
            self.assertAlmostEqual(RUN.arrival_time(scenario, phase, goals["g0"], tol), expected, places=9)
            if scenario_id != "P05":
                self.assertAlmostEqual(RUN.arrival_time(scenario, phase, goals["dm2"], tol), 8.0 - 0.02 / 1.2, places=9)
            self.assertIsNone(RUN.arrival_time(scenario, phase, goals["dp2"], tol))


class NoteLabelTests(unittest.TestCase):
    def test_first_failure_code_skips_notes_of_ok_replays(self) -> None:
        self.assertEqual(RUN.first_failure_code("note:future_window_exhausted|outside_native_domain:no_terminal_event"),
                         "outside_native_domain:no_terminal_event")
        self.assertEqual(RUN.first_failure_code("outside_native_domain:pred_interval_zero"),
                         "outside_native_domain:pred_interval_zero")
        self.assertEqual(RUN.first_failure_code("nan"), "nan")


class TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        result = RUN.run_task((BASE, CONFIG, "P04", 0))
        cls.rows = pd.DataFrame(result["rows"])
        cls.failures = pd.DataFrame(result["failures"])

    def test_shape_and_pairing_with_e1p(self) -> None:
        self.assertEqual(len(self.rows), 70)  # 7 rates x (1 clean + 3 sigma x 3 processes)
        reference = pd.read_csv(E1P_ROWS, usecols=[*RUN.CASE_KEYS, "phase_ns", "observed_sha256"],
                                float_precision="round_trip")
        merged = self.rows[[*RUN.CASE_KEYS, "phase_ns", "observed_sha256"]].merge(
            reference, on=RUN.CASE_KEYS, suffixes=("", "_e1p"))
        self.assertEqual(len(merged), 70)
        self.assertTrue((merged["observed_sha256"] == merged["observed_sha256_e1p"]).all())
        self.assertTrue((merged["phase_ns"] == merged["phase_ns_e1p"]).all())

    def test_nonstrict_notes_are_labelled(self) -> None:
        for column in [c for c in self.rows.columns if c.startswith("cnppns_") and c.endswith("__diagnostics")]:
            for value in self.rows[column].dropna():
                for code in value.split("|"):
                    self.assertTrue(code.startswith(("note:", "outside_native_domain:")), code)

    def test_checks_pass_on_one_task(self) -> None:
        checks = RUN.run_checks(BASE, self.rows, self.failures, full=False)
        self.assertEqual([c["check"] for c in checks if not c["pass"]], [])

    def test_clean_goal_at_final_position_succeeds_and_motion_efficiency_is_window(self) -> None:
        clean = self.rows[self.rows["sigma"] == 0.0]
        for key in ("cn_g0", "ig_g0", "srpb_g0", "cnppns_g0"):
            ok = clean[clean["rate_hz"] != 2.5] if key.startswith("cnpp") else clean
            self.assertTrue((ok[f"{key}__status"] == "ok").all(), key)
            self.assertTrue((ok[f"{key}__success"] == 1.0).all(), key)
        self.assertTrue(np.allclose(self.rows["srpbme__time"].to_numpy(dtype=float), 8.0, rtol=0, atol=1e-12))

    def test_clean_navigation_time_is_arrival_rounded_up_to_the_grid(self) -> None:
        clean = self.rows[self.rows["sigma"] == 0.0]
        h = clean["step_ns"].to_numpy() / 1e9
        quantization = clean["cn_g0__time"].to_numpy(dtype=float) - clean["arrival_s_g0"].to_numpy(dtype=float)
        self.assertTrue(np.all(quantization >= -1e-9))
        self.assertTrue(np.all(quantization < h + 1e-9))


if __name__ == "__main__":
    unittest.main()
