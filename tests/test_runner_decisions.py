"""E3 decision rule: threshold categories and the outcome mapping written into each row."""

from __future__ import annotations

import copy
import math
import unittest
from pathlib import Path
from unittest import mock

from socnav_metrology.experiments import runner
from socnav_metrology.experiments.protocol import load_protocol

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_protocol(ROOT / "experiments" / "core-v1.yaml")
THRESHOLD = CONFIG["decision_demo"]["threshold_m"]
TOLERANCE = CONFIG["decision_demo"]["boundary_tolerance_m"]
LOWER = THRESHOLD - TOLERANCE  # the same expressions category() evaluates
UPPER = THRESHOLD + TOLERANCE
JUST_BELOW = math.nextafter(LOWER, -math.inf)
JUST_ABOVE = math.nextafter(UPPER, math.inf)
KEYS = [evaluation["key"] for evaluation in CONFIG["decision_demo"]["evaluations"]]


class CategoryTests(unittest.TestCase):
    def test_frozen_rule_values(self) -> None:
        self.assertEqual((THRESHOLD, TOLERANCE), (0.20, 1e-9))

    def test_boundaries_are_inclusive_at_threshold_plus_minus_tolerance(self) -> None:
        cases = {
            0.15: "below",
            JUST_BELOW: "below",
            LOWER: "boundary",
            THRESHOLD: "boundary",
            UPPER: "boundary",
            JUST_ABOVE: "above",
            0.25: "above",
            -1.0: "below",
            math.inf: "above",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(runner.category(value, THRESHOLD, TOLERANCE), expected)

    def test_missing_value_is_failed(self) -> None:
        self.assertEqual(runner.category(None, THRESHOLD, TOLERANCE), "failed")


class OutcomeMappingTests(unittest.TestCase):
    """Drive run_scenario_trial with controlled analytic targets and evaluation results."""

    @classmethod
    def setUpClass(cls) -> None:
        config = copy.deepcopy(CONFIG)
        config["sampling"]["rates_hz"] = [10]
        config["sampling"]["intervals_ns"] = [100_000_000]
        config["decision_demo"]["sigma_m_per_axis"] = [0.0, 0.05]
        config["decision_demo"]["processes"] = [1]
        cls.config = config

    def _run(self, analytic: float, observed: dict[str, float | None], clean: dict[str, float | None] | None = None):
        clean = clean or {key: analytic for key in KEYS}

        def evaluate(episode, spec, *args, **kwargs):
            value = (clean if episode.episode_id.endswith("-clean") else observed)[spec.key]
            if value is None:
                return runner.Evaluated("invalid_input", None, None, ("forced_failure",))
            return runner.Evaluated("ok", value, None, ())

        def targets(*args, **kwargs):
            return {"none": None, "analytic_min_clearance": analytic}

        with mock.patch.object(runner, "evaluate", evaluate), mock.patch.object(runner, "target_values", targets):
            result = runner.run_scenario_trial(self.config, "e3", "D080", 10_000, trace_trial=-1)
        self.assertEqual([(r["sigma"], r["process"]) for r in result["rows"]], [(0.0, "none"), (0.05, "iid")])
        return result

    def _check(self, analytic: float, expected_analytic: str, table: list[tuple[float | None, str, str]]) -> None:
        """table: (observed value, expected observed category, expected outcome); run in groups of len(KEYS)."""

        for start in range(0, len(table), len(KEYS)):
            chunk = table[start:start + len(KEYS)]
            observed = {key: chunk[i % len(chunk)][0] for i, key in enumerate(KEYS)}
            row = self._run(analytic, observed)["rows"][1]
            self.assertEqual(row["analytic_category"], expected_analytic)
            for i, key in enumerate(KEYS):
                value, category, outcome = chunk[i % len(chunk)]
                with self.subTest(analytic=analytic, observed=value):
                    self.assertEqual(row[f"{key}__category"], category)
                    self.assertEqual(row[f"{key}__outcome"], outcome)
                    if value is None:
                        self.assertIsNone(row[f"{key}__margin_m"])
                    else:
                        self.assertEqual(row[f"{key}__margin_m"], value - THRESHOLD)

    def test_below_geometry(self) -> None:
        self._check(0.15, "below", [
            (0.15, "below", "match"), (JUST_BELOW, "below", "match"), (LOWER, "boundary", "boundary"),
            (THRESHOLD, "boundary", "boundary"), (UPPER, "boundary", "boundary"), (JUST_ABOVE, "above", "opposite"),
            (0.25, "above", "opposite"), (None, "failed", "failed"), (0.10, "below", "match"),
        ])

    def test_above_geometry(self) -> None:
        self._check(0.25, "above", [
            (0.25, "above", "match"), (JUST_ABOVE, "above", "match"), (UPPER, "boundary", "boundary"),
            (THRESHOLD, "boundary", "boundary"), (LOWER, "boundary", "boundary"), (JUST_BELOW, "below", "opposite"),
            (0.15, "below", "opposite"), (None, "failed", "failed"), (0.30, "above", "match"),
        ])

    def test_boundary_control_geometry(self) -> None:
        self._check(THRESHOLD, "boundary", [
            (0.15, "below", "boundary_control_below"), (THRESHOLD, "boundary", "boundary_control_boundary"),
            (0.25, "above", "boundary_control_above"), (JUST_BELOW, "below", "boundary_control_below"),
            (JUST_ABOVE, "above", "boundary_control_above"), (None, "failed", "failed"),
        ])

    def test_analytic_category_uses_the_same_inclusive_rule(self) -> None:
        for analytic, expected in ((LOWER, "boundary"), (UPPER, "boundary"), (JUST_BELOW, "below"),
                                   (JUST_ABOVE, "above")):
            with self.subTest(analytic=analytic):
                row = self._run(analytic, {key: 0.15 for key in KEYS})["rows"][1]
                self.assertEqual(row["analytic_category"], expected)

    def test_failed_observation_is_recorded_as_failure(self) -> None:
        result = self._run(0.15, {key: None for key in KEYS})
        noisy = result["rows"][1]
        self.assertTrue(all(noisy[f"{key}__outcome"] == "failed" for key in KEYS))
        self.assertTrue(all(noisy[f"{key}__status"] == "invalid_input" for key in KEYS))
        self.assertEqual(len(result["failures"]), 1)
        self.assertEqual((result["failures"][0]["sigma"], result["failures"][0]["process"]), (0.05, "iid"))
        clean = result["rows"][0]
        self.assertTrue(all(clean[f"{key}__outcome"] == "match" for key in KEYS))

    def test_zero_noise_row_uses_clean_results(self) -> None:
        row = self._run(0.15, {key: 0.25 for key in KEYS}, clean={key: 0.15 for key in KEYS})["rows"][0]
        self.assertTrue(all(row[f"{key}__outcome"] == "match" for key in KEYS))
        self.assertTrue(all(row[f"{key}__obs_error"] == 0.0 for key in KEYS))


if __name__ == "__main__":
    unittest.main()
