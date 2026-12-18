"""Locked analysis rules: statistics, paired bootstrap, failure suppression and E3 accounting."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from socnav_metrology.experiments import analysis, noise


def _rows(values, *, status="ok", sigma=0.05, scenario="P01", code=1, key="m"):
    n = len(values)
    return pd.DataFrame({
        "scenario_id": scenario, "rng_scenario_code": code, "trial_id": np.arange(n), "rate_hz": 10.0,
        "sigma": sigma, "process": "iid", "nominal_weight": 1,
        f"{key}__status": status, f"{key}__clean_status": "ok", f"{key}__clean": 1.0,
        f"{key}__observed": 1.0 + np.asarray(values), f"{key}__obs_error": np.asarray(values, dtype=float),
        f"{key}__target": 1.0, f"{key}__sampling_error": 0.0,
    })


class StatisticsTests(unittest.TestCase):
    def test_statistics_definitions(self) -> None:
        values = np.arange(1, 101, dtype=float)
        stats = analysis.statistics(values)
        self.assertEqual(stats["bias"], 50.5)
        self.assertAlmostEqual(stats["rmse"], np.sqrt(np.mean(values**2)))
        self.assertAlmostEqual(stats["q05"], 5.95, places=12)  # index 0.05*99 = 4.95 -> 5 + 0.95
        self.assertAlmostEqual(stats["q50"], 50.5)

    def test_linear_quantiles_match_hand_interpolation(self) -> None:
        """Method "linear": virtual index (n-1)q on sorted data, then linear interpolation."""

        # Sorted [0, 10, 20, 40]: q05 index 0.15 -> 0 + 0.15*10; q50 index 1.5 -> 10 + 0.5*10;
        # q95 index 2.85 -> 20 + 0.85*20.
        stats = analysis.statistics(np.asarray([40.0, 0.0, 20.0, 10.0]))
        self.assertAlmostEqual(stats["q05"], 1.5, places=12)
        self.assertAlmostEqual(stats["q50"], 15.0, places=12)
        self.assertAlmostEqual(stats["q95"], 37.0, places=12)
        # 1..100: q05 index 4.95 -> 5 + 0.95*1; q95 index 94.05 -> 95 + 0.05*1.
        stats = analysis.statistics(np.arange(100, 0, -1, dtype=float))
        self.assertAlmostEqual(stats["q05"], 5.95, places=12)
        self.assertAlmostEqual(stats["q95"], 95.05, places=12)
        self.assertEqual(analysis.statistics(np.asarray([-2.5]))["q05"], -2.5)

    def test_bootstrap_quantiles_on_identity_resamples(self) -> None:
        """If every resample is the original sample, each interval collapses to the hand value."""

        values = np.asarray([40.0, 0.0, 20.0, 10.0])
        identity = np.tile(np.arange(4), (2000, 1))
        intervals = analysis.bootstrap_intervals(values, identity)
        for name, expected in (("bias", 17.5), ("rmse", np.sqrt(2100.0 / 4)), ("q05", 1.5), ("q50", 15.0),
                               ("q95", 37.0)):
            with self.subTest(statistic=name):
                self.assertAlmostEqual(intervals[name][0], expected, places=12)
                self.assertAlmostEqual(intervals[name][1], expected, places=12)

    def test_bootstrap_indices_are_declared_and_replayable(self) -> None:
        first = noise.bootstrap_indices(1, 5)
        second = noise.bootstrap_indices(1, 5)
        self.assertEqual(first.shape, (2000, 100))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, noise.bootstrap_indices(2, 5)))
        self.assertTrue(first.min() >= 0 and first.max() <= 99)

    def test_intervals_bracket_estimate_for_smooth_data(self) -> None:
        rng = np.random.default_rng(0)
        values = rng.normal(0.3, 1.0, 100)
        intervals = analysis.bootstrap_intervals(values, noise.bootstrap_indices(1, 1))
        stats = analysis.statistics(values)
        for name in ("bias", "rmse", "q50"):
            lo, hi = intervals[name]
            self.assertLess(lo, stats[name])
            self.assertGreater(hi, stats[name])


class SummaryTests(unittest.TestCase):
    def test_complete_condition_gets_intervals(self) -> None:
        table = analysis.summarize_errors(_rows(np.linspace(-1, 1, 100)), branch_code=1, error_column="obs_error",
                                          sigma_filter="positive")
        self.assertEqual(table["intervals"].iloc[0], "bootstrap_2000_trial_ids")
        self.assertEqual(table["n_ok"].iloc[0], 100)

    def test_failure_suppresses_intervals_and_is_counted(self) -> None:
        rows = _rows(np.linspace(-1, 1, 100))
        rows.loc[7, "m__status"] = "nonfinite_output"
        rows.loc[7, "m__obs_error"] = np.nan
        table = analysis.summarize_errors(rows, branch_code=1, error_column="obs_error", sigma_filter="positive")
        self.assertTrue(table["intervals"].iloc[0].startswith("suppressed"))
        self.assertEqual(table["n_ok"].iloc[0], 99)
        self.assertIn("nonfinite_output=1", table["status_counts"].iloc[0])
        self.assertNotIn("bias_lo", table.columns)

    def test_model_check_ratios(self) -> None:
        n = 100
        deviation = np.linspace(-0.5, 0.5, n)

        def frame(process, value, sigma=0.05):
            return pd.DataFrame({"scenario_id": "P01", "rng_scenario_code": 1, "trial_id": np.arange(n),
                                 "rate_hz": 10.0, "sigma": sigma, "process": process,
                                 "k__ms": value, "k__ms_pred": 4.0})

        rows = pd.concat([frame("iid", 4.0 * (1.0 + deviation)), frame("exp_tau1", 8.0),
                          frame("none", np.nan, sigma=0.0)], ignore_index=True)
        table = analysis.summarize_model_checks(rows, branch_code=1, value="k__ms", prediction="k__ms_pred")
        self.assertEqual(list(table["process"]), ["exp_tau1", "iid"])  # sigma = 0 rows are excluded
        constant = table[table["process"] == "exp_tau1"].iloc[0]
        self.assertEqual((constant["ratio_mean"], constant["ratio_lo"], constant["ratio_hi"]), (2.0, 2.0, 2.0))
        self.assertEqual((constant["n"], constant["prediction"], constant["mean_observed"]), (100, 4.0, 8.0))
        varied = table[table["process"] == "iid"].iloc[0]
        self.assertAlmostEqual(varied["ratio_mean"], 1.0, places=12)
        self.assertAlmostEqual(varied["mean_observed"], 4.0, places=12)
        self.assertLess(varied["ratio_lo"], 1.0)
        self.assertGreater(varied["ratio_hi"], 1.0)
        # Standard error of the mean ratio is std(deviation)/10 ~ 0.029, so the 95% width is ~0.11.
        self.assertTrue(0.08 < varied["ratio_hi"] - varied["ratio_lo"] < 0.15)
        shuffled = rows.sample(frac=1.0, random_state=3)
        again = analysis.summarize_model_checks(shuffled, branch_code=1, value="k__ms", prediction="k__ms_pred")
        pd.testing.assert_frame_equal(again.reset_index(drop=True), table.reset_index(drop=True))

    def test_failure_accounting_uses_nominal_weights(self) -> None:
        rows = _rows(np.zeros(3), sigma=0.0)
        rows["nominal_weight"] = 3
        table = analysis.failure_accounting(rows, "e1-position")
        observed = table[(table["input"] == "observed") & (table["status"] == "ok")].iloc[0]
        self.assertEqual((observed["unique_cases"], observed["nominal_cases"]), (3, 9))


class DecisionTests(unittest.TestCase):
    def test_outcomes_and_flip_proportion(self) -> None:
        n = 100
        categories = ["below"] * 90 + ["above"] * 7 + ["boundary"] * 3
        outcomes = ["match"] * 90 + ["opposite"] * 7 + ["boundary"] * 3
        rows = pd.DataFrame({"scenario_id": "D075", "trial_id": np.arange(n), "rate_hz": 2.5, "sigma": 0.05,
                             "process": "iid", "analytic_category": "below", "k__category": categories,
                             "k__outcome": outcomes, "k__margin_m": np.linspace(-0.1, 0.1, n)})
        table = analysis.summarize_decisions(rows, keys=["k"])
        record = table.iloc[0]
        self.assertEqual((record["n_match"], record["n_opposite"], record["n_boundary"], record["n_failed"]),
                         (90, 7, 3, 0))
        self.assertAlmostEqual(record["flip_proportion"], 0.07)
        self.assertTrue(record["outcomes_sum_to_planned"])
        self.assertLessEqual(record["flip_lo"], 0.07)
        self.assertGreaterEqual(record["flip_hi"], 0.07)

    def test_boundary_control_has_no_flip_rate(self) -> None:
        rows = pd.DataFrame({"scenario_id": "D080", "trial_id": np.arange(100), "rate_hz": 10.0, "sigma": 0.0,
                             "process": "none", "analytic_category": "boundary", "k__category": "above",
                             "k__outcome": "boundary_control_above", "k__margin_m": 0.01})
        record = analysis.summarize_decisions(rows, keys=["k"]).iloc[0]
        self.assertIsNone(record["flip_proportion"])
        self.assertEqual(record["n_category_above"], 100)
        self.assertTrue(record["outcomes_sum_to_planned"])


if __name__ == "__main__":
    unittest.main()
