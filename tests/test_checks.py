"""Protocol structural and analytic checks (experiments.checks.run_checks) on tiny row frames."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from socnav_metrology.experiments.checks import run_checks
from socnav_metrology.experiments.protocol import load_protocol
from socnav_metrology.experiments.runner import run_scenario_trial

ROOT = Path(__file__).resolve().parents[1]
PHASE = 123_456_789
STEP = 100_000_000


def _tiny_config(stage: str) -> dict:
    """core-v1 reduced to one pilot trial and one rate (10 Hz); the check logic is unchanged."""

    config = copy.deepcopy(load_protocol(ROOT / "experiments" / "core-v1.yaml"))
    config["trials"]["pilot_ids"] = [10_000]
    config["sampling"]["rates_hz"] = [10]
    config["sampling"]["intervals_ns"] = [STEP]
    config["sampling"]["sample_counts"] = [81]
    if stage == "e1-velocity":
        config["scalar_speed_branch"]["scenarios"] = ["V01"]
        config["scalar_speed_branch"]["sigma_mps"] = [0.0, 0.05]
    return config


def _velocity_rows() -> pd.DataFrame:
    """Four unique V01 cases: sigma 0 (weight 3) and sigma 0.05 for the three processes."""

    records = []
    for sigma, process, error in ((0.0, "none", 0.0), (0.05, "iid", 0.3), (0.05, "exp_tau0.2", -0.2),
                                  (0.05, "exp_tau1", 0.1)):
        records.append({
            "stage": "e1-velocity", "scenario_id": "V01", "rng_scenario_code": 101, "trial_id": 10_000,
            "rate_hz": 10, "step_ns": STEP, "n_samples": 81, "first_ns": PHASE, "last_ns": PHASE + 8_000_000_000,
            "phase_ns": PHASE, "sigma": sigma, "process": process, "nominal_weight": 3 if sigma == 0.0 else 1,
            "observed_sha256": f"sha-{process}", "negative_speed_observations": 0,
            "hunav_overacc__status": "ok", "hunav_overacc__clean_status": "ok",
            "hunav_overacc__clean": 0.98765, "hunav_overacc__observed": 0.98765 + error,
            "hunav_overacc__obs_error": error, "hunav_overacc__target": 0.98765,
            "hunav_overacc__sampling_error": 0.0,
        })
    return pd.DataFrame.from_records(records)


def _passes(config: dict, stage: str, rows: pd.DataFrame, failures: list | None = None) -> dict[str, bool]:
    results = run_checks(config, stage, rows, failures or [], pilot=True)
    names = [r["check"] for r in results]
    assert len(names) == len(set(names)), names
    return {r["check"]: r["pass"] for r in results}


class SyntheticRowsTests(unittest.TestCase):
    STAGE = "e1-velocity"

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _tiny_config(cls.STAGE)

    def assertOnlyFailing(self, passes: dict[str, bool], failing: set[str]) -> None:
        self.assertEqual({name for name, ok in passes.items() if not ok}, failing)

    def test_consistent_frame_passes_every_check(self) -> None:
        passes = _passes(self.config, self.STAGE, _velocity_rows())
        self.assertIn("zero_noise_identity", passes)
        self.assertIn("hunav_clean_equals_closed_form_legacy_prediction", passes)
        self.assertOnlyFailing(passes, set())

    def test_nan_zero_noise_error_fails_identity(self) -> None:
        """A missing (NaN) zero-noise observation error must not count as an exact zero."""

        rows = _velocity_rows()
        rows.loc[rows["sigma"] == 0.0, "hunav_overacc__obs_error"] = np.nan
        self.assertOnlyFailing(_passes(self.config, self.STAGE, rows), {"zero_noise_identity"})

    def test_nonzero_zero_noise_error_fails_identity(self) -> None:
        rows = _velocity_rows()
        rows.loc[rows["sigma"] == 0.0, "hunav_overacc__obs_error"] = 1e-15
        self.assertOnlyFailing(_passes(self.config, self.STAGE, rows), {"zero_noise_identity"})

    def test_structural_violations_are_detected(self) -> None:
        def duplicated(rows):
            return pd.concat([rows, rows.iloc[[1]]], ignore_index=True)

        def second_phase(rows):
            rows.loc[1, ["phase_ns", "first_ns"]] = PHASE + 1
            rows.loc[1, "last_ns"] = PHASE + 1 + 8_000_000_000
            return rows

        def phase_out_of_range(rows):
            rows[["phase_ns", "first_ns"]] = 400_000_000
            rows["last_ns"] = 400_000_000 + 8_000_000_000
            return rows

        def short_grid(rows):
            rows.loc[2, "n_samples"] = 80
            return rows

        def short_window(rows):
            rows.loc[2, "last_ns"] -= STEP
            return rows

        def zero_noise_label(rows):
            rows.loc[0, "nominal_weight"] = 1
            return rows

        def closed_form(rows):
            rows.loc[0, "hunav_overacc__clean"] += 1e-6
            return rows

        expectations = {
            "duplicate_case": (duplicated, {"counts_reconcile", "unique_case_keys"}),
            "second_phase": (second_phase, {"pairing_single_phase_per_scenario_trial"}),
            "phase_out_of_range": (phase_out_of_range, {"phase_range"}),
            "short_grid": (short_grid, {"exact_sample_counts"}),
            "short_window": (short_window, {"paired_8s_durations"}),
            "zero_noise_weight": (zero_noise_label, {"counts_reconcile", "zero_noise_process_label"}),
            "closed_form_gap": (closed_form, {"hunav_clean_equals_closed_form_legacy_prediction"}),
        }
        for name, (mutate, failing) in expectations.items():
            with self.subTest(mutation=name):
                self.assertOnlyFailing(_passes(self.config, self.STAGE, mutate(_velocity_rows())), failing)

    def test_failure_rows_must_match_failure_records(self) -> None:
        rows = _velocity_rows()
        rows.loc[3, "hunav_overacc__status"] = "nonfinite_output"
        rows.loc[3, ["hunav_overacc__observed", "hunav_overacc__obs_error"]] = np.nan
        self.assertOnlyFailing(_passes(self.config, self.STAGE, rows), {"failures_recorded"})
        record = {"scenario_id": "V01", "trial_id": 10_000, "sigma": 0.05, "process": "exp_tau1"}
        self.assertOnlyFailing(_passes(self.config, self.STAGE, rows, [record]), set())

    def test_trial_ids_must_match_pilot_ids(self) -> None:
        rows = _velocity_rows()
        rows["trial_id"] = 10_001
        self.assertIn("trial_ids", {n for n, ok in _passes(self.config, self.STAGE, rows).items() if not ok})


class RunnerRowsTests(unittest.TestCase):
    """Rows produced by the real runner on the reduced protocol pass every check."""

    def _run(self, stage: str, scenario_ids: list[str], trace_trial: int = -1) -> tuple[dict, pd.DataFrame, list]:
        config = _tiny_config(stage)
        results = [run_scenario_trial(config, stage, sid, 10_000, trace_trial=trace_trial) for sid in scenario_ids]
        rows = pd.DataFrame.from_records([row for result in results for row in result["rows"]])
        failures = [failure for result in results for failure in result["failures"]]
        self.traces = {key: value for result in results for key, value in result["traces"].items()}
        return config, rows, failures

    def test_velocity_stage(self) -> None:
        config, rows, failures = self._run("e1-velocity", ["V01"])
        self.assertEqual(len(rows), 4)
        passes = _passes(config, "e1-velocity", rows, failures)
        self.assertEqual({n for n, ok in passes.items() if not ok}, set())

    def test_trace_pairing_check(self) -> None:
        config, rows, failures = self._run("e1-velocity", ["V01"], trace_trial=10_000)
        results = {r["check"]: r for r in run_checks(config, "e1-velocity", rows, failures, pilot=True,
                                                     traces=self.traces)}
        pairing = results["noise_pairing_across_rates_and_sigma"]
        self.assertTrue(pairing["pass"], pairing["detail"])
        self.assertEqual(pairing["detail"]["traces_checked"], 3)
        self.traces["V01|exp_tau1|0.05|10|10000"]["speed"] = self.traces["V01|exp_tau1|0.05|10|10000"]["speed"] + 1e-6
        results = {r["check"]: r for r in run_checks(config, "e1-velocity", rows, failures, pilot=True,
                                                     traces=self.traces)}
        self.assertFalse(results["noise_pairing_across_rates_and_sigma"]["pass"])

    def test_decision_stage(self) -> None:
        config, rows, failures = self._run("e3", ["D075", "D080", "D085"])
        self.assertEqual(len(rows), 3 * (1 + 3))
        passes = _passes(config, "e3", rows, failures)
        self.assertIn("e3_analytic_categories", passes)
        self.assertEqual({n for n, ok in passes.items() if not ok}, set())

    def test_decision_stage_nan_zero_noise_error_fails_identity(self) -> None:
        config, rows, failures = self._run("e3", ["D075", "D080", "D085"])
        rows.loc[(rows["sigma"] == 0.0) & (rows["scenario_id"] == "D080"), "hunav_min__obs_error"] = np.nan
        failing = {n for n, ok in _passes(config, "e3", rows, failures).items() if not ok}
        self.assertEqual(failing, {"zero_noise_identity"})


if __name__ == "__main__":
    unittest.main()
