"""E1-X2 (protocol core-v2-e1x2): pairing with E1-P, counts, zero-noise identity, targets, declared exceptions."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from socnav_metrology.engine import resolve_params
from socnav_metrology.experiments import noise, scenarios
from socnav_metrology.experiments.protocol import count_cases, enumerate_cases
from socnav_metrology.registry import get_profile

ROOT = Path(__file__).resolve().parents[1]
E1P = ROOT / "results" / "core-v1" / "e1-position"
PROTOCOL = ROOT / "experiments" / "core-v2-e1x2.yaml"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_e1x", ROOT / "scripts" / "run_e1x.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = _load_script()
E1X2, RUN_CONFIG, DERIVED = RUN.load(PROTOCOL)
EXEMPT = E1X2["outputs"]["trace_exempt_statuses"]


def _task(scenario_id: str, trial_id: int) -> dict:
    return RUN.run_task((RUN_CONFIG, E1X2["evaluations"], DERIVED, scenario_id, trial_id, 0, EXEMPT))


class ProtocolTests(unittest.TestCase):
    def test_pairing_block_equals_core_v1_and_counts_match(self) -> None:
        base = yaml.safe_load((ROOT / "experiments" / "core-v1.yaml").read_text(encoding="utf-8"))
        self.assertEqual(RUN.pairing_errors(E1X2, base), [])
        counts = count_cases(enumerate_cases(RUN_CONFIG, "e1-position"))
        self.assertEqual(counts, E1X2["pairing_with_e1p"]["counts"])
        self.assertEqual(counts, {"unique": 35000, "nominal": 42000})

    def test_evaluations_profiles_and_default_parameters(self) -> None:
        self.assertEqual(E1X2["protocol_id"], "core-v2-e1x2")
        self.assertEqual(DERIVED, [])
        keys = [e["key"] for e in RUN_CONFIG["position_branch"]["evaluations"]]
        self.assertEqual(keys, ["hunav_social", "crowdnav_minsep", "cnpp_socdist", "igibson_psc"])
        for evaluation in E1X2["evaluations"]:
            profile = get_profile(evaluation["profile"])
            self.assertEqual(profile.conformance_status, "faithful")
            self.assertEqual(evaluation["heading"], "not_read")
            resolved, errors = resolve_params(profile, evaluation["params"])
            self.assertEqual(errors, [])
            # written-out defaults; parameters added later must default to the release behaviour
            behaviour_preserving = {"replay_step_s": "log", "person_velocity_window_s": 0.0, "pred_timestep_s": 0.25}
            for name, value in resolved.items():
                self.assertEqual(value, evaluation["params"].get(name, behaviour_preserving.get(name)), name)


class TargetDerivationTests(unittest.TestCase):
    """The geometric facts behind the declared target and domain exceptions, on a dense time grid."""

    t = np.arange(0, 8_400_000_001, 1_000_000) / 1e9

    def _distance(self, scenario_id: str, person_shift_s: float) -> np.ndarray:
        scenario = scenarios.POSITION_SCENARIOS[scenario_id]
        robot = scenario.robot.position(self.t)
        person = scenario.person.position(self.t + person_shift_s)
        return np.hypot(*(person - robot).T)

    def test_centre_distance_never_below_0_8_m(self) -> None:
        for scenario_id in scenarios.POSITION_SCENARIOS:
            with self.subTest(scenario=scenario_id):
                self.assertGreaterEqual(float(self._distance(scenario_id, 0.0).min()), 0.8 - 1e-12)
        self.assertEqual(RUN.target_values("P03", 123_456_789, 10_000_000)["full_personal_space_compliance"], 1.0)

    def test_lagged_and_future_distances(self) -> None:
        for scenario_id in scenarios.POSITION_SCENARIOS:
            with self.subTest(scenario=scenario_id):
                # iGibson collision check: pedestrian one step behind (h <= 0.4 s); threshold 0.3 m.
                self.assertGreater(float(self._distance(scenario_id, -0.4).min()), 0.3)
                # CrowdNav++ intrusion: people's future centres up to 1.25 s ahead; threshold 0.6 m.
                for tau in (0.05, 0.25, 0.5, 1.0, 1.25):
                    self.assertGreaterEqual(float(self._distance(scenario_id, tau).min()), 0.8 - 1e-12)


class TraceExemptionTests(unittest.TestCase):
    def test_exempt_only_and_clean_trace_kept_for_kept_noisy_trace(self) -> None:
        ok = {"a__status": "ok", "a__clean_status": "ok"}
        self.assertFalse(RUN.exempt_only(ok | {"cnpp_socdist__status": "ok", "cnpp_socdist__clean_status": "ok"},
                                         EXEMPT))
        self.assertTrue(RUN.exempt_only(ok | {"cnpp_socdist__status": "ok",
                                              "cnpp_socdist__clean_status": "nonfinite_output"}, EXEMPT))
        self.assertFalse(RUN.exempt_only({"a__status": "invalid_input", "a__clean_status": "ok",
                                          "cnpp_socdist__clean_status": "nonfinite_output"}, EXEMPT))
        base = {"scenario_id": "P01", "trial_id": 3, "rate_hz": 10}
        clean = base | {"sigma": 0.0, "process": "none", "cnpp_socdist__clean_status": "nonfinite_output"}
        exempt_noisy = base | {"sigma": 0.02, "process": "iid", "cnpp_socdist__clean_status": "nonfinite_output"}
        kept_noisy = base | {"sigma": 0.05, "process": "iid", "a__status": "invalid_input"}
        result = {"rows": [clean, exempt_noisy, kept_noisy],
                  "traces": {"P01|none|0.0|10|3": {}, "P01|iid|0.02|10|3": {}, "P01|iid|0.05|10|3": {}}}
        self.assertEqual(RUN.drop_exempt_traces(result, EXEMPT, 0), 1)
        self.assertEqual(sorted(result["traces"]), ["P01|iid|0.05|10|3", "P01|none|0.0|10|3"])


class TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.results = {(s, t): _task(s, t) for s, t in (("P01", 0), ("P04", 7))}
        reference = pd.read_csv(E1P / "rows.csv.gz", usecols=[*RUN.CASE_KEYS, "phase_ns", "observed_sha256"],
                                float_precision="round_trip")
        cls.e1p = reference[reference["scenario_id"].isin(["P01", "P04"])]

    def test_case_count_and_pairing_with_e1p(self) -> None:
        for (scenario_id, trial), result in self.results.items():
            self.assertEqual(len(result["rows"]), 7 * (1 + 3 * 3))
            mine = pd.DataFrame(result["rows"])[[*RUN.CASE_KEYS, "phase_ns", "observed_sha256"]]
            theirs = self.e1p[(self.e1p["scenario_id"] == scenario_id) & (self.e1p["trial_id"] == trial)]
            merged = mine.merge(theirs, on=RUN.CASE_KEYS, suffixes=("", "_e1p"))
            self.assertEqual(len(merged), 70)
            self.assertTrue((merged["phase_ns"] == merged["phase_ns_e1p"]).all())
            self.assertTrue((merged["observed_sha256"] == merged["observed_sha256_e1p"]).all())

    def test_zero_noise_identity(self) -> None:
        for result in self.results.values():
            for row in result["rows"]:
                if row["sigma"] != 0.0:
                    continue
                for e in E1X2["evaluations"]:
                    if row[f"{e['key']}__status"] == "ok":
                        self.assertEqual(row[f"{e['key']}__observed"], row[f"{e['key']}__clean"])
                        self.assertEqual(row[f"{e['key']}__obs_error"], 0.0)

    def test_declared_by_construction_outcomes(self) -> None:
        for result in self.results.values():
            for row in result["rows"]:
                # iGibson PSC: clean exactly 1, sampling-reference error 0, noisy never above 1.
                self.assertEqual(row["igibson_psc__clean"], 1.0)
                self.assertEqual(row["igibson_psc__sampling_error"], 0.0)
                if row["igibson_psc__status"] == "ok":
                    self.assertLessEqual(row["igibson_psc__observed"], 1.0)
                # CrowdNav++: unsupported at 2.5 Hz, no clean intrusion (NaN) elsewhere; never replaced.
                expected = "unsupported" if row["rate_hz"] == 2.5 else "nonfinite_output"
                self.assertEqual(row["cnpp_socdist__clean_status"], expected)
                self.assertIsNone(row["cnpp_socdist__clean"])
                self.assertIsNone(row["cnpp_socdist__obs_error"])
                if row["rate_hz"] == 2.5:
                    self.assertEqual(row["cnpp_socdist__status"], "unsupported")
                for key in ("hunav_social", "crowdnav_minsep", "cnpp_socdist"):
                    self.assertIsNone(row[f"{key}__target"])

    def test_failures_recorded_and_traces_exempted(self) -> None:
        for (scenario_id, trial), result in self.results.items():
            rows = result["rows"]
            non_ok = [row for row in rows if any(v != "ok" for k, v in row.items()
                                                 if k.endswith(("__status", "__clean_status")))]
            self.assertEqual(len(result["failures"]), len(non_ok))
            self.assertEqual(len(non_ok), 70)  # every case has the clean CrowdNav++ exception
            kept = {f"{r['scenario_id']}|{r['process']}|{r['sigma']}|{r['rate_hz']}|{r['trial_id']}" for r in rows
                    if not RUN.exempt_only(r, EXEMPT)}
            if trial == 0:
                self.assertEqual(len(result["traces"]), 70)  # the traced trial keeps every trace
            else:
                self.assertTrue(set(result["traces"]) >= kept)
                self.assertEqual(result["traces_exempted"] + len(result["traces"]), 70)


if __name__ == "__main__":
    unittest.main()
