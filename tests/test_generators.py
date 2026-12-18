"""Deterministic experiment-generator checks: identity, pairing, counts and replay.

Statistical variance/covariance checks with independent validation seeds are in
scripts/validate_generators.py (evidence/e1-001-generator-validation.json).
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from socnav_metrology.experiments import noise
from socnav_metrology.experiments.protocol import load_protocol
from socnav_metrology.experiments.runner import run_scenario_trial

ROOT = Path(__file__).resolve().parents[1]


class GeneratorPairingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_protocol(ROOT / "experiments" / "core-v1.yaml")
        cls.position = run_scenario_trial(cls.config, "e1-position", "P02", 10_003, trace_trial=10_003)
        cls.speed = run_scenario_trial(cls.config, "e1-velocity", "V01", 10_003, trace_trial=10_003)

    def _trace(self, result, scenario, process, sigma, rate):
        return result["traces"][f"{scenario}|{process}|{sigma}|{rate}|10003"]

    def test_row_counts_and_weights(self) -> None:
        self.assertEqual(len(self.position["rows"]), 7 * (1 + 3 * 3))
        self.assertEqual(len(self.speed["rows"]), 7 * (1 + 3 * 3))
        weights = {(r["sigma"] == 0.0, r["nominal_weight"]) for r in self.position["rows"]}
        self.assertEqual(weights, {(True, 3), (False, 1)})
        self.assertEqual(sum(r["nominal_weight"] for r in self.position["rows"]), 7 * 4 * 3)

    def test_zero_noise_identity(self) -> None:
        for result in (self.position, self.speed):
            for row in result["rows"]:
                if row["sigma"] == 0.0:
                    for key, value in row.items():
                        if key.endswith("__obs_error"):
                            self.assertEqual(value, 0.0, key)

    def test_noise_is_nested_across_rates_and_scaled_across_sigma(self) -> None:
        clean_100 = self._trace(self.position, "P02", "none", 0.0, 100)["robot_xy"]
        clean_20 = self._trace(self.position, "P02", "none", 0.0, 20)["robot_xy"]
        for process in ("iid", "exp_tau0.2", "exp_tau1"):
            with self.subTest(process=process):
                e100 = self._trace(self.position, "P02", process, 0.05, 100)["robot_xy"] - clean_100
                e20 = self._trace(self.position, "P02", process, 0.05, 20)["robot_xy"] - clean_20
                np.testing.assert_allclose(e20, e100[::5], rtol=0, atol=1e-15)
                e100_small = self._trace(self.position, "P02", process, 0.02, 100)["robot_xy"] - clean_100
                np.testing.assert_allclose(e100_small / 0.02, e100 / 0.05, rtol=1e-12, atol=1e-12)

    def test_velocity_branch_leaves_positions_clean(self) -> None:
        clean = self._trace(self.speed, "V01", "none", 0.0, 50)
        noisy = self._trace(self.speed, "V01", "exp_tau1", 0.1, 50)
        np.testing.assert_array_equal(clean["robot_xy"], noisy["robot_xy"])
        self.assertFalse(np.array_equal(clean["speed"], noisy["speed"]))

    def test_agents_are_independent_streams(self) -> None:
        trace = self._trace(self.position, "P02", "iid", 0.1, 100)
        clean = self._trace(self.position, "P02", "none", 0.0, 100)
        robot_error = trace["robot_xy"] - clean["robot_xy"]
        person_error = trace["person_xy"] - clean["person_xy"]
        self.assertFalse(np.allclose(robot_error, person_error))

    def test_trace_errors_follow_declared_streams_per_agent_and_axis(self) -> None:
        """Injected error = sigma * unit_process(branch 1, P02 code 2, trial, process, agent code)[base, axis]."""

        for process in ("iid", "exp_tau0.2", "exp_tau1"):
            for rate, step_ns in ((100, 10_000_000), (20, 50_000_000), (2.5, 400_000_000)):
                clean = self._trace(self.position, "P02", "none", 0.0, rate)
                noisy = self._trace(self.position, "P02", process, 0.05, rate)
                for agent, key in (("robot", "robot_xy"), ("person", "person_xy")):
                    with self.subTest(process=process, rate=rate, agent=agent):
                        unit = noise.unit_process(1, 2, 10_003, process, noise.AGENT_CODES[agent], 2)
                        expected = 0.05 * unit[noise.base_indices(step_ns)]
                        error = noisy[key] - clean[key]
                        self.assertEqual(error.shape, expected.shape)
                        np.testing.assert_allclose(error[:, 0], expected[:, 0], rtol=0, atol=1e-14)
                        np.testing.assert_allclose(error[:, 1], expected[:, 1], rtol=0, atol=1e-14)

    def test_unit_process_follows_rng_contract_on_both_axes(self) -> None:
        """Entropy layout, one (801, n_axes) draw, and the AR(1) recursion applied per axis."""

        for process in ("iid", "exp_tau0.2", "exp_tau1"):
            for agent_code in (0, 1):
                with self.subTest(process=process, agent=agent_code):
                    entropy = [noise.MASTER_SEED, 1, 2, 10_003, noise.PROCESS_CODES[process], agent_code]
                    xi = noise.generator(entropy).standard_normal((noise.BASE_SAMPLES, 2))
                    errors = noise.unit_process(1, 2, 10_003, process, agent_code, 2)
                    tau = noise.PROCESS_TAU_S[process]
                    if tau is None:
                        np.testing.assert_array_equal(errors, xi)
                        continue
                    r = noise.rho(tau)
                    np.testing.assert_array_equal(errors[0], xi[0])
                    np.testing.assert_array_equal(errors[1:], r * errors[:-1] + math.sqrt(1.0 - r * r) * xi[1:])

    def test_agent_and_axis_streams_are_independent_at_small_lags(self) -> None:
        """Pooled over 100 trials: robot/person and x/y cross-correlations at lags -1, 0, 1 are near zero.

        Bound: 5 standard errors of a cross-correlation between independent unit AR(1) series with
        base-step correlation r, sqrt((1 + r^2) / (1 - r^2) / N). A shared or shifted stream gives ~1.
        """

        def cross(a: np.ndarray, b: np.ndarray, lag: int) -> float:
            if lag >= 0:
                return float(np.mean(a[:, : a.shape[1] - lag] * b[:, lag:]))
            return float(np.mean(a[:, -lag:] * b[:, : b.shape[1] + lag]))

        for process in ("iid", "exp_tau0.2", "exp_tau1"):
            tau = noise.PROCESS_TAU_S[process]
            r = 0.0 if tau is None else noise.rho(tau)
            robot = np.stack([noise.unit_process(1, 2, trial, process, 0, 2) for trial in range(100)])
            person = np.stack([noise.unit_process(1, 2, trial, process, 1, 2) for trial in range(100)])
            bound = 5.0 * math.sqrt((1.0 + r * r) / (1.0 - r * r) / (100 * noise.BASE_SAMPLES))
            for lag in (-1, 0, 1):
                with self.subTest(process=process, lag=lag):
                    self.assertLess(abs(cross(robot[..., 0], person[..., 0], lag)), bound)
                    self.assertLess(abs(cross(robot[..., 1], person[..., 1], lag)), bound)
                    self.assertLess(abs(cross(robot[..., 0], robot[..., 1], lag)), bound)
                    self.assertLess(abs(cross(person[..., 0], person[..., 1], lag)), bound)

    def test_phase_shared_and_replayed(self) -> None:
        phases = {row["phase_ns"] for row in self.position["rows"]}
        self.assertEqual(phases, {noise.phase_ns(2, 10_003)})
        again = run_scenario_trial(self.config, "e1-position", "P02", 10_003, trace_trial=-1)
        self.assertEqual([r["observed_sha256"] for r in again["rows"]],
                         [r["observed_sha256"] for r in self.position["rows"]])


if __name__ == "__main__":
    unittest.main()
