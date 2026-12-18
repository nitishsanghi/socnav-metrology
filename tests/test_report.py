from __future__ import annotations

import unittest

import numpy as np

from socnav_metrology.engine import compute
from socnav_metrology.models import AgentTrack, Episode
from socnav_metrology.report import build_signature, json_safe


SNB_RATIO = "socnavbench.path_length_ratio@2724ea85ff22:contract1"
REF_RATIO = "ref.path_ratio@snm:v1"


def _straight_episode() -> Episode:
    timestamps = np.arange(5, dtype=np.int64) * np.int64(100_000_000)
    xy = np.column_stack((np.linspace(0.0, 2.0, 5), np.full(5, 1.0)))
    robot = AgentTrack("robot", "robot", timestamps, xy, goal_xy_m=xy[-1].copy(), goal_yaw_rad=0.0)
    return Episode("straight", robot)


class ReportTests(unittest.TestCase):
    def _signature(self, timestamps: np.ndarray, params: dict | None = None) -> str:
        return build_signature(
            profile="example@abc:contract1",
            contract="contract1",
            rate="10Hz",
            channel="position",
            sigma="unknown",
            tau="unknown",
            agent_cov="unknown",
            aggregation="native",
            rounding="none",
            resampling="none",
            timestamps_ns=timestamps,
            params={"b": 2, "a": 1} if params is None else params,
            library_version="0.1.0a0",
        )

    def test_signature_is_deterministic_and_ordered(self) -> None:
        timestamps = np.asarray([0, 100_000_000, 200_000_000], dtype=np.int64)
        first = self._signature(timestamps)
        second = self._signature(timestamps.copy())
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("snm-signature-v1|profile="))
        self.assertIn("|time_grid_sha256=", first)
        self.assertIn("|params_sha256=", first)

    def test_time_grid_changes_signature(self) -> None:
        first = self._signature(np.asarray([0, 100_000_000], dtype=np.int64))
        second = self._signature(np.asarray([0, 200_000_000], dtype=np.int64))
        self.assertNotEqual(first, second)

    def test_params_change_signature_and_key_order_does_not(self) -> None:
        timestamps = np.asarray([0, 100_000_000], dtype=np.int64)
        base = self._signature(timestamps, {"a": 1, "b": 2})
        self.assertEqual(base, self._signature(timestamps, {"b": 2, "a": 1}))
        self.assertNotEqual(base, self._signature(timestamps, {"a": 1, "b": 3}))
        self.assertNotEqual(base, self._signature(timestamps, {"a": 1}))
        self.assertNotEqual(base, self._signature(timestamps, {"a": "1", "b": 2}))

    def test_engine_signature_uses_resolved_params(self) -> None:
        """Omitted and explicit-default params sign identically; a different value changes the signature."""

        episode = _straight_episode()
        for profile, name, default, other in ((SNB_RATIO, "goal_policy", "endpoint", "explicit"),
                                              (REF_RATIO, "denominator", "endpoint", "goal")):
            with self.subTest(profile=profile):
                omitted = compute(episode, profile)
                explicit_default = compute(episode, profile, params={name: default})
                changed = compute(episode, profile, params={name: other})
                for result in (omitted, explicit_default, changed):
                    self.assertEqual(result.status, "ok", [d.message for d in result.diagnostics])
                self.assertEqual(omitted.signature, explicit_default.signature)
                self.assertNotEqual(omitted.signature, changed.signature)
                # The goal equals the last sample, so only the signature (not the value) records the choice.
                self.assertEqual(omitted.native_value, changed.native_value)

    def test_nonfinite_requires_explicit_handling(self) -> None:
        with self.assertRaises(ValueError):
            json_safe(float("nan"))


if __name__ == "__main__":
    unittest.main()

