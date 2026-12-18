from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from socnav_metrology import HUNAV_OVERACCELERATION_PROFILE
from socnav_metrology.engine import compute
from socnav_metrology.models import AgentTrack, Episode
from socnav_metrology.registry import get_profile


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "fixtures" / "hunav_avg_overacceleration" / "golden.json"


def episode_from_case(case: dict[str, object]) -> Episode:
    inputs = case["input"]
    timestamps = np.asarray(inputs["timestamps_ns"], dtype=np.int64)
    speed = np.asarray(inputs["linear_vel_mps"], dtype=np.float64)
    seconds = timestamps.astype(np.float64) / 1e9
    xy = np.column_stack((seconds + 0.5 * seconds**2, np.zeros_like(seconds)))
    robot = AgentTrack(
        agent_id="robot",
        role="robot",
        timestamps_ns=timestamps,
        xy_m=xy,
        linear_vel_mps=speed,
    )
    return Episode(episode_id=str(case["fixture_id"]), robot=robot)


class GoldenProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = json.loads(GOLDEN.read_text(encoding="utf-8"))
        cls.profile = get_profile(HUNAV_OVERACCELERATION_PROFILE)

    def test_fixture_was_generated_independently(self) -> None:
        self.assertFalse(self.fixture["generator"]["imports_release_implementation"])
        self.assertEqual(
            self.fixture["upstream"]["commit"],
            "35c2d81fc0e8166a3d124558fd718dd03e8a914c",
        )
        self.assertEqual(self.fixture["upstream"]["source_sha256"], self.profile.source["sha256"])

    def test_every_golden_case(self) -> None:
        atol = float(self.profile.tolerances["atol"])
        rtol = float(self.profile.tolerances["rtol"])
        for case in self.fixture["cases"]:
            with self.subTest(case=case["fixture_id"]):
                result = compute(episode_from_case(case), HUNAV_OVERACCELERATION_PROFILE)
                self.assertEqual(result.status, "ok")
                expected = case["expected"]
                self.assertTrue(np.isclose(result.native_value[0], expected["mean"], atol=atol, rtol=rtol))
                np.testing.assert_allclose(
                    result.native_value[1],
                    expected["signed_sequence"],
                    atol=atol,
                    rtol=rtol,
                )
                self.assertEqual(len(result.native_value[1]), len(case["input"]["timestamps_ns"]))

    def test_wrong_mean_denominator_mutation_is_rejected(self) -> None:
        case = self.fixture["cases"][1]
        episode = episode_from_case(case)
        result = compute(episode, HUNAV_OVERACCELERATION_PROFILE)
        sequence = np.asarray(result.native_value[1][1:])
        wrong = float(np.sum(np.abs(sequence)) / len(sequence))
        expected = float(case["expected"]["mean"])
        self.assertFalse(
            np.isclose(
                wrong,
                expected,
                atol=float(self.profile.tolerances["atol"]),
                rtol=float(self.profile.tolerances["rtol"]),
            )
        )


if __name__ == "__main__":
    unittest.main()

