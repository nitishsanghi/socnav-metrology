"""E4 clean grids sample the closest approach exactly (protocol core-v2)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import yaml

from socnav_metrology.experiments import noise
from socnav_metrology.experiments.verdicts import (GAPS_M, SCENARIO_CODE_BASE, TYPES, clean_phase_ns,
                                                    grid_from_spec, scenario_code, verdict_scenario)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = yaml.safe_load((ROOT / "experiments" / "core-v2.yaml").read_text(encoding="utf-8"))
SPEC = PROTOCOL["verdicts"]


class CleanPhaseTests(unittest.TestCase):
    def test_every_clean_grid_contains_the_closest_approach(self) -> None:
        for kind in TYPES:
            for gap_index in (0, len(GAPS_M) // 2, len(GAPS_M) - 1):
                scenario = verdict_scenario(kind, gap_index)
                closest_ns = int(round(scenario.analytic_closest_time_s * 1e9))
                for rate, step in zip(SPEC["rates_hz"], SPEC["intervals_ns"], strict=True):
                    with self.subTest(kind=kind, gap_index=gap_index, rate=rate):
                        grid = noise.time_grid_ns(clean_phase_ns(SPEC["clean"], scenario, step), step)
                        self.assertIn(closest_ns, grid.tolist())

    def test_phase_changes_only_for_the_stop_encounter_at_2_5_hz(self) -> None:
        for kind in TYPES:
            scenario = verdict_scenario(kind, 0)
            for rate, step in zip(SPEC["rates_hz"], SPEC["intervals_ns"], strict=True):
                expected = 200_000_000 if (kind == "stop" and rate == 2.5) else 0
                with self.subTest(kind=kind, rate=rate):
                    self.assertEqual(clean_phase_ns(SPEC["clean"], scenario, step), expected)

    def test_without_the_rule_the_fixed_phase_is_used(self) -> None:
        scenario = verdict_scenario("stop", 0)
        self.assertEqual(clean_phase_ns({"phase_ns": 0}, scenario, 400_000_000), 0)


class GridTests(unittest.TestCase):
    def test_primary_protocol_uses_the_frozen_grid_and_codes(self) -> None:
        gaps, base, stride = grid_from_spec(SPEC)
        self.assertEqual((gaps, base, stride), (GAPS_M, SCENARIO_CODE_BASE, 100))
        self.assertEqual(scenario_code("stop", 5), 10_405)

    def test_robustness_grid_has_distinct_codes_and_covers_the_same_range(self) -> None:
        spec = yaml.safe_load((ROOT / "experiments" / "core-v2-robustness-1cm.yaml").read_text(encoding="utf-8"))["verdicts"]
        gaps, base, stride = grid_from_spec(spec)
        self.assertEqual(len(gaps), 181)
        self.assertEqual((gaps[0], gaps[-1]), (-0.30, 1.50))
        self.assertTrue(set(GAPS_M) <= set(gaps))
        codes = {scenario_code(kind, i, base, stride) for kind in TYPES for i in range(len(gaps))}
        primary = {scenario_code(kind, i) for kind in TYPES for i in range(len(GAPS_M))}
        self.assertEqual(len(codes), 5 * 181)
        self.assertFalse(codes & primary)
        self.assertEqual(verdict_scenario("opposing", 30, gaps, base, stride).analytic_min_centre_distance_m, 0.60)


class StationaryHeadingTests(unittest.TestCase):
    def test_a_standing_person_gets_heading_zero_not_round_off_directions(self) -> None:
        import numpy as np

        from socnav_metrology import adapters_ext
        from socnav_metrology.experiments.runner import build_episode, clean_channels

        scenario = verdict_scenario("curved", 10)  # the person stands still
        for step in SPEC["intervals_ns"]:
            t_ns = noise.time_grid_ns(clean_phase_ns(SPEC["clean"], scenario, step), step)
            clean = clean_channels(scenario, t_ns)
            episode = build_episode("standing", clean, clean.robot_xy, clean.person_xy, None)
            with self.subTest(step=step):
                self.assertEqual({row.yaw for row in adapters_ext.srpb_people(episode)}, {0.0})
                t_s = np.asarray(episode.robot.timestamps_ns, dtype=np.int64) / 1e9
                _, heading = adapters_ext._speed_and_heading(episode.humans[0], t_s, use_supplied_heading=False)
                self.assertTrue(np.all(heading == 0.0))


if __name__ == "__main__":
    unittest.main()


class RoundedDerivedSpeedTests(unittest.TestCase):
    def test_equal_derived_speeds_stay_equal_so_hunav_counts_no_equal_speed_contact(self) -> None:
        from socnav_metrology.experiments.runner import build_episode, clean_channels
        from socnav_metrology.experiments.verdicts import evaluate_verdicts

        # opposing pass with overlapping bodies: robot and person both move at exactly 1.2 m/s
        scenario = verdict_scenario("opposing", 0)
        evaluation = [{"key": "hunav_collision", "profile": "hunav.robot_on_person_collision@35c2d81fc0e8:contract1",
                       "summary": "count", "verdict": "positive"}]
        for step in SPEC["intervals_ns"]:
            t_ns = noise.time_grid_ns(clean_phase_ns(SPEC["clean"], scenario, step), step)
            clean = clean_channels(scenario, t_ns)
            episode = build_episode("tie", clean, clean.robot_xy, clean.person_xy, None)
            with self.subTest(step=step):
                self.assertIs(evaluate_verdicts(episode, evaluation)["hunav_collision__verdict"], False)

    def test_igibson_challenge_episode_length_is_accepted(self) -> None:
        from socnav_metrology.engine import compute
        from socnav_metrology.experiments.runner import build_episode, clean_channels

        scenario = verdict_scenario("opposing", 20)
        t_ns = noise.time_grid_ns(0, 100_000_000)
        clean = clean_channels(scenario, t_ns)
        episode = build_episode("challenge", clean, clean.robot_xy, clean.person_xy, None)
        result = compute(episode, "igibson.personal_space_violation_steps@c1bc8e8a8d26:contract1",
                         params={"goal_policy": "unreachable", "max_step": "challenge"})
        self.assertNotEqual(result.status, "internal_error")


class VariantSwitchTests(unittest.TestCase):
    """R3 / R4 switches: defaults keep the release behaviour; variants behave as declared."""

    @staticmethod
    def _episode(rate_hz: float, kind: str = "opposing", gap_index: int = 20):
        from socnav_metrology.experiments.runner import build_episode, clean_channels

        scenario = verdict_scenario(kind, gap_index)
        step = int(round(1e9 / rate_hz))
        t_ns = noise.time_grid_ns(0, step)
        clean = clean_channels(scenario, t_ns)
        return build_episode(f"v-{rate_hz}", clean, clean.robot_xy, clean.person_xy, None)

    def test_replay_step_thins_when_a_whole_multiple_and_refuses_otherwise(self) -> None:
        from socnav_metrology.adapters_ext import replay_episode
        from socnav_metrology.engine import compute

        thinned = replay_episode(self._episode(100.0), {"replay_step_s": 0.25})
        self.assertEqual(len(thinned.robot.xy_m), 33)  # 0.00, 0.25, ..., 8.00 s
        self.assertEqual(int(np.diff(thinned.robot.timestamps_ns)[0]), 250_000_000)
        same = compute(self._episode(4.0), "crowdnav.danger_frequency@20d678085c06:contract1", params={"goal_policy": "unreachable"})
        viaparam = compute(self._episode(100.0), "crowdnav.danger_frequency@20d678085c06:contract1",
                           params={"goal_policy": "unreachable", "replay_step_s": 0.25})
        self.assertEqual(viaparam.status, "ok")
        self.assertEqual(viaparam.named_summaries, same.named_summaries)
        refused = compute(self._episode(25.0), "crowdnav.danger_frequency@20d678085c06:contract1",
                          params={"goal_policy": "unreachable", "replay_step_s": 0.25})
        self.assertEqual(refused.status, "unsupported")

    def test_srpb_window_changes_noisy_velocity_only(self) -> None:
        from socnav_metrology.adapters_ext import srpb_people

        episode = self._episode(100.0)
        base = srpb_people(episode)
        windowed = srpb_people(episode, 0.2)
        # constant-velocity person: the windowed difference equals the neighbouring one in the interior
        self.assertAlmostEqual(base[50].vx, windowed[50].vx, places=9)
        self.assertEqual(len(base), len(windowed))
