from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from socnav_metrology import HUNAV_OVERACCELERATION_PROFILE
from socnav_metrology.data import InputError, load_episode_csv, make_vs1_episode, timestamp_seconds_to_ns
from socnav_metrology.models import AgentTrack, Episode
from socnav_metrology.registry import get_profile
from socnav_metrology.validation import Requirements, validate_for_profile


HUNAV_MIN_DIST = "hunav.minimum_distance_to_people@35c2d81fc0e8:contract1"
SNB_JERK = "socnavbench.robot_jerk@2724ea85ff22:contract1"
SNB_RATIO = "socnavbench.path_length_ratio@2724ea85ff22:contract1"
SNB_IRREG = "socnavbench.path_irregularity@2724ea85ff22:contract1"


def _validate(episode: Episode, profile_id: str, params: dict | None = None):
    """The validation the engine and CLI apply before any metric computation."""

    return validate_for_profile(episode, Requirements.from_record(get_profile(profile_id).raw), params)


def _codes(diagnostics) -> set[str]:
    return {item.code for item in diagnostics}


def _robot(n: int = 6, **channels) -> AgentTrack:
    timestamps = np.arange(n, dtype=np.int64) * np.int64(100_000_000)
    xy = np.column_stack((np.linspace(0.0, 2.0, n), np.full(n, 1.0)))
    return AgentTrack("robot", "robot", timestamps, channels.pop("xy_m", xy), **channels)


class TimestampTests(unittest.TestCase):
    def test_round_half_even(self) -> None:
        self.assertEqual(int(timestamp_seconds_to_ns("0.0000000005")), 0)
        self.assertEqual(int(timestamp_seconds_to_ns("0.0000000015")), 2)
        self.assertEqual(int(timestamp_seconds_to_ns("-0.0000000015")), -2)

    def test_duplicate_timestamp_is_rejected(self) -> None:
        episode = make_vs1_episode(5)
        timestamps = episode.robot.timestamps_ns.copy()
        timestamps[2] = timestamps[1]
        robot = AgentTrack(
            agent_id=episode.robot.agent_id,
            role="robot",
            timestamps_ns=timestamps,
            xy_m=episode.robot.xy_m,
            linear_vel_mps=episode.robot.linear_vel_mps,
        )
        broken = Episode(episode_id="duplicate", robot=robot)
        status, diagnostics = _validate(broken, HUNAV_OVERACCELERATION_PROFILE)
        self.assertEqual(status, "invalid_input")
        self.assertIn("non_increasing_timestamp", _codes(diagnostics))

    def test_vs1_shape_and_dtype(self) -> None:
        episode = make_vs1_episode(20)
        self.assertEqual(episode.robot.timestamps_ns.dtype, np.dtype("int64"))
        self.assertEqual(episode.robot.xy_m.shape, (21, 2))
        self.assertEqual(_validate(episode, HUNAV_OVERACCELERATION_PROFILE), (None, []))

    def test_missing_required_speed_channel_is_rejected(self) -> None:
        episode = Episode("no_speed", _robot())
        status, diagnostics = _validate(episode, HUNAV_OVERACCELERATION_PROFILE)
        self.assertEqual(status, "invalid_input")
        self.assertIn("missing_linear_vel_mps", _codes(diagnostics))


class ProfileValidationTests(unittest.TestCase):
    """validate_for_profile: declared channels must be finite; undeclared channels are not inspected."""

    def test_nonfinite_declared_channel_is_rejected(self) -> None:
        xy = np.column_stack((np.linspace(0.0, 2.0, 6), np.full(6, 1.0)))
        xy[3, 1] = np.nan
        status, diagnostics = _validate(Episode("nan_xy", _robot(xy_m=xy)), SNB_JERK)
        self.assertEqual(status, "invalid_input")
        self.assertEqual([(d.code, d.sample_index) for d in diagnostics], [("nonfinite_xy_m", 3)])

    def test_nonfinite_undeclared_channels_are_not_inspected(self) -> None:
        robot = _robot(yaw_rad=np.full(6, np.nan), linear_vel_mps=np.full(6, np.inf),
                       goal_xy_m=np.asarray([np.nan, 1.0]))
        self.assertEqual(_validate(Episode("unused_nan", robot), SNB_JERK), (None, []))
        # Under the endpoint policy the goal is not consumed.
        self.assertEqual(_validate(Episode("unused_goal", robot), SNB_RATIO, {"goal_policy": "endpoint"}), (None, []))

    def test_declared_but_unread_heading_must_be_finite(self) -> None:
        """Path irregularity declares yaw_rad (the native trajectory has three columns)."""

        yaw = np.zeros(6)
        yaw[0] = np.nan
        status, diagnostics = _validate(Episode("nan_yaw", _robot(yaw_rad=yaw)), SNB_IRREG, {"goal_policy": "endpoint"})
        self.assertEqual(status, "invalid_input")
        self.assertIn("nonfinite_yaw_rad", _codes(diagnostics))

    def test_explicit_goal_must_be_finite_with_shape_two(self) -> None:
        for goal in (np.asarray([2.0, 1.0, 0.0]), np.asarray([[2.0, 1.0]]), np.asarray([2.0]),
                     np.asarray([np.nan, 1.0]), None):
            with self.subTest(goal=None if goal is None else goal.tolist()):
                robot = _robot(yaw_rad=np.zeros(6), goal_xy_m=goal, goal_yaw_rad=0.0)
                for profile_id in (SNB_RATIO, SNB_IRREG):
                    status, diagnostics = _validate(Episode("goal", robot), profile_id, {"goal_policy": "explicit"})
                    self.assertEqual(status, "invalid_input", profile_id)
                    self.assertTrue(_codes(diagnostics) & {"missing_goal_xy_m", "goal_xy_m_shape"}, profile_id)
        robot = _robot(yaw_rad=np.zeros(6), goal_xy_m=np.asarray([2.0, 1.0]), goal_yaw_rad=0.0)
        self.assertEqual(_validate(Episode("goal", robot), SNB_RATIO, {"goal_policy": "explicit"}), (None, []))

    def test_person_radius_and_synchronization(self) -> None:
        robot = _robot(radius_m=0.3)
        person = AgentTrack("p", "human", robot.timestamps_ns.copy(), robot.xy_m + [0.0, 1.0], radius_m=float("nan"))
        status, diagnostics = _validate(Episode("radius", robot, (person,)), HUNAV_MIN_DIST)
        self.assertEqual(status, "invalid_input")
        self.assertIn("invalid_radius_m", _codes(diagnostics))
        shifted = AgentTrack("p", "human", robot.timestamps_ns + 1, robot.xy_m + [0.0, 1.0], radius_m=0.3)
        status, diagnostics = _validate(Episode("sync", robot, (shifted,)), HUNAV_MIN_DIST)
        self.assertEqual(status, "invalid_input")
        self.assertIn("unsynchronized_tracks", _codes(diagnostics))


class LoaderUnitsTests(unittest.TestCase):
    CSV = ("episode_id,agent_id,role,timestamp_s,x_m,y_m\n"
           "e,robot,robot,0.0,0.0,0.0\n"
           "e,robot,robot,0.1,0.1,0.0\n")

    def _load(self, metadata: object) -> Episode:
        with tempfile.TemporaryDirectory() as directory:
            tracks = Path(directory) / "tracks.csv"
            meta = Path(directory) / "episode.json"
            tracks.write_text(self.CSV, encoding="utf-8")
            meta.write_text(json.dumps(metadata), encoding="utf-8")
            return load_episode_csv(tracks, meta)

    def test_units_for_position_and_time_are_required(self) -> None:
        for metadata in ({}, {"units": {"position": "m"}}, {"units": {"time": "s"}}, {"units": "SI"}):
            with self.subTest(metadata=metadata):
                with self.assertRaises(InputError):
                    self._load(metadata)

    def test_non_contract_units_are_rejected(self) -> None:
        for units in ({"position": "cm", "time": "s"}, {"position": "m", "time": "ms"},
                      {"position": "m", "time": "s", "angle": "deg"}, {"position": "m", "time": "s", "mass": "kg"}):
            with self.subTest(units=units):
                with self.assertRaises(InputError):
                    self._load({"units": units})

    def test_contract_units_load(self) -> None:
        episode = self._load({"units": {"position": "m", "time": "s"}})
        np.testing.assert_array_equal(episode.robot.timestamps_ns, [0, 100_000_000])


if __name__ == "__main__":
    unittest.main()
