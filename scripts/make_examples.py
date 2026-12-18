#!/usr/bin/env python3
"""Write the shipped multi-agent example (core-v1 P01 opposing pass, phase 0, 10 Hz, clean).

The CSV exercises every bundled profile: positions, yaw, supplied scalar speed,
radii and the goal (clean endpoint). Values come from the package's analytic
generators; decimal timestamps are exact multiples of 0.1 s.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from socnav_metrology.experiments import scenarios  # noqa: E402


def main() -> int:
    out = ROOT / "examples" / "p01"
    out.mkdir(parents=True, exist_ok=True)
    scenario = scenarios.POSITION_SCENARIOS["P01"]
    t_ns = np.arange(81, dtype=np.int64) * 100_000_000
    t = scenarios.seconds(t_ns)
    robot_xy = scenario.robot.position(t)
    person_xy = scenario.person.position(t)
    robot_yaw = scenarios.heading(scenario.robot, t)
    person_yaw = scenarios.heading(scenario.person, t)
    speed = np.hypot(*scenario.robot.velocity(t).T)
    goal = robot_xy[-1]
    with (out / "tracks.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode_id", "agent_id", "role", "timestamp_s", "x_m", "y_m", "yaw_rad", "linear_vel_mps",
                         "radius_m", "goal_x_m", "goal_y_m", "goal_yaw_rad"])
        for index, ns in enumerate(t_ns):
            stamp = f"{ns // 1_000_000_000}.{ns % 1_000_000_000:09d}"
            writer.writerow(["p01_10hz", "robot", "robot", stamp, repr(float(robot_xy[index, 0])),
                             repr(float(robot_xy[index, 1])), repr(float(robot_yaw[index])), repr(float(speed[index])),
                             "0.3", repr(float(goal[0])), repr(float(goal[1])), repr(float(robot_yaw[-1]))])
        for index, ns in enumerate(t_ns):
            stamp = f"{ns // 1_000_000_000}.{ns % 1_000_000_000:09d}"
            writer.writerow(["p01_10hz", "person", "human", stamp, repr(float(person_xy[index, 0])),
                             repr(float(person_xy[index, 1])), repr(float(person_yaw[index])), "", "0.3", "", "", ""])
    metadata = {
        "schema_version": 1,
        "units": {"position": "m", "time": "s", "linear_speed": "m/s", "angle": "rad", "radius": "m"},
        "coordinate_frame": "analytic_cartesian",
        "source": "protocol core-v1 scenario P01 (opposing straight pass), phase 0, 10 Hz, no injected error",
        "body_reference_point": "footprint centre; circular footprints of radius 0.30 m",
        "timestamp_source": "analytic; used as Agents header stamps by the HuNav adapter",
        "preprocessing": "none",
        "synchronization": "identical robot and person timestamp arrays",
        "channel_provenance": {"timestamp_s": "analytic", "x_m": "analytic", "y_m": "analytic", "yaw_rad": "analytic",
                               "linear_vel_mps": "analytic supplied scalar channel", "radius_m": "declared",
                               "goal": "clean endpoint of the window"},
    }
    (out / "episode.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (out / "params.json").write_text(json.dumps({
        "socnavbench.path_length_ratio@2724ea85ff22:contract1": {"goal_policy": "explicit"},
        "ref.min_sampled@snm:v1": {"mode": "clearance", "clip": "none"},
    }, indent=2) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
