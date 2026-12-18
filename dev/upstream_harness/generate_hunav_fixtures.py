#!/usr/bin/env python3
"""Generate HuNavSim E0 fixtures by executing pinned upstream functions.

Dev-only. Does not import socnav_metrology. Executes, at hunav_sim commit
35c2d81fc0e8166a3d124558fd718dd03e8a914c, file
hunav_evaluator/hunav_evaluator/hunav_metrics.py:

* minimum_distance_to_people (with agent_distance, euclidean_distance)
* avg_overacceleration (edge-domain cases extending the VS1 golden file)

The reporting layer (hunav_evaluator_node.compute_metrics/store_metrics) is
inspected, not executed: it stores metric[0] as the summary CSV value and
stores metric[1] in the steps CSV only when len(metric) > 1 and the list length
equals the time-stamp count.

Usage:
  python dev/upstream_harness/generate_hunav_fixtures.py \
      --hunav-root /path/to/hunav_sim --output-dir fixtures
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness_common import (  # noqa: E402
    ROS_SUBSTITUTE_NOTE,
    encode,
    execute,
    extract_functions,
    generator_record,
    grid_ns,
    person_p01,
    rclpy_substitute,
    robot_p01,
    sha256_file,
    stamp_from_ns,
    utc_now,
)

REPOSITORY = "https://github.com/robotics-upo/hunav_sim"
COMMIT = "35c2d81fc0e8166a3d124558fd718dd03e8a914c"
METRICS = ("hunav_evaluator/hunav_evaluator/hunav_metrics.py",
           "899896e980afe818b4727ad3bee357b0d4ce489080d7db919882072045b68186")
NODE = ("hunav_evaluator/hunav_evaluator/hunav_evaluator_node.py",
        "58876edecc9e3d6fdc0c4b2ee4be3dc0ad9874d06be3d977593258255e040c45")
MSG = ("hunav_msgs/msg/Agent.msg",
       "ecdaa0f4d4c1ff9411c64322d61cf7ef0796a4e9af520db88d6e1671772a965d")
ROOT = Path(__file__).resolve().parents[2]


def load(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    namespace: dict[str, Any] = {"np": np, "math": math, "rclpy": rclpy_substitute(), "List": List, "Tuple": Tuple}
    _, records = extract_functions(
        root / METRICS[0],
        METRICS[1],
        ["euclidean_distance", "agent_distance", "minimum_distance_to_people", "avg_overacceleration"],
        namespace,
    )
    files = [
        {"path": METRICS[0], "sha256": METRICS[1], "functions": records},
        {"path": NODE[0], "sha256": _pinned_sha(root, NODE),
         "functions": [{"name": "HunavEvaluatorNode.compute_metrics/store_metrics/check_data",
                        "use": "inspected reporting layer; not executed"}]},
        {"path": MSG[0], "sha256": _pinned_sha(root, MSG),
         "functions": [{"name": "hunav_msgs/Agent", "use": "inspected: radius and linear_vel are float32; "
                        "position is geometry_msgs/Pose (float64)"}]},
    ]
    return namespace, files


def _pinned_sha(root: Path, pinned: tuple[str, str]) -> str:
    """Hash an inspected (not executed) upstream file and fail unless it equals the pin."""

    relative, expected = pinned
    actual = sha256_file(root / relative)
    if actual != expected:
        raise RuntimeError(f"source hash mismatch for {root / relative}: expected {expected}, got {actual}")
    return actual


def agent(x: float, y: float, radius: float = 0.3, linear_vel: float = 0.0) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        position=types.SimpleNamespace(position=types.SimpleNamespace(x=float(x), y=float(y))),
        radius=float(radius),
        linear_vel=float(linear_vel),
    )


def agents_msg(stamp_ns: int, people: list[types.SimpleNamespace]) -> types.SimpleNamespace:
    return types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp_from_ns(stamp_ns)), agents=people)


def case(profile: str, case_id: str, purpose: str, domain: str, layer: str, inputs: dict[str, Any],
         result: dict[str, Any]) -> dict[str, Any]:
    return {
        "fixture_id": f"{profile}__{case_id}__v1",
        "case_id": case_id,
        "purpose": purpose,
        "domain": domain,
        "layer": layer,
        "input": inputs,
        "expected": result,
    }


def distance_cases(ns: dict[str, Any]) -> list[dict[str, Any]]:
    fn = ns["minimum_distance_to_people"]
    profile = "hunav_minimum_distance_to_people"
    layer = "function:hunav_metrics.minimum_distance_to_people"
    cases = []

    def run(case_id: str, purpose: str, domain: str, timestamps: list[int], robot_xy: list[tuple[float, float]],
            robot_radius: float, people: list[dict[str, Any]], *, agents_len: int | None = None) -> None:
        """people: [{'id', 'radius', 'xy': [...] (len N) or None per frame}]"""
        n = len(robot_xy)
        robot = [agent(x, y, robot_radius) for x, y in robot_xy]
        frames = []
        for index in range(agents_len if agents_len is not None else n):
            present = [agent(*p["xy"][index], p["radius"]) for p in people if p["xy"][index] is not None]
            frames.append(agents_msg(timestamps[index], present))
        inputs = {
            "timestamps_ns": timestamps,
            "robot": {"xy_m": encode(np.asarray(robot_xy, dtype=np.float64).reshape((-1, 2))),
                      "radius_m": robot_radius},
            "people": [{"id": p["id"], "radius_m": p["radius"], "xy_m": [None if v is None else encode(list(v)) for v in p["xy"]]}
                       for p in people],
            "agents_list_length": len(frames),
            "robot_list_length": n,
        }
        cases.append(case(profile, case_id, purpose, domain, layer, inputs, execute(fn, frames, robot)))

    ts = [0, 100_000_000, 200_000_000]
    run("single_person_positive", "one person, positive clearance", "advertised", ts,
        [(0, 0), (1, 0), (2, 0)], 0.3, [{"id": "p1", "radius": 0.3, "xy": [(0, 2), (1, 1.5), (2, 1.8)]}])
    run("multiple_people_radii", "three people with different radii; minimum over people and time", "advertised", ts,
        [(0, 0), (1, 0), (2, 0)], 0.25,
        [{"id": "p1", "radius": 0.3, "xy": [(0, 2), (1, 1.5), (2, 1.8)]},
         {"id": "p2", "radius": 0.45, "xy": [(3, 0), (2.5, 0), (3.5, 0.2)]},
         {"id": "p3", "radius": 0.1, "xy": [(-1, -1), (1, -1.2), (2, -0.9)]}])
    run("touching", "clearance exactly zero at one sample", "advertised", ts, [(0, 0), (1, 0), (2, 0)], 0.25,
        [{"id": "p1", "radius": 0.25, "xy": [(0, 2), (1, 0.5), (2, 2)]}])
    run("overlap_clipped", "negative clearance clipped at zero", "advertised", ts, [(0, 0), (1, 0), (2, 0)], 0.3,
        [{"id": "p1", "radius": 0.3, "xy": [(0, 2), (1, 0.2), (2, 2)]}])
    run("coincident_centres", "identical centres", "advertised", ts, [(0, 0), (1, 0), (2, 0)], 0.3,
        [{"id": "p1", "radius": 0.3, "xy": [(0, 2), (1, 0), (2, 2)]}])
    run("zero_radii", "zero radii: clearance equals centre distance", "advertised", ts,
        [(0, 0), (1, 0), (2, 0)], 0.0, [{"id": "p1", "radius": 0.0, "xy": [(0, 2), (1, 1.5), (2, 1.8)]}])
    run("single_sample", "one synchronized sample", "advertised", [0], [(0, 0)], 0.3,
        [{"id": "p1", "radius": 0.3, "xy": [(3, 4)]}])
    # Upstream raises on empty people; the release preserves that as upstream_error, and the
    # profile lists this case as documented outside-domain behaviour (not a parity case).
    run("no_people", "empty people lists at every sample", "outside_release_domain", ts, [(0, 0), (1, 0), (2, 0)],
        0.3, [])
    run("person_absent_some_frames", "person missing from some Agents messages", "outside_release_domain", ts,
        [(0, 0), (1, 0), (2, 0)], 0.3, [{"id": "p1", "radius": 0.3, "xy": [None, (1, 1.5), None]}])
    run("agents_longer_than_robot", "extra Agents messages are ignored", "outside_release_domain",
        ts + [300_000_000], [(0, 0), (1, 0), (2, 0)], 0.3,
        [{"id": "p1", "radius": 0.3, "xy": [(0, 2), (1, 1.5), (2, 1.8), (3, 0)]}], agents_len=4)
    run("agents_shorter_than_robot", "fewer Agents messages than robot messages", "outside_release_domain",
        ts, [(0, 0), (1, 0), (2, 0)], 0.3,
        [{"id": "p1", "radius": 0.3, "xy": [(0, 2), (1, 1.5), (2, 1.8)]}], agents_len=2)
    run("nonfinite_position", "NaN person position", "outside_release_domain", ts, [(0, 0), (1, 0), (2, 0)], 0.3,
        [{"id": "p1", "radius": 0.3, "xy": [(0, 2), (float("nan"), 1.5), (2, 1.8)]}])
    r32 = float(np.float32(0.3))
    run("float32_message_radii", "radii after float32 message transport (0.3 -> float32)", "semantic_diagnostic",
        ts, [(0, 0), (1, 0), (2, 0)], r32, [{"id": "p1", "radius": r32, "xy": [(0, 0.8), (1, 0.8), (2, 0.8)]}])
    run("float64_radii_same_geometry", "float64 counterpart of float32_message_radii", "advertised", ts,
        [(0, 0), (1, 0), (2, 0)], 0.3, [{"id": "p1", "radius": 0.3, "xy": [(0, 0.8), (1, 0.8), (2, 0.8)]}])
    # Shared analytic encounters at phase zero (P01 / E3 geometries).
    for separation in (0.75, 0.80, 0.85):
        for step_ns in (400_000_000, 100_000_000, 10_000_000):
            times = grid_ns(step_ns)
            robot_xy = [robot_p01(t / 1e9) for t in times]
            person_xy = [person_p01(t / 1e9, separation) for t in times]
            run(f"p01_sep{int(round(separation * 100))}cm_h{step_ns}_phase0",
                f"opposing pass, centre separation {separation} m, phase 0", "advertised", times, robot_xy, 0.3,
                [{"id": "person", "radius": 0.3, "xy": person_xy}])
    return cases


def overacceleration_cases(ns: dict[str, Any]) -> list[dict[str, Any]]:
    fn = ns["avg_overacceleration"]
    profile = "hunav_avg_overacceleration"
    layer = "function:hunav_metrics.avg_overacceleration"
    cases = []

    def run(case_id: str, purpose: str, domain: str, timestamps: list[int], speeds: list[float]) -> None:
        robot = [agent(0.0, 0.0, 0.3, v) for v in speeds]
        inputs = {"timestamps_ns": timestamps, "linear_vel_mps": encode(np.asarray(speeds, dtype=np.float64)),
                  "timestamp_channel": "agents.header.stamp"}
        try:
            frames = [agents_msg(t, []) for t in timestamps]
        except AssertionError as exc:  # message construction itself fails (int32 range)
            cases.append(case(profile, case_id, purpose, domain, layer, inputs,
                              {"kind": "exception", "type": "AssertionError", "message": str(exc),
                               "raised_in": "builtin_interfaces.msg.Time", "warnings": []}))
            return
        cases.append(case(profile, case_id, purpose, domain, layer, inputs, execute(fn, frames, robot)))

    run("minimum_n2", "two samples (minimum supported length)", "advertised", [0, 100_000_000], [1.0, 1.1])
    run("n1", "one sample", "outside_release_domain", [0], [1.0])
    run("n0", "zero samples", "outside_release_domain", [], [])
    run("unequal_steps", "irregular positive steps", "advertised",
        [0, 100_000_000, 250_000_000, 300_000_000, 700_000_000], [1.0, 1.2, 1.1, 1.15, 0.9])
    run("step_at_least_one_second", "steps >= 1 s exercise the sec/nanosec Duration split", "advertised",
        [0, 1_100_000_000, 3_300_000_001, 3_700_000_000], [0.5, 1.7, 0.2, 0.25])
    epoch = 1_727_222_400_123_456_789
    run("absolute_epoch_stamps", "large absolute stamps with nanosecond detail", "advertised",
        [epoch, epoch + 50_000_001, epoch + 99_999_999, epoch + 150_000_000], [2.0, 2.05, 1.95, 2.0])
    run("negative_speeds", "reverse motion: negative supplied speeds preserved", "advertised",
        [0, 200_000_000, 400_000_000, 600_000_000], [-0.5, -0.7, -0.4, 0.3])
    run("duplicate_timestamp", "zero step appends 0.0 and skips the sum", "outside_release_domain",
        [0, 100_000_000, 100_000_000, 200_000_000], [1.0, 1.1, 1.2, 1.3])
    run("decreasing_timestamp", "negative step", "outside_release_domain",
        [0, 200_000_000, 100_000_000, 300_000_000], [1.0, 1.1, 1.2, 1.3])
    run("negative_absolute_stamp", "stamp before epoch", "outside_release_domain",
        [-100_000_000, 0, 100_000_000], [1.0, 1.1, 1.2])
    run("stamp_beyond_int32_seconds", "stamp seconds beyond builtin_interfaces int32", "outside_release_domain",
        [2**31 * 1_000_000_000, 2**31 * 1_000_000_000 + 100_000_000], [1.0, 1.1])
    run("nonfinite_speed", "NaN supplied speed", "outside_release_domain", [0, 100_000_000, 200_000_000],
        [1.0, float("nan"), 1.2])
    speeds32 = [float(np.float32(1.0 + k * 0.01)) for k in range(11)]
    run("float32_message_speeds_100hz", "speeds after float32 message transport", "semantic_diagnostic",
        [k * 10_000_000 for k in range(11)], speeds32)
    run("float64_speeds_100hz", "float64 counterpart of float32_message_speeds_100hz", "advertised",
        [k * 10_000_000 for k in range(11)], [1.0 + k * 0.01 for k in range(11)])
    # Shared E1-V motions at phase zero.
    motions = {
        "v01": lambda t: 0.8 + 0.1 * t,
        "v02": lambda t: 0.8 + 0.01 * t * t,
        "v03": lambda t: 0.8,
    }
    for name, speed in motions.items():
        for step_ns in (400_000_000, 10_000_000):
            times = grid_ns(step_ns)
            run(f"{name}_h{step_ns}_phase0", f"{name.upper()} supplied scalar speed over 8 s, phase 0", "advertised",
                times, [speed(t / 1e9) for t in times])
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hunav-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ns, files = load(args.hunav_root)
    generator = generator_record(Path(__file__), ROOT)
    outputs = {
        ("hunav_minimum_distance_to_people", "golden.json"): distance_cases(ns),
        ("hunav_avg_overacceleration", "edge_domain.json"): overacceleration_cases(ns),
    }
    for (slug, name), cases in outputs.items():
        document = {
            "schema_version": 1,
            "generated_at_utc": utc_now(),
            "generator": generator,
            "upstream": {
                "repository": REPOSITORY,
                "commit": COMMIT,
                "files": files,
                "execution_scope": "AST-extracted pinned functions with ROS message/time substitutes",
                "substitutes": ROS_SUBSTITUTE_NOTE,
            },
            "cases": cases,
        }
        path = args.output_dir / slug / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{path}: {len(cases)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
