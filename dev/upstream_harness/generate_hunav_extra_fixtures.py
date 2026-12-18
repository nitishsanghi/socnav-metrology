#!/usr/bin/env python3
"""Generate golden fixtures for additional HuNavSim scores by executing pinned upstream code.

Dev-only. Does not import the release metric implementation; the only release
modules imported are socnav_metrology.experiments.scenarios/verdicts (analytic
input geometry, cross-checked in harness_extra.check_geometry).

Executes, at hunav_sim commit 35c2d81fc0e8166a3d124558fd718dd03e8a914c, file
hunav_evaluator/hunav_evaluator/hunav_metrics.py (SHA-256 checked, AST-extracted):

* SpaceType, indicator_function_space, euclidean_distance, agent_distance,
  space_intrusions and the wrappers intimate_/personal_/social_space_intrusions
* collisions and the wrappers robot_on_person_collision / person_on_robot_collision
* robot_path_length, cumulative_heading_changes, avg_acceleration

and, for cumulative_heading_changes, the ROS ``angles`` Python module that
hunav_metrics imports (``from angles import normalize_angle,
shortest_angular_distance``): normalize_angle_positive, normalize_angle and
shortest_angular_distance are AST-extracted from the installed ROS 2 angles
package (hash-checked; see ANGLES below and EXTRA_NOTES.md).

Usage:
  /usr/bin/python3 dev/upstream_harness/generate_hunav_extra_fixtures.py \
      --hunav-root ../upstream/hunav_sim --output-dir fixtures
"""

from __future__ import annotations

import argparse
import math
import sys
import types
from enum import Enum
from pathlib import Path
from typing import Any, Callable, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from harness_common import (  # noqa: E402
    ROS_SUBSTITUTE_NOTE,
    encode,
    execute,
    generator_record,
    grid_ns,
    rclpy_substitute,
    sha256_file,
    stamp_from_ns,
)
from harness_extra import (  # noqa: E402
    RATES,
    ROOT,
    case,
    check_geometry,
    encounter,
    extract_definitions,
    gap_label,
    motion_samples,
    pinned_sha,
    release_modules_imported,
    sc,
    seconds,
    write_document,
)

REPOSITORY = "https://github.com/robotics-upo/hunav_sim"
COMMIT = "35c2d81fc0e8166a3d124558fd718dd03e8a914c"
METRICS = ("hunav_evaluator/hunav_evaluator/hunav_metrics.py",
           "899896e980afe818b4727ad3bee357b0d4ce489080d7db919882072045b68186")
NODE = ("hunav_evaluator/hunav_evaluator/hunav_evaluator_node.py",
        "58876edecc9e3d6fdc0c4b2ee4be3dc0ad9874d06be3d977593258255e040c45")
MSG = ("hunav_msgs/msg/Agent.msg", "ecdaa0f4d4c1ff9411c64322d61cf7ef0796a4e9af520db88d6e1671772a965d")
# ROS angles Python module (ros/angles, BSD-3-Clause). Installed ROS 2 Jazzy package 1.16.1; HuNav at this
# commit targets ROS 2 Humble (angles 1.15.x). See EXTRA_NOTES.md for the (unverified) version equivalence.
ANGLES_DEFAULT = Path("/opt/ros/jazzy/lib/python3.12/site-packages/angles/__init__.py")
ANGLES_SHA = "67cfe4bef41185c93046d3796c70e6e432b879c05e208756ca1a8aebcc0e6bab"

PROXIMITY = {
    "hunav_intimate_space_intrusions": "intimate_space_intrusions",
    "hunav_personal_space_intrusions": "personal_space_intrusions",
    "hunav_social_space_intrusions": "social_space_intrusions",
    "hunav_robot_on_person_collision": "robot_on_person_collision",
    "hunav_person_on_robot_collision": "person_on_robot_collision",
}
KINEMATIC = {
    "hunav_robot_path_length": "robot_path_length",
    "hunav_cumulative_heading_changes": "cumulative_heading_changes",
    "hunav_avg_acceleration": "avg_acceleration",
}
RADIUS = sc.RADIUS_M

SUBSTITUTES = (
    ROS_SUBSTITUTE_NOTE + " Agent namespaces carry position.position.x/y, radius, yaw and linear_vel as Python "
    "floats (float64 supplied values; hunav_msgs/Agent declares radius, yaw and linear_vel float32 - see the "
    "float32 semantic diagnostics). angles.normalize_angle_positive/normalize_angle/shortest_angular_distance are "
    "executed from the hash-checked ROS 2 angles Python module (not substituted)."
)


# ---------------------------------------------------------------------------
# Upstream loading
# ---------------------------------------------------------------------------

def load(root: Path, angles_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    angles_ns: dict[str, Any] = {"pi": math.pi, "fmod": math.fmod, "fabs": math.fabs}
    angles_records = extract_definitions(angles_path, ANGLES_SHA,
                                         ["normalize_angle_positive", "normalize_angle", "shortest_angular_distance"],
                                         angles_ns)
    namespace: dict[str, Any] = {
        "np": np, "math": math, "rclpy": rclpy_substitute(), "List": List, "Tuple": Tuple, "Enum": Enum,
        "normalize_angle": angles_ns["normalize_angle"],
        "shortest_angular_distance": angles_ns["shortest_angular_distance"],
    }
    names = ["SpaceType", "indicator_function_space", "euclidean_distance", "agent_distance", "space_intrusions",
             "intimate_space_intrusions", "personal_space_intrusions", "social_space_intrusions", "collisions",
             "robot_on_person_collision", "person_on_robot_collision", "robot_path_length",
             "cumulative_heading_changes", "avg_acceleration"]
    records = extract_definitions(root / METRICS[0], METRICS[1], names, namespace)
    package_xml = angles_path.parents[4] / "share" / "angles" / "package.xml"
    files = [
        {"path": METRICS[0], "sha256": METRICS[1], "functions": records},
        {"path": NODE[0], "sha256": pinned_sha(root, *NODE),
         "functions": [{"name": "HunavEvaluatorNode.compute_metrics/store_metrics/check_data",
                        "use": "inspected reporting layer; not executed: metric[0] -> summary CSV, metric[1] -> steps "
                               "CSV only when its length equals the time-stamp count; lists truncated to common length"},
                       {"name": "hunav_metrics.metrics dispatch dict (lines 1321-1397)",
                        "use": "inspected: 'path_length' -> robot_path_length; other keys equal function names"}]},
        {"path": MSG[0], "sha256": pinned_sha(root, *MSG),
         "functions": [{"name": "hunav_msgs/Agent", "use": "inspected: yaw, radius, linear_vel are float32; position "
                        "is geometry_msgs/Pose (float64)"}]},
        {"path": "ros2/angles angles/__init__.py (installed ROS 2 Jazzy 1.16.1, " + str(angles_path) + ")",
         "sha256": ANGLES_SHA, "functions": angles_records,
         "package_xml_sha256": sha256_file(package_xml) if package_xml.is_file() else None,
         "use": "imported by hunav_metrics (from angles import normalize_angle, shortest_angular_distance); executed"},
    ]
    return namespace, files


# ---------------------------------------------------------------------------
# ROS message stand-ins
# ---------------------------------------------------------------------------

def agent(x: float, y: float, radius: float, yaw: float, linear_vel: float) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        position=types.SimpleNamespace(position=types.SimpleNamespace(x=float(x), y=float(y))),
        radius=float(radius), yaw=float(yaw), linear_vel=float(linear_vel),
    )


def agents_msg(stamp_ns: int, people: list[types.SimpleNamespace]) -> types.SimpleNamespace:
    return types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp_from_ns(stamp_ns)), agents=people)


def f32(value: float) -> float:
    return float(np.float32(value))


def rows(array: np.ndarray | list, width: int | None = None) -> list[Any]:
    array = np.asarray(array, dtype=np.float64)
    return encode(array.reshape((-1, width)) if width else array.reshape(-1))


# ---------------------------------------------------------------------------
# Proximity cases (shared by the three intrusion and two collision profiles)
# ---------------------------------------------------------------------------

class Book:
    def __init__(self, ns: dict[str, Any]):
        self.ns = ns
        self.cases: dict[str, list[dict[str, Any]]] = {slug: [] for slug in (*PROXIMITY, *KINEMATIC)}


def track(xy: np.ndarray, yaw: np.ndarray, speed: np.ndarray, radius: float, *, ident: str | None = None,
          present: list[bool] | None = None) -> dict[str, Any]:
    n = len(xy)
    present = present or [True] * n
    record = {
        "radius_m": float(radius),
        "xy": [tuple(map(float, xy[k])) if present[k] else None for k in range(n)],
        "yaw": [float(yaw[k]) if present[k] else None for k in range(n)],
        "speed": [float(speed[k]) if present[k] else None for k in range(n)],
    }
    if ident is not None:
        record["id"] = ident
    return record


def from_motion(motion: sc.Motion, times: list[int], radius: float = RADIUS, ident: str | None = None) -> dict[str, Any]:
    s = motion_samples(motion, times)
    return track(s["xy"], s["yaw"], s["speed"], radius, ident=ident)


def proximity(book: Book, case_id: str, purpose: str, domain: str, times: list[int], robot: dict[str, Any],
              people: list[dict[str, Any]], *, agents_len: int | None = None, geometry: dict[str, Any] | None = None,
              message_dtype: str = "float64") -> None:
    n = len(robot["xy"])
    robot_msgs = [agent(*robot["xy"][k], robot["radius_m"], robot["yaw"][k], robot["speed"][k]) for k in range(n)]
    frames = []
    for index in range(agents_len if agents_len is not None else n):
        present = [agent(*p["xy"][index], p["radius_m"], p["yaw"][index], p["speed"][index])
                   for p in people if p["xy"][index] is not None]
        frames.append(agents_msg(times[index], present))
    inputs = {
        "timestamps_ns": list(times),
        "robot": {"xy_m": rows(robot["xy"], 2) if n else [], "yaw_rad": rows(robot["yaw"]),
                  "linear_vel_mps": rows(robot["speed"]), "radius_m": robot["radius_m"]},
        "people": [{"id": p["id"], "radius_m": p["radius_m"],
                    "xy_m": [None if v is None else encode(list(v)) for v in p["xy"]],
                    "yaw_rad": [None if v is None else encode(v) for v in p["yaw"]],
                    "linear_vel_mps": [None if v is None else encode(v) for v in p["speed"]]} for p in people],
        "agents_list_length": len(frames),
        "robot_list_length": n,
        "message_field_dtype": message_dtype,
        "timestamp_channel": "agents.header.stamp (not read by these functions)",
    }
    if geometry:
        inputs["geometry"] = geometry
    for slug, function in PROXIMITY.items():
        book.cases[slug].append(case(slug, case_id, purpose, domain, f"function:hunav_metrics.{function}", inputs,
                                     execute(book.ns[function], frames, robot_msgs)))


def single(xy: tuple[float, float], yaw: float, speed: float, radius: float = RADIUS, ident: str | None = None
           ) -> dict[str, Any]:
    return track(np.asarray([xy], dtype=np.float64), np.asarray([yaw]), np.asarray([speed]), radius, ident=ident)


def contact_angles(robot_xy, robot_yaw, person_xy, person_yaw) -> tuple[float, float]:
    """Input-design check only (never an expected value): the two angles the attribution rule compares."""

    rx, ry = robot_xy
    ax, ay = person_xy
    alpha = math.atan2(-(rx - ax) * math.sin(person_yaw) + (ry - ay) * math.cos(person_yaw),
                       (rx - ax) * math.cos(person_yaw) + (ry - ay) * math.sin(person_yaw))
    alpha2 = math.atan2((ax - rx) * math.cos(robot_yaw) + (ay - ry) * math.sin(robot_yaw),
                        -(ax - rx) * math.sin(robot_yaw) + (ay - ry) * math.cos(robot_yaw))
    return abs(alpha), abs(alpha2)


def proximity_cases(book: Book) -> None:
    # Analytic encounters P01-P05 at 2.5, 10 and 100 Hz, phase 0.
    for sid, scenario in sc.POSITION_SCENARIOS.items():
        for step, label in RATES:
            times = grid_ns(step)
            proximity(book, f"{sid.lower()}_{label}_phase0",
                      f"{sid} {scenario.description} (analytic min edge gap 0.20 m), {label}, phase 0", "advertised",
                      times, from_motion(scenario.robot, times), [from_motion(scenario.person, times, ident="person")],
                      geometry={"scenario": sid, "min_edge_gap_m": 0.2, "radius_m": RADIUS})

    # Opposing (P01/E4) geometry with true minimum edge gaps straddling 0, 0.02, 0.45, 1.2 and 3.6 m (10 Hz; the
    # closest instant t=4 s is on the grid). Gaps on the E4 grid equal verdicts.verdict_scenario bitwise.
    times = grid_ns(100_000_000)
    for gap in (-0.05, 0.0, 0.01, 0.02, 0.03, 0.40, 0.45, 0.50, 1.15, 1.20, 1.25, 3.55, 3.60, 3.65):
        robot, person, c, closest = encounter("opposing", gap)
        proximity(book, f"opposing_{gap_label(gap)}_10hz",
                  f"opposing pass, true minimum edge gap {gap:+.2f} m at t={closest} s (on grid), 10 Hz", "advertised",
                  times, from_motion(robot, times), [from_motion(person, times, ident="person")],
                  geometry={"kind": "opposing", "gap_m": gap, "centre_offset_m": c, "closest_time_s": closest})

    # The other E4 encounter kinds at contact (gap 0) and slight overlap (gap -0.05), 10 Hz.
    for kind in ("crossing", "overtaking", "stop", "curved"):
        for gap in (0.0, -0.05):
            robot, person, c, closest = encounter(kind, gap)
            proximity(book, f"{kind}_{gap_label(gap)}_10hz", f"{kind} encounter, true minimum edge gap {gap:+.2f} m, "
                      "10 Hz", "advertised", times, from_motion(robot, times),
                      [from_motion(person, times, ident="person")],
                      geometry={"kind": kind, "gap_m": gap, "centre_offset_m": c, "closest_time_s": closest})
    # Rate dependence of collision counts: overtaking (unequal speeds) overlap at 2.5 and 100 Hz.
    for step, label in (RATES[0], RATES[2]):
        robot, person, c, closest = encounter("overtaking", -0.05)
        rate_times = grid_ns(step)
        proximity(book, f"overtaking_gm005cm_{label}", f"overtaking overlap -0.05 m at {label}: per-sample counting",
                  "advertised", rate_times, from_motion(robot, rate_times),
                  [from_motion(person, rate_times, ident="person")],
                  geometry={"kind": "overtaking", "gap_m": -0.05, "centre_offset_m": c, "closest_time_s": closest})

    # Stationary robot, person passing (opposing person path) with gap 0.20 and -0.05.
    for gap in (0.20, -0.05):
        _, person, c, _ = encounter("opposing", gap)
        proximity(book, f"stationary_robot_{gap_label(gap)}_10hz",
                  f"stationary robot at (4.8, 2.0), person passes with minimum edge gap {gap:+.2f} m", "advertised",
                  times, from_motion(sc.linear(4.8, 2.0, 0.0, 0.0), times), [from_motion(person, times, ident="person")],
                  geometry={"robot": "stationary (4.8, 2.0), yaw 0, speed 0", "gap_m": gap})

    # Multiple people with different radii; two in contact at the same samples.
    proximity(book, "multiple_people_10hz", "P01 robot with three people: overtaking overlap (r 0.30, gap -0.05), static "
              "(r 0.25, gap 0.00 at t=4) and opposing (r 0.40, gap 0.20)", "advertised", times,
              from_motion(sc.ROBOT_P01, times),
              [from_motion(sc.linear(1.6, 2.55, 0.8, 0.0), times, 0.30, "overtaking_overlap"),
               from_motion(sc.linear(4.8, 1.45, 0.0, 0.0), times, 0.25, "static_touching"),
               from_motion(sc.linear(9.6, 2.9, -1.2, 0.0), times, 0.40, "opposing_gap20")])

    one = [4_000_000_000]
    proximity(book, "single_sample", "one synchronized sample (P01 at t=4 s, gap 0.20 m)", "advertised", one,
              from_motion(sc.ROBOT_P01, one), [from_motion(sc.POSITION_SCENARIOS["P01"].person, one, ident="person")])
    proximity(book, "no_people_10hz", "empty Agents lists at every sample (P01 robot)", "advertised", times,
              from_motion(sc.ROBOT_P01, times), [])

    # Exact band and collision-threshold edges: zero radii, axis-aligned centre offsets whose computed edge
    # distance equals the offset exactly (checked below), plus the previous double of each edge.
    offsets = [0.0, math.nextafter(0.02, 0.0), 0.02, math.nextafter(0.45, 0.0), 0.45, math.nextafter(1.2, 0.0), 1.2,
               math.nextafter(3.6, 0.0), 3.6, 4.0]
    for d in offsets:
        if math.sqrt((0.0 - d) ** 2 + (0.0 - 0.0) ** 2) - 0.0 - 0.0 != d:
            raise RuntimeError(f"edge offset {d!r} is not exactly representable as a computed distance")
    n = len(offsets)
    edge_times = [k * 100_000_000 for k in range(n)]
    proximity(book, "band_edges_exact", "zero radii, robot stationary at origin (speed 0), person at exact edge "
              "distances [0, prev(0.02), 0.02, prev(0.45), 0.45, prev(1.2), 1.2, prev(3.6), 3.6, 4.0] facing the robot "
              "(yaw pi, speed 0.5)", "advertised", edge_times,
              track(np.zeros((n, 2)), np.zeros(n), np.zeros(n), 0.0),
              [track(np.column_stack((offsets, np.zeros(n))), np.full(n, math.pi), np.full(n, 0.5), 0.0, ident="person")],
              geometry={"edge_distances_m": offsets})

    # Collision attribution rule, one contact sample each (radii 0.30, centre distance 0.59 -> edge -0.01 m).
    units = [
        ("contact_head_on_robot_faster", "head-on contact, robot faster", (0, 0), 0.0, 1.0, (0.59, 0), math.pi, 0.5),
        ("contact_head_on_equal_speeds", "head-on contact, equal speeds", (0, 0), 0.0, 1.0, (0.59, 0), math.pi, 1.0),
        ("contact_rear_person_faster", "person runs into the robot from behind", (0, 0), 0.0, 0.5, (-0.59, 0), 0.0, 1.0),
        ("contact_left_side_person_faster", "person hits the robot's left side", (0, 0), 0.0, 0.5, (0, 0.59),
         -math.pi / 2, 1.0),
        ("contact_right_side_person_faster", "person hits the robot's right side", (0, 0), 0.0, 0.5, (0, -0.59),
         math.pi / 2, 1.0),
        ("contact_equal_angles_equal_speeds", "robot (yaw pi/2) drives into the right side of a person (yaw 0); "
         "|alpha| == |alpha2| exactly; equal speeds", (0, 0), math.pi / 2, 1.0, (0, 0.59), 0.0, 1.0),
        ("contact_equal_angles_unequal_speeds", "as contact_equal_angles_equal_speeds with unequal speeds", (0, 0),
         math.pi / 2, 1.0, (0, 0.59), 0.0, 0.5),
        ("coincident_equal_speeds", "coincident centres, equal speeds", (1, 1), 0.3, 0.7, (1, 1), 2.0, 0.7),
        ("coincident_unequal_speeds", "coincident centres, unequal speeds", (1, 1), 0.3, 0.7, (1, 1), 2.0, 0.2),
        ("contact_reverse_robot_speed_signed", "head-on geometry, robot linear_vel -0.5 (reversing), person +0.5: "
         "signed speeds compared", (0, 0), 0.0, -0.5, (0.59, 0), math.pi, 0.5),
    ]
    for case_id, purpose, rxy, ryaw, rv, pxy, pyaw, pv in units:
        a, a2 = contact_angles(rxy, ryaw, pxy, pyaw)
        if "equal_angles" in case_id or "coincident" in case_id:
            if a != a2:
                raise RuntimeError(f"{case_id}: angles are not exactly equal ({a!r}, {a2!r})")
        elif a == a2:
            raise RuntimeError(f"{case_id}: angles unexpectedly equal")
        proximity(book, case_id, purpose, "advertised", [0], single(rxy, ryaw, rv), [single(pxy, pyaw, pv, ident="person")],
                  geometry={"design_abs_alpha": a, "design_abs_alpha2": a2})
    proximity(book, "three_people_contact_same_sample", "sample 0: head-on (robot faster), right-side and left-side "
              "contacts at once; sample 1: all far", "advertised", [0, 100_000_000],
              track(np.zeros((2, 2)), np.zeros(2), np.full(2, 1.0), RADIUS),
              [track(np.asarray([[0.59, 0.0], [5.0, 0.0]]), np.full(2, math.pi), np.full(2, 0.5), RADIUS, ident="ahead"),
               track(np.asarray([[0.0, -0.59], [0.0, -5.0]]), np.full(2, math.pi / 2), np.full(2, 1.5), RADIUS,
                     ident="right"),
               track(np.asarray([[0.0, 0.59], [0.0, 5.0]]), np.full(2, -math.pi / 2), np.full(2, 1.5), RADIUS,
                     ident="left")])

    # Outside the release domain (documented upstream behaviour).
    ts = [0, 100_000_000, 200_000_000]
    base_robot = track(np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), np.zeros(3), np.full(3, 1.0), RADIUS)
    person3 = np.asarray([[0.5, 0.2], [1.3, 0.3], [2.5, 0.2]])
    proximity(book, "person_absent_some_frames", "person missing from the first and last Agents messages",
              "outside_release_domain", ts, base_robot,
              [track(person3, np.full(3, math.pi), np.full(3, 0.5), RADIUS, ident="person",
                     present=[False, True, False])])
    proximity(book, "agents_longer_than_robot", "four Agents messages, three robot messages (extra ignored)",
              "outside_release_domain", ts + [300_000_000], base_robot,
              [track(np.vstack((person3, [[9.0, 9.0]])), np.full(4, math.pi), np.full(4, 0.5), RADIUS, ident="person")],
              agents_len=4)
    proximity(book, "agents_shorter_than_robot", "two Agents messages, three robot messages", "outside_release_domain",
              ts, base_robot, [track(person3, np.full(3, math.pi), np.full(3, 0.5), RADIUS, ident="person")],
              agents_len=2)
    nan_xy = person3.copy()
    nan_xy[1, 0] = float("nan")
    proximity(book, "nonfinite_position", "NaN person x at sample 1", "outside_release_domain", ts, base_robot,
              [track(nan_xy, np.full(3, math.pi), np.full(3, 0.5), RADIUS, ident="person")])
    nan_yaw = np.full(3, math.pi)
    nan_yaw[1] = float("nan")
    proximity(book, "nonfinite_yaw", "NaN person yaw at a contact sample", "outside_release_domain", ts, base_robot,
              [track(np.asarray([[5.0, 5.0], [1.59, 0.0], [5.0, 5.0]]), nan_yaw, np.full(3, 0.5), RADIUS, ident="person")])
    proximity(book, "empty_n0", "zero samples", "outside_release_domain", [], track(np.zeros((0, 2)), np.zeros(0),
              np.zeros(0), RADIUS), [])

    # Semantic diagnostic: float32 message transport of radius, yaw and linear_vel at the 3.6 m social-band edge.
    robot, person, c, closest = encounter("opposing", 3.60)
    r = motion_samples(robot, times)
    p = motion_samples(person, times)
    to32 = np.vectorize(f32)
    proximity(book, "float32_message_fields_opposing_g360cm_10hz", "opposing_g360cm_10hz with radius, yaw and "
              "linear_vel rounded to float32 (hunav_msgs/Agent transport)", "semantic_diagnostic", times,
              track(r["xy"], to32(r["yaw"]), to32(r["speed"]), f32(RADIUS)),
              [track(p["xy"], to32(p["yaw"]), to32(p["speed"]), f32(RADIUS), ident="person")],
              geometry={"kind": "opposing", "gap_m": 3.60, "compare_to": "opposing_g360cm_10hz"}, message_dtype="float32")


# ---------------------------------------------------------------------------
# Kinematic cases (robot only)
# ---------------------------------------------------------------------------

def kinematic(book: Book, slugs: tuple[str, ...], case_id: str, purpose: str, domain: str | dict[str, str],
              times: list[int], xy: np.ndarray, yaw: np.ndarray, speed: np.ndarray, *, message_dtype: str = "float64",
              extra: dict[str, Any] | None = None) -> None:
    xy = np.asarray(xy, dtype=np.float64).reshape((-1, 2))
    n = len(xy)
    robot_msgs = [agent(xy[k, 0], xy[k, 1], RADIUS, yaw[k], speed[k]) for k in range(n)]
    inputs = {
        "timestamps_ns": list(times),
        "robot": {"xy_m": rows(xy, 2) if n else [], "yaw_rad": rows(yaw), "linear_vel_mps": rows(speed),
                  "radius_m": RADIUS},
        "timestamp_channel": "agents.header.stamp",
        "message_field_dtype": message_dtype,
    }
    if extra:
        inputs.update(extra)
    try:
        frames = [agents_msg(t, []) for t in times]
        failure = None
    except AssertionError as exc:  # message construction itself fails (int32 range)
        frames = None
        failure = {"kind": "exception", "type": "AssertionError", "message": str(exc),
                   "raised_in": "builtin_interfaces.msg.Time", "warnings": []}
    for slug in slugs:
        label = domain if isinstance(domain, str) else domain.get(slug, domain["default"])
        result = failure if frames is None else execute(book.ns[KINEMATIC[slug]], frames, robot_msgs)
        book.cases[slug].append(case(slug, case_id, purpose, label, f"function:hunav_metrics.{KINEMATIC[slug]}",
                                     inputs, result))


def kinematic_cases(book: Book) -> None:
    all_three = tuple(KINEMATIC)
    single_domain = {"default": "advertised", "hunav_avg_acceleration": "outside_release_domain"}
    for sid, scenario in sc.POSITION_SCENARIOS.items():
        for step, label in RATES:
            times = grid_ns(step)
            s = motion_samples(scenario.robot, times)
            kinematic(book, all_three, f"{sid.lower()}_{label}_phase0", f"{sid} robot motion, {label}, phase 0; "
                      "yaw = analytic heading, linear_vel = analytic speed", "advertised", times, s["xy"], s["yaw"],
                      s["speed"], extra={"motion": f"{sid} robot"})
    for vid in ("V01", "V02"):
        scenario = sc.SPEED_SCENARIOS[vid]
        for step, label in (RATES[0], RATES[2]):
            times = grid_ns(step)
            s = motion_samples(scenario.robot, times)
            supplied = np.asarray(scenario.supplied_speed(seconds(times)), dtype=np.float64)
            kinematic(book, all_three, f"{vid.lower()}_{label}_phase0", f"{vid} {scenario.description}: supplied "
                      f"scalar speed, {label}", "advertised", times, s["xy"], s["yaw"], supplied,
                      extra={"motion": f"{vid} robot; linear_vel = supplied speed"})
    times10 = [k * 100_000_000 for k in range(10)]
    kinematic(book, all_three, "stationary_n10", "stationary robot (3, 4), yaw 0.5, speed 0", "advertised", times10,
              np.tile([3.0, 4.0], (10, 1)), np.full(10, 0.5), np.zeros(10))
    kinematic(book, all_three, "single_sample", "one sample", single_domain, [0], np.asarray([[1.0, 2.0]]),
              np.asarray([0.3]), np.asarray([0.8]))
    kinematic(book, all_three, "empty_n0", "zero samples", "outside_release_domain", [], np.zeros((0, 2)), np.zeros(0),
              np.zeros(0))

    # robot_path_length specific
    pl = ("hunav_robot_path_length",)
    kinematic(book, pl, "detour_3pt", "(1,1)->(2,2)->(3,1): 2*sqrt(2)", "advertised", [0, 100_000_000, 200_000_000],
              np.asarray([[1.0, 1.0], [2.0, 2.0], [3.0, 1.0]]), np.zeros(3), np.full(3, 1.0))
    times = grid_ns(100_000_000)
    s = motion_samples(sc.ARC, times)
    kinematic(book, pl, "p05_10hz_translated", "P05 robot path translated by (+100, -50) m", "advertised", times,
              s["xy"] + np.asarray([100.0, -50.0]), s["yaw"], s["speed"])
    far = np.column_stack((1.0e6 + np.linspace(0.0, 2.0, 11), np.zeros(11)))
    kinematic(book, pl, "straight_11pt_far_origin_x1e6", "straight 2 m path at x = 1e6 m (float64 cancellation)",
              "advertised", [k * 100_000_000 for k in range(11)], far, np.zeros(11), np.full(11, 1.0))
    nan_xy = np.asarray([[0.0, 0.0], [float("nan"), 0.0], [2.0, 0.0]])
    kinematic(book, pl, "nonfinite_position", "NaN position", "outside_release_domain", [0, 100_000_000, 200_000_000],
              nan_xy, np.zeros(3), np.full(3, 1.0))

    # cumulative_heading_changes specific
    chc = ("hunav_cumulative_heading_changes",)
    times9 = [k * 100_000_000 for k in range(9)]
    kinematic(book, chc, "rotate_in_place", "fixed position, yaw 0 -> 2.4 rad in 0.3 rad steps", "advertised", times9,
              np.tile([1.0, 1.0], (9, 1)), np.arange(9) * 0.3, np.zeros(9))
    wrap = np.asarray([3.0, -3.0, 3.1, -3.1, 3.14, -3.14, 0.1, -0.1])
    kinematic(book, chc, "heading_wrap_pm_pi", "yaw alternating across +-pi", "advertised",
              [k * 100_000_000 for k in range(8)], np.tile([0.0, 0.0], (8, 1)), wrap, np.zeros(8))
    half = np.asarray([0.0, math.pi, 0.0, -math.pi, math.pi, -math.pi, 0.0])
    kinematic(book, chc, "heading_half_turns", "exact +-pi steps and a pi -> -pi (2 pi) step", "advertised",
              [k * 100_000_000 for k in range(7)], np.tile([0.0, 0.0], (7, 1)), half, np.zeros(7))
    unwrapped = np.asarray([0.0, 2.0, 4.0, 6.0, 8.0, 12.0, -1.0, 7.0])
    kinematic(book, chc, "unwrapped_yaw_beyond_2pi", "continuous (unwrapped) yaw values beyond 2 pi, steps up to 13 rad",
              "advertised", [k * 100_000_000 for k in range(8)], np.tile([0.0, 0.0], (8, 1)), unwrapped, np.zeros(8))
    nan_yaw = np.asarray([0.0, 0.5, float("nan"), 1.0])
    kinematic(book, chc, "nonfinite_yaw", "NaN yaw", "outside_release_domain", [k * 100_000_000 for k in range(4)],
              np.zeros((4, 2)), nan_yaw, np.zeros(4))
    times = grid_ns(10_000_000)
    s = motion_samples(sc.ARC, times)
    kinematic(book, chc, "float32_message_yaw_p05_100hz", "P05 heading rounded to float32 (Agent.yaw transport); "
              "float64 counterpart p05_100hz_phase0", "semantic_diagnostic", times, s["xy"],
              np.vectorize(f32)(s["yaw"]), s["speed"], message_dtype="float32")

    # avg_acceleration specific
    acc = ("hunav_avg_acceleration",)
    zeros = lambda n: np.zeros((n, 2))  # noqa: E731
    kinematic(book, acc, "unequal_steps", "irregular positive steps", "advertised",
              [0, 100_000_000, 250_000_000, 300_000_000, 700_000_000], zeros(5), np.zeros(5),
              np.asarray([1.0, 1.2, 1.1, 1.15, 0.9]))
    kinematic(book, acc, "step_at_least_one_second", "steps >= 1 s (Duration.nanoseconds / 1e9 path)", "advertised",
              [0, 1_100_000_000, 3_300_000_001, 3_700_000_000], zeros(4), np.zeros(4), np.asarray([0.5, 1.7, 0.2, 0.25]))
    epoch = 1_727_222_400_123_456_789
    kinematic(book, acc, "absolute_epoch_stamps", "large absolute stamps with nanosecond detail", "advertised",
              [epoch, epoch + 50_000_001, epoch + 99_999_999, epoch + 150_000_000], zeros(4), np.zeros(4),
              np.asarray([2.0, 2.05, 1.95, 2.0]))
    kinematic(book, acc, "negative_speeds", "reverse motion: signed supplied speeds", "advertised",
              [0, 200_000_000, 400_000_000, 600_000_000], zeros(4), np.zeros(4), np.asarray([-0.5, -0.7, -0.4, 0.3]))
    kinematic(book, acc, "step_1000095866ns", "step whose nanoseconds/1e9 differs by one ulp from avg_overacceleration's "
              "sec + nanosec/1e9", "advertised", [0, 1_000_095_866, 2_000_191_732], zeros(3), np.zeros(3),
              np.asarray([0.3, 1.3, 0.2]))
    speeds = [1.0 + k * 0.01 for k in range(11)]
    kinematic(book, acc, "float64_speeds_100hz", "float64 counterpart of float32_message_speeds_100hz", "advertised",
              [k * 10_000_000 for k in range(11)], zeros(11), np.zeros(11), np.asarray(speeds))
    kinematic(book, acc, "float32_message_speeds_100hz", "speeds rounded to float32 (Agent.linear_vel transport)",
              "semantic_diagnostic", [k * 10_000_000 for k in range(11)], zeros(11), np.zeros(11),
              np.asarray([f32(v) for v in speeds]), message_dtype="float32")
    kinematic(book, acc, "duplicate_timestamp", "zero step appends 0.0 and skips the sum", "outside_release_domain",
              [0, 100_000_000, 100_000_000, 200_000_000], zeros(4), np.zeros(4), np.asarray([1.0, 1.1, 1.2, 1.3]))
    kinematic(book, acc, "decreasing_timestamp", "negative step (Duration may be negative here)",
              "outside_release_domain", [0, 200_000_000, 100_000_000, 300_000_000], zeros(4), np.zeros(4),
              np.asarray([1.0, 1.1, 1.2, 1.3]))
    kinematic(book, acc, "negative_absolute_stamp", "stamp before epoch", "outside_release_domain",
              [-100_000_000, 0, 100_000_000], zeros(3), np.zeros(3), np.asarray([1.0, 1.1, 1.2]))
    kinematic(book, acc, "stamp_beyond_int32_seconds", "stamp seconds beyond builtin_interfaces int32",
              "outside_release_domain", [2**31 * 1_000_000_000, 2**31 * 1_000_000_000 + 100_000_000], zeros(2),
              np.zeros(2), np.asarray([1.0, 1.1]))
    kinematic(book, acc, "nonfinite_speed", "NaN supplied speed", "outside_release_domain", [0, 100_000_000, 200_000_000],
              zeros(3), np.zeros(3), np.asarray([1.0, float("nan"), 1.2]))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hunav-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--angles-module", type=Path, default=ANGLES_DEFAULT)
    args = parser.parse_args()
    ns, files = load(args.hunav_root, args.angles_module)
    geometry = check_geometry()
    book = Book(ns)
    proximity_cases(book)
    kinematic_cases(book)
    generator = generator_record(Path(__file__), ROOT)
    generator["extra_common_module"] = {"path": "dev/upstream_harness/harness_extra.py",
                                        "sha256": sha256_file(HERE / "harness_extra.py")}
    generator["release_modules_imported"] = release_modules_imported()
    generator["analytic_inputs"] = geometry
    upstream = {
        "repository": REPOSITORY,
        "commit": COMMIT,
        "files": files,
        "execution_scope": "AST-extracted pinned hunav_metrics functions (and SpaceType) plus the ROS angles helpers, "
                           "called with ROS message/time substitutes; reporting node inspected, not executed",
        "substitutes": SUBSTITUTES,
    }
    for slug, cases in book.cases.items():
        path = args.output_dir / slug / "golden.json"
        write_document(path, generator, upstream, cases)
        print(f"{path}: {len(cases)} cases "
              f"({sum(c['domain'] == 'advertised' for c in cases)} advertised)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
