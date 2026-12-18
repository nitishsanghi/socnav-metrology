"""Shared helpers for E0 golden-fixture conformance tests.

Fixture expected values come only from the dev upstream harness. These helpers
convert fixture inputs into the public Episode model and compare release
results against the recorded native outputs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from socnav_metrology.models import AgentTrack, Episode
from socnav_metrology.registry import get_profile


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"

HUNAV_OVERACC = "hunav.avg_overacceleration@35c2d81fc0e8:contract1"
HUNAV_MIN_DIST = "hunav.minimum_distance_to_people@35c2d81fc0e8:contract1"
SNB_JERK = "socnavbench.robot_jerk@2724ea85ff22:contract1"
SNB_RATIO = "socnavbench.path_length_ratio@2724ea85ff22:contract1"
SNB_IRREG = "socnavbench.path_irregularity@2724ea85ff22:contract1"

# Per-profile, per-case outcomes collected by check_cases (read by scripts/e0_conformance_report.py).
REPORTS: dict[str, dict[str, Any]] = {}


def load_fixture(relative: str) -> dict[str, Any]:
    return json.loads((FIXTURES / relative).read_text(encoding="utf-8"))


def decode(value: Any) -> Any:
    """Inverse of the harness finite-JSON encoding (nonfinite markers -> floats)."""

    if isinstance(value, dict) and set(value) == {"nonfinite"}:
        return {"nan": math.nan, "+infinity": math.inf, "-infinity": -math.inf}[value["nonfinite"]]
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def as_array(value: Any, width: int | None = None) -> np.ndarray:
    array = np.asarray(decode(value), dtype=np.float64)
    if width is not None:
        array = array.reshape((-1, width))
    return array


def tolerances(profile_id: str) -> tuple[float, float]:
    record = get_profile(profile_id).tolerances
    return float(record["atol"]), float(record["rtol"])


def contains_nonfinite(value: Any) -> bool:
    if isinstance(value, list):
        return any(contains_nonfinite(item) for item in value)
    return isinstance(value, float) and not math.isfinite(value)


def compare_native(actual: Any, expected: Any, atol: float, rtol: float) -> tuple[bool, float]:
    """Compare a release native value (None for nonfinite) with a decoded fixture value.

    Returns (match, max_abs_difference over finite elements). Shapes, list
    lengths and nonfinite positions must match exactly.
    """

    worst = 0.0

    def walk(a: Any, e: Any) -> bool:
        nonlocal worst
        if isinstance(e, list):
            if not isinstance(a, list) or len(a) != len(e):
                return False
            return all(walk(x, y) for x, y in zip(a, e, strict=True))
        if isinstance(e, float) and not math.isfinite(e):
            return a is None
        if a is None or isinstance(a, list):
            return False
        worst = max(worst, abs(float(a) - float(e)))
        return math.isclose(float(a), float(e), rel_tol=rtol, abs_tol=atol)

    return walk(actual, decode(expected)), worst


def episode_hunav_overacc(inputs: dict[str, Any], case_id: str) -> Episode:
    timestamps = np.asarray(inputs["timestamps_ns"], dtype=np.int64)
    speed = as_array(inputs["linear_vel_mps"])
    robot = AgentTrack("robot", "robot", timestamps, np.zeros((len(timestamps), 2)), linear_vel_mps=speed)
    return Episode(case_id, robot)


def episode_hunav_distance(inputs: dict[str, Any], case_id: str) -> Episode | None:
    robot_xy = as_array(inputs["robot"]["xy_m"], 2)
    n = len(robot_xy)
    all_stamps = np.asarray(inputs["timestamps_ns"], dtype=np.int64)
    robot = AgentTrack("robot", "robot", all_stamps[:n], robot_xy, radius_m=float(inputs["robot"]["radius_m"]))
    humans = []
    for person in inputs["people"]:
        rows = person["xy_m"][: inputs["agents_list_length"]]
        if any(row is None for row in rows):
            return None  # not representable with complete tracks
        humans.append(AgentTrack(person["id"], "human", all_stamps[: len(rows)], as_array(rows, 2),
                                 radius_m=float(person["radius_m"])))
    return Episode(case_id, robot, tuple(humans))


def _grid(n: int, step_ns: int) -> np.ndarray:
    return np.arange(n, dtype=np.int64) * np.int64(step_ns)


def episode_snb_jerk(inputs: dict[str, Any], case_id: str) -> Episode | None:
    trajectory = as_array(inputs["positions_heading_n3"], 3)
    if len(trajectory) == 0:
        return None
    step_ns = int(round(inputs["dt_s"] * 1e9))
    assert step_ns / 1e9 == inputs["dt_s"], "fixture dt must be exactly representable by the integer grid"
    timestamps = np.asarray(inputs.get("timestamps_ns") or _grid(len(trajectory), step_ns), dtype=np.int64)
    if "timestamps_ns" in inputs:
        # Some fixtures use a phase-zero grid; dt still equals the constant step.
        assert np.all(np.diff(timestamps) == step_ns)
    robot = AgentTrack("robot", "robot", timestamps, trajectory[:, :2].copy(), yaw_rad=trajectory[:, 2].copy())
    return Episode(case_id, robot)


def episode_snb_path(inputs: dict[str, Any], case_id: str, *, wrapper: str | None = None) -> tuple[Episode | None, dict[str, Any]]:
    """Build an Episode and params for path_length_ratio / path_irregularity cases."""

    if "positions_heading_n3" in inputs:  # episode-score wrapper cases
        trajectory = as_array(inputs["positions_heading_n3"], 3)
        goal3 = as_array(inputs["goal_config_3"])
        if wrapper == "ratio":
            policy = "explicit"
        else:
            policy = "endpoint" if inputs["termination_cause"] == "Success" else "explicit"
        robot = AgentTrack("robot", "robot", _grid(len(trajectory), 100_000_000), trajectory[:, :2].copy(),
                           yaw_rad=trajectory[:, 2].copy(), goal_xy_m=goal3[:2].copy(), goal_yaw_rad=float(goal3[2]))
        return Episode(case_id, robot), {"goal_policy": policy}
    columns = int(inputs["trajectory_columns"])
    raw = decode(inputs["trajectory"])
    if not raw:
        return None, {}
    trajectory = np.asarray(raw, dtype=np.float64).reshape((-1, columns))
    yaw = trajectory[:, 2].copy() if columns == 3 else None
    goal = inputs["goal_config"]
    params = {"goal_policy": "endpoint" if goal is None else "explicit"}
    goal_xy = goal_yaw = None
    if goal is not None:
        flat = np.asarray(decode(goal), dtype=np.float64).reshape(-1)
        goal_xy = flat[:2].copy()
        goal_yaw = float(flat[2]) if len(flat) == 3 else None
    robot = AgentTrack("robot", "robot", _grid(len(trajectory), 100_000_000), trajectory[:, :2].copy(),
                       yaw_rad=yaw, goal_xy_m=goal_xy, goal_yaw_rad=goal_yaw)
    return Episode(case_id, robot), params


def check_cases(test, profile_id: str, cases: list[dict[str, Any]], build: Callable[[dict[str, Any]], Any],
                compute_fn, outside_expectations: dict[str, str]) -> dict[str, Any]:
    """Run every fixture case through the release and assert the declared outcome.

    Returns a per-case record of statuses and maximum absolute differences.
    """

    atol, rtol = tolerances(profile_id)
    report: dict[str, Any] = REPORTS.setdefault(profile_id, {})
    for case in cases:
        case_id = case["case_id"]
        expected = case["expected"]
        with test.subTest(case=case["fixture_id"]):
            built = build(case)
            if built is None:
                test.assertIn(case_id, outside_expectations, f"{case_id} is not representable but has no expectation")
                test.assertEqual(outside_expectations[case_id], "not_representable")
                report[case_id] = {"outcome": "not_representable"}
                continue
            episode, params = built
            result = compute_fn(episode, profile_id, params=params)
            if case["domain"] == "semantic_diagnostic":
                report[case_id] = {"outcome": "diagnostic_only", "release_status": result.status}
                continue
            if case_id in outside_expectations:
                test.assertEqual(result.status, outside_expectations[case_id],
                                 f"{case_id}: {[d.code for d in result.diagnostics]}")
                test.assertIsNone(result.native_value)
                report[case_id] = {"outcome": "documented_status", "release_status": result.status,
                                   "upstream": expected.get("type", "value")}
                continue
            test.assertEqual(case["domain"], "advertised", f"{case_id} lacks an outside-domain expectation")
            if expected["kind"] == "exception":
                test.fail(f"{case_id}: advertised upstream exception needs an explicit expectation")
            has_nonfinite = contains_nonfinite(decode(expected["value"]))
            test.assertEqual(result.status, "nonfinite_output" if has_nonfinite else "ok",
                             f"{case_id}: {[d.message for d in result.diagnostics]}")
            actual = result.native_value
            match, worst = compare_native(actual, expected["value"], atol, rtol)
            test.assertTrue(match, f"{case_id}: native mismatch (max abs diff {worst})")
            native = expected["native"]
            if native.get("python_type") == "numpy.ndarray":
                test.assertEqual(list(result.native_shape), native["shape"])
            report[case_id] = {"outcome": "parity", "release_status": result.status, "max_abs_diff": worst}
    return report
