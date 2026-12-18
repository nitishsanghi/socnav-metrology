#!/usr/bin/env python3
"""Generate SocNavBench golden fixtures by executing pinned upstream code.

Dev-only. Does not import socnav_metrology. Executes, at SocNavBench commit
2724ea85ff22ca61a88ee95285dfc3fa056656c6:

* metrics/cost_functions.py: path_length, path_length_ratio, path_irregularity
* metrics/metrics_sim_utils.py: robot_jerk, path_length_ratio, path_irregularity
  (the episode-score wrappers dispatched by Simulator.generate_episode_score_report)
* trajectory/trajectory.py: Trajectory.position_nk2 / heading_nk1 /
  position_and_heading_nk3, bound to a minimal stub holding the arrays

Usage:
  python dev/upstream_harness/generate_socnavbench_fixtures.py \
      --socnavbench-root /path/to/SocNavBench --output-dir fixtures
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness_common import (  # noqa: E402
    encode,
    execute,
    extract_functions,
    generator_record,
    grid_ns,
    heading_p05,
    person_p01,
    robot_p01,
    robot_p05,
    sha256_file,
    utc_now,
)

REPOSITORY = "https://github.com/CMU-TBD/SocNavBench"
COMMIT = "2724ea85ff22ca61a88ee95285dfc3fa056656c6"
FILES = {
    "cost_functions": ("metrics/cost_functions.py", "c6cd33bab0c63f4d1a914585d84f0e25c1547fbc5127608162b9111f25e3fc90"),
    "metrics_sim_utils": ("metrics/metrics_sim_utils.py", "d17c83dbaa5f0b3c3a99968b61c6aae5c39985ca121b6e4310a6406aebf26e1e"),
    "trajectory": ("trajectory/trajectory.py", "b71612f46e7aa61b0f6a9b5a7ad298c6beb4eee7aa6b5e2f7753d45e69052ef1"),
    "simulator": ("simulators/simulator.py", "aca94d18dddf8c9524ed8e228821dc99c9a2787ee069f2d4c52ecdf16a79599e"),
}
ROOT = Path(__file__).resolve().parents[2]

SUBSTITUTE_NOTE = (
    "Simulator replaced by a namespace exposing dt, robot.get_trajectory(), robot.goal_config, "
    "robot.get_goal_config() and robot.termination_cause. The trajectory/goal objects bind the "
    "pinned Trajectory.position_nk2/heading_nk1/position_and_heading_nk3 method bodies to arrays of "
    "shape (1,N,2) and (1,N,1). Arrays are float64 unless a case states float32 storage; the real "
    "Trajectory constructor defaults to float32 (trajectory.py line 24)."
)


def load(root: Path) -> dict[str, Any]:
    records = []
    cost_ns: dict[str, Any] = {"np": np, "Optional": Optional}
    _, cost_records = extract_functions(
        root / FILES["cost_functions"][0],
        FILES["cost_functions"][1],
        ["path_length", "path_length_ratio", "path_irregularity"],
        cost_ns,
    )
    records.append({"path": FILES["cost_functions"][0], "sha256": FILES["cost_functions"][1], "functions": cost_records})
    cost_module = types.SimpleNamespace(
        path_length=cost_ns["path_length"],
        path_length_ratio=cost_ns["path_length_ratio"],
        path_irregularity=cost_ns["path_irregularity"],
    )
    sim_ns: dict[str, Any] = {"np": np, "Optional": Optional, "cost_functions": cost_module}
    _, sim_records = extract_functions(
        root / FILES["metrics_sim_utils"][0],
        FILES["metrics_sim_utils"][1],
        ["robot_jerk", "path_length_ratio", "path_irregularity"],
        sim_ns,
    )
    records.append({"path": FILES["metrics_sim_utils"][0], "sha256": FILES["metrics_sim_utils"][1], "functions": sim_records})
    traj_ns: dict[str, Any] = {"np": np, "Optional": Optional}
    _, traj_records = extract_functions(
        root / FILES["trajectory"][0],
        FILES["trajectory"][1],
        [],
        traj_ns,
        class_methods={"Trajectory": ["position_nk2", "heading_nk1", "position_and_heading_nk3"]},
    )
    records.append({"path": FILES["trajectory"][0], "sha256": FILES["trajectory"][1], "functions": traj_records})
    # The dispatch list is inspected (not executed) to record the reporting caller.
    simulator_sha = sha256_file(root / FILES["simulator"][0])
    if simulator_sha != FILES["simulator"][1]:
        raise RuntimeError(f"source hash mismatch for {root / FILES['simulator'][0]}: "
                           f"expected {FILES['simulator'][1]}, got {simulator_sha}")
    simulator_text = (root / FILES["simulator"][0]).read_text(encoding="utf-8")
    dispatch_line = next(
        index + 1 for index, line in enumerate(simulator_text.splitlines()) if "def generate_episode_score_report" in line
    )
    records.append(
        {
            "path": FILES["simulator"][0],
            "sha256": simulator_sha,
            "functions": [{"name": "Simulator.generate_episode_score_report", "lines": [dispatch_line, dispatch_line + 85],
                           "use": "inspected caller: eval('metrics_sim_utils.' + metric)(self); values pickled without rounding"}],
        }
    )

    class TrajectoryStub:
        position_nk2 = traj_ns["Trajectory__position_nk2"]
        heading_nk1 = traj_ns["Trajectory__heading_nk1"]
        position_and_heading_nk3 = traj_ns["Trajectory__position_and_heading_nk3"]

        def __init__(self, xy: np.ndarray, heading: np.ndarray):
            self._position_nk2 = xy.reshape((1, -1, 2))
            self._heading_nk1 = heading.reshape((1, -1, 1))

    return {"cost": cost_ns, "sim": sim_ns, "Trajectory": TrajectoryStub, "records": records}


def trajectory3(points: list[tuple[float, float, float]]) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape((-1, 3))


def central_sim(api: dict[str, Any], traj: np.ndarray, dt: float, goal3: Optional[np.ndarray] = None,
                termination: str = "Success", dtype: Any = np.float64) -> types.SimpleNamespace:
    traj = np.asarray(traj, dtype=dtype).reshape((-1, 3))
    stub = api["Trajectory"](traj[:, :2].copy(), traj[:, 2].copy())
    goal = None
    if goal3 is not None:
        goal_arr = np.asarray(goal3, dtype=dtype).reshape((1, 3))
        goal = api["Trajectory"](goal_arr[:, :2].copy(), goal_arr[:, 2].copy())
    robot = types.SimpleNamespace(
        get_trajectory=lambda: stub,
        goal_config=goal,
        get_goal_config=lambda: goal,
        termination_cause=termination,
    )
    return types.SimpleNamespace(dt=dt, robot=robot)


def listify(array: np.ndarray) -> list[Any]:
    return encode(np.asarray(array, dtype=np.float64))


def straight(n: int, length: float = 2.0) -> np.ndarray:
    xs = np.linspace(0.0, length, n)
    return np.column_stack((xs, np.zeros(n), np.zeros(n)))


def sampled(fn_xy, fn_heading, step_ns: int, phase_ns: int = 0) -> tuple[list[int], np.ndarray]:
    times = grid_ns(step_ns, phase_ns)
    rows = [(*fn_xy(t / 1e9), fn_heading(t / 1e9)) for t in times]
    return times, np.asarray(rows, dtype=np.float64)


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


def jerk_cases(api: dict[str, Any]) -> list[dict[str, Any]]:
    wrapper = api["sim"]["robot_jerk"]
    profile = "socnavbench_robot_jerk"
    cases = []

    def run(case_id: str, purpose: str, domain: str, traj: np.ndarray, dt: float, *, dtype: Any = np.float64,
            extra: Optional[dict[str, Any]] = None) -> None:
        sim = central_sim(api, traj, dt, dtype=dtype)
        inputs = {
            "positions_heading_n3": listify(traj),
            "dt_s": dt,
            "trajectory_storage_dtype": np.dtype(dtype).name,
            "sample_count": int(np.asarray(traj).reshape((-1, 3)).shape[0]),
        }
        if extra:
            inputs.update(extra)
        cases.append(case(profile, case_id, purpose, domain, "episode_score_wrapper:metrics_sim_utils.robot_jerk",
                          inputs, execute(wrapper, sim)))

    for step_ns in (50_000_000, 100_000_000, 10_000_000):
        dt = step_ns / 1e9
        times = [k * step_ns for k in range(21)]
        traj = np.asarray([(((t / 1e9) ** 3) / 6.0, 2.0, 0.0) for t in times])
        run(f"cubic_straight_h{step_ns}", "polynomial straight motion x=t^3/6; physical jerk (1,0)",
            "advertised", traj, dt, extra={"timestamps_ns": times, "motion": "x=t^3/6, y=2"})
    times = [k * 50_000_000 for k in range(21)]
    traj = np.asarray([(1.2 * (t / 1e9) + 0.15 * (t / 1e9) ** 2, 2.0, 0.0) for t in times])
    run("quadratic_straight_h50000000", "constant acceleration 0.3 m/s^2; physical jerk zero", "advertised", traj,
        0.05, extra={"timestamps_ns": times, "motion": "x=1.2t+0.15t^2, y=2"})
    times, traj = sampled(robot_p05, heading_p05, 100_000_000)
    run("p05_arc_10hz_phase0", "constant-speed arc (P05 robot), |physical jerk|=0.128 m/s^3", "advertised", traj, 0.1,
        extra={"timestamps_ns": times, "motion": "P05 robot arc"})
    times, traj = sampled(robot_p01, lambda t: 0.0, 400_000_000)
    run("p01_straight_2p5hz_phase0", "linear passing robot (P01) at 2.5 Hz", "advertised", traj, 0.4,
        extra={"timestamps_ns": times, "motion": "P01 robot"})
    run("stationary_n10", "stationary motion", "advertised", np.tile([[3.0, 4.0, 0.5]], (10, 1)), 0.05)
    base = np.asarray([((k * 0.1) ** 3 / 6.0, 2.0, 0.0) for k in range(8)])
    headings = base.copy()
    headings[:, 2] = np.linspace(-3.0, 3.0, 8)
    run("heading_values_changed", "three-column input: heading column values differ from cubic_straight_n8",
        "advertised", headings, 0.1)
    run("cubic_straight_n8", "reference for heading/translation/rotation comparisons", "advertised", base, 0.1)
    translated = base.copy()
    translated[:, 0] += 100.0
    translated[:, 1] -= 50.0
    run("cubic_straight_n8_translated", "translation by (+100,-50) m", "advertised", translated, 0.1)
    angle = 0.7
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    rotated = base.copy()
    rotated[:, :2] = base[:, :2] @ rot.T
    run("cubic_straight_n8_rotated", "rotation by 0.7 rad about origin", "advertised", rotated, 0.1)
    for n in (4, 3, 2):
        run(f"short_n{n}", f"{n} samples: output length N-3 clipped at zero", "advertised", base[:n], 0.1)
    run("short_n1", "one sample: squeeze removes the time axis", "outside_release_domain", base[:1], 0.1)
    run("empty_n0", "zero samples", "outside_release_domain", np.zeros((0, 3)), 0.1)
    far = base.copy()
    far[:, 0] += 1.0e4
    run("cubic_straight_n8_far_origin", "float64 cancellation at 1e4 m coordinates", "advertised", far, 0.1)
    nan_traj = base.copy()
    nan_traj[3, 0] = float("nan")
    run("nonfinite_position", "NaN position propagates", "outside_release_domain", nan_traj, 0.1)
    for step_ns in (10_000_000, 50_000_000):
        times, traj = sampled(robot_p05, heading_p05, step_ns)
        run(f"p05_arc_float32_storage_h{step_ns}",
            "native Trajectory float32 storage: same wrapper on float32 arrays (storage semantics diagnostic)",
            "semantic_diagnostic", traj, step_ns / 1e9, dtype=np.float32,
            extra={"timestamps_ns": times, "motion": "P05 robot arc", "compare_to": "float64 storage of same motion"})
        run(f"p05_arc_float64_storage_h{step_ns}", "float64 counterpart of the float32 storage diagnostic",
            "advertised", traj, step_ns / 1e9, extra={"timestamps_ns": times, "motion": "P05 robot arc"})
    return cases


def ratio_cases(api: dict[str, Any]) -> list[dict[str, Any]]:
    fn = api["cost"]["path_length_ratio"]
    wrapper = api["sim"]["path_length_ratio"]
    profile = "socnavbench_path_length_ratio"
    cases = []

    def run(case_id: str, purpose: str, domain: str, traj: np.ndarray, goal: Optional[np.ndarray]) -> None:
        inputs = {"trajectory": listify(traj), "trajectory_columns": int(np.asarray(traj).shape[-1]),
                  "goal_config": None if goal is None else listify(goal),
                  "goal_policy": "endpoint_omitted" if goal is None else "explicit"}
        kwargs = {} if goal is None else {"goal_config": np.asarray(goal, dtype=np.float64)}
        cases.append(case(profile, case_id, purpose, domain, "cost_function:cost_functions.path_length_ratio",
                          inputs, execute(fn, np.asarray(traj, dtype=np.float64), **kwargs)))

    xy = lambda pts: np.asarray(pts, dtype=np.float64)  # noqa: E731
    run("straight_3pt_2col", "straight path, omitted goal", "advertised", xy([(0, 0), (1, 0), (2, 0)]), None)
    run("detour_2col", "detour (1,1)->(2,2)->(3,1), omitted goal", "advertised", xy([(1, 1), (2, 2), (3, 1)]), None)
    run("detour_2col_explicit_endpoint_goal", "explicit goal equal to endpoint", "advertised",
        xy([(1, 1), (2, 2), (3, 1)]), xy([3, 1]))
    run("detour_2col_aspirational_goal", "explicit goal beyond the endpoint", "advertised",
        xy([(1, 1), (2, 2), (3, 1)]), xy([4, 1]))
    run("detour_3col_omitted_goal", "three-column input drops heading; omitted goal", "advertised",
        xy([(1, 1, 0.3), (2, 2, -1.0), (3, 1, 2.0)]), None)
    run("detour_3col_goal_2col", "three-column input with two-element goal", "advertised",
        xy([(1, 1, 0.3), (2, 2, -1.0), (3, 1, 2.0)]), xy([3, 1]))
    run("detour_3col_goal_3col", "three-column input with three-element goal", "outside_release_domain",
        xy([(1, 1, 0.3), (2, 2, -1.0), (3, 1, 2.0)]), xy([3, 1, 0.0]))
    run("detour_translated", "detour translated by (+10,-7)", "advertised", xy([(11, -6), (12, -5), (13, -6)]), None)
    run("zero_displacement_loop", "closed loop: zero displacement", "advertised", xy([(0, 0), (1, 0), (0, 0)]), None)
    run("stationary", "stationary: zero path and zero displacement", "advertised", xy([(2, 2), (2, 2), (2, 2)]), None)
    run("single_point", "one sample", "advertised", xy([(2, 2)]), None)
    run("empty", "zero samples", "outside_release_domain", np.zeros((0, 2)), None)
    run("nonfinite_position", "NaN position", "outside_release_domain", xy([(0, 0), (float("nan"), 0), (2, 0)]), None)
    for name, fn_xy in (("p01", robot_p01), ("p05", robot_p05)):
        times, traj = sampled(fn_xy, lambda t: 0.0, 100_000_000)
        run(f"{name}_robot_10hz_phase0", f"{name.upper()} robot path at 10 Hz, omitted goal", "advertised",
            traj[:, :2], None)
    # Reporting layer: the episode-score wrapper always passes the configured goal.
    detour3 = xy([(1, 1, 0.0), (2, 2, 0.0), (3, 1, 0.0)])
    for goal, label in ((xy([3, 1, 0.0]), "goal_at_endpoint"), (xy([4, 1, 0.0]), "goal_beyond_endpoint")):
        sim = central_sim(api, detour3, 0.05, goal3=goal)
        cases.append(case(profile, f"wrapper_{label}", "episode-score wrapper passes robot.goal_config", "advertised",
                          "episode_score_wrapper:metrics_sim_utils.path_length_ratio",
                          {"positions_heading_n3": listify(detour3), "goal_config_3": listify(goal),
                           "trajectory_storage_dtype": "float64"},
                          execute(wrapper, sim)))
    return cases


def irregularity_cases(api: dict[str, Any]) -> list[dict[str, Any]]:
    fn = api["cost"]["path_irregularity"]
    wrapper = api["sim"]["path_irregularity"]
    profile = "socnavbench_path_irregularity"
    cases = []

    def run(case_id: str, purpose: str, domain: str, traj: np.ndarray, goal: Optional[np.ndarray]) -> None:
        inputs = {"trajectory": listify(traj), "trajectory_columns": int(np.asarray(traj).reshape((len(traj), -1)).shape[-1]) if len(traj) else int(np.asarray(traj).shape[-1]),
                  "goal_config": None if goal is None else listify(goal),
                  "goal_policy": "endpoint_omitted" if goal is None else "explicit"}
        kwargs = {} if goal is None else {"goal_config": np.asarray(goal, dtype=np.float64)}
        cases.append(case(profile, case_id, purpose, domain, "cost_function:cost_functions.path_irregularity",
                          inputs, execute(fn, np.asarray(traj, dtype=np.float64), **kwargs)))

    xy = lambda pts: np.asarray(pts, dtype=np.float64)  # noqa: E731
    for n in (3, 11, 101):
        run(f"straight_{n}pt", f"{n} equally spaced points (0,0)->(2,0), zero heading, omitted goal", "advertised",
            straight(n), None)
    shifted = straight(11)
    shifted[:, 1] += 10.0
    run("straight_11pt_translated_y10", "same path translated +10 m in y (goal moves with it)", "advertised",
        shifted, None)
    shifted = straight(11)
    shifted[:, 0] += 5.0
    run("straight_11pt_translated_x5", "same path translated +5 m in x", "advertised", shifted, None)
    angle = 1.1
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    rotated = straight(11)
    rotated[:, :2] = rotated[:, :2] @ rot.T
    rotated[:, 2] = angle
    run("straight_11pt_rotated", "path rotated 1.1 rad about the origin", "advertised", rotated, None)
    heading = straight(11)
    heading[:, 2] = np.linspace(-2.0, 2.0, 11)
    run("straight_11pt_heading_changed", "heading column values changed", "advertised", heading, None)
    run("straight_11pt_explicit_endpoint_goal", "explicit goal equal to endpoint", "advertised", straight(11),
        xy([2.0, 0.0, 0.0]))
    run("straight_11pt_aspirational_goal", "explicit goal beyond the endpoint", "advertised", straight(11),
        xy([3.0, 0.0, 0.0]))
    run("straight_11pt_goal_1x1x3", "goal supplied with SystemConfig shape (1,1,3)", "advertised", straight(11),
        xy([2.0, 0.0, 0.0]).reshape((1, 1, 3)))
    run("two_column_input", "two-column trajectory", "outside_release_domain", straight(11)[:, :2], None)
    run("single_point", "one sample", "advertised", straight(1), None)
    run("single_point_origin_offset", "one sample away from origin", "advertised", xy([(1.0, 1.0, 0.0)]), None)
    run("empty", "zero samples", "outside_release_domain", np.zeros((0, 3)), None)
    far = straight(11)
    far[:, 0] += 1.0e6
    run("straight_11pt_far_origin_x1e6", "collinear vectors at 1e6 m: regularizer below float64 resolution",
        "advertised", far, None)
    run("nonfinite_position", "NaN position", "outside_release_domain",
        xy([(0, 0, 0), (float("nan"), 0, 0), (2, 0, 0)]), None)
    for name, fn_xy, fn_h in (("p01", robot_p01, lambda t: 0.0), ("p05", robot_p05, heading_p05)):
        times, traj = sampled(fn_xy, fn_h, 100_000_000)
        run(f"{name}_robot_10hz_phase0", f"{name.upper()} robot path at 10 Hz, omitted goal", "advertised", traj, None)
    # Reporting layer: success uses the endpoint, other terminations the configured goal.
    for termination in ("Success", "Timeout"):
        sim = central_sim(api, straight(11), 0.05, goal3=xy([3.0, 0.0, 0.0]), termination=termination)
        cases.append(case(profile, f"wrapper_{termination.lower()}_goal_beyond_endpoint",
                          "episode-score wrapper chooses endpoint on Success, configured goal otherwise",
                          "advertised", "episode_score_wrapper:metrics_sim_utils.path_irregularity",
                          {"positions_heading_n3": listify(straight(11)), "goal_config_3": [3.0, 0.0, 0.0],
                           "termination_cause": termination, "trajectory_storage_dtype": "float64"},
                          execute(wrapper, sim)))
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socnavbench-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    api = load(args.socnavbench_root)
    generator = generator_record(Path(__file__), ROOT)
    outputs = {
        "socnavbench_robot_jerk": jerk_cases(api),
        "socnavbench_path_length_ratio": ratio_cases(api),
        "socnavbench_path_irregularity": irregularity_cases(api),
    }
    for slug, cases in outputs.items():
        document = {
            "schema_version": 1,
            "generated_at_utc": utc_now(),
            "generator": generator,
            "upstream": {
                "repository": REPOSITORY,
                "commit": COMMIT,
                "files": api["records"],
                "execution_scope": "AST-extracted pinned functions and Trajectory accessors with simulator substitutes",
                "substitutes": SUBSTITUTE_NOTE,
            },
            "cases": cases,
        }
        path = args.output_dir / slug / "golden.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{path}: {len(cases)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
