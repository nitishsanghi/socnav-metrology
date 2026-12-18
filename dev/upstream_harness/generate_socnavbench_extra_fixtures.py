#!/usr/bin/env python3
"""Generate golden fixtures for additional SocNavBench scores by executing pinned upstream code.

Dev-only. Does not import the release metric implementation; the only release
module imported is socnav_metrology.experiments.scenarios (analytic input
geometry; see harness_extra.check_geometry).

Executes, at SocNavBench commit 2724ea85ff22ca61a88ee95285dfc3fa056656c6
(all files SHA-256 checked, definitions AST-extracted):

* metrics/metrics_sim_utils.py: robot_acceleration, path_length,
  closest_pedestrian_distance (episode-score wrappers dispatched by
  Simulator.generate_episode_score_report)
* metrics/cost_functions.py: path_length (called by the path_length wrapper;
  also executed directly for two documented cost-function-layer diagnostics)
* trajectory/trajectory.py: Trajectory.position_nk2 / heading_nk1 /
  position_and_heading_nk3, bound to minimal stubs holding the arrays
* simulators/simulator_helper.py: sim_states_to_dataframe (builds
  central_sim.sim_df exactly as Simulator.simulate does before scoring)
* simulators/sim_state.py: SimState.get_pedestrians / get_robots / get_all_agents

Usage:
  /usr/bin/python3 dev/upstream_harness/generate_socnavbench_extra_fixtures.py \
      --socnavbench-root ../upstream/SocNavBench --output-dir fixtures
"""

from __future__ import annotations

import argparse
import math
import sys
import types
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from harness_common import encode, execute, generator_record, grid_ns, sha256_file  # noqa: E402
from harness_extra import (  # noqa: E402
    RATES,
    ROOT,
    case,
    check_geometry,
    encounter,
    extract_definitions,
    motion_samples,
    pinned_sha,
    release_modules_imported,
    sc,
    write_document,
)

REPOSITORY = "https://github.com/CMU-TBD/SocNavBench"
COMMIT = "2724ea85ff22ca61a88ee95285dfc3fa056656c6"
FILES = {
    "cost_functions": ("metrics/cost_functions.py", "c6cd33bab0c63f4d1a914585d84f0e25c1547fbc5127608162b9111f25e3fc90"),
    "metrics_sim_utils": ("metrics/metrics_sim_utils.py",
                          "d17c83dbaa5f0b3c3a99968b61c6aae5c39985ca121b6e4310a6406aebf26e1e"),
    "trajectory": ("trajectory/trajectory.py", "b71612f46e7aa61b0f6a9b5a7ad298c6beb4eee7aa6b5e2f7753d45e69052ef1"),
    "simulator_helper": ("simulators/simulator_helper.py",
                         "0334a54a836dcdcf036ee37cf488cfd70dba670f44004c97a078f4c5f343b617"),
    "sim_state": ("simulators/sim_state.py", "29c72049dfeeb8d0685218750ae4bc46ef26841b5103104b97fc8bb51a22d307"),
    "simulator": ("simulators/simulator.py", "aca94d18dddf8c9524ed8e228821dc99c9a2787ee069f2d4c52ecdf16a79599e"),
    "robot_agent": ("agents/robot_agent.py", "0c04f4950c38dda861ccd45a942ebb91ba334c2afd34b5f701f52c5668ceee62"),
    "environment": ("environment.yml", "0c3807535496e6b7ac5fffd08387525ae052533bcab069e5af9905a4ca4a9491"),
}
ROBOT_NAME = "robot_agent"  # agents/robot_agent.py line 96 (constant robot name)
RADIUS = sc.RADIUS_M
PROFILES = {
    "socnavbench_robot_acceleration": "robot_acceleration",
    "socnavbench_path_length": "path_length",
    "socnavbench_closest_pedestrian_distance": "closest_pedestrian_distance",
}

SUBSTITUTE_NOTE = (
    "Simulator replaced by a namespace exposing dt, robot.get_trajectory() and sim_df. Trajectory and SystemConfig "
    "objects bind the pinned Trajectory.position_nk2/heading_nk1/position_and_heading_nk3 bodies to arrays of shape "
    "(1,N,2)/(1,N,1) (one row for a SystemConfig). sim_df is built by the pinned sim_states_to_dataframe from a "
    "dict {sim_step: SimState} whose SimState objects run the pinned get_pedestrians/get_robots/get_all_agents and "
    "hold AgentState stand-ins (name, current_config, radius); the robot is named 'robot_agent'; the function's "
    "internal 'from simulators.simulator import Simulator' resolves to a placeholder class. Arrays are float64 "
    "unless a case states float32 storage (the real Trajectory/SystemConfig default to float32). pandas "
    f"{pd.__version__} / numpy {np.__version__} are used; SocNavBench's environment.yml pins pandas 1.1.5 and "
    "numpy 1.19.2 (not executed here)."
)


# ---------------------------------------------------------------------------
# Upstream loading
# ---------------------------------------------------------------------------

def load(root: Path) -> dict[str, Any]:
    records = []

    def src(key: str) -> tuple[Path, str]:
        relative, digest = FILES[key]
        return root / relative, digest

    cost_ns: dict[str, Any] = {"np": np, "Optional": Optional}
    records.append({"path": FILES["cost_functions"][0], "sha256": FILES["cost_functions"][1],
                    "functions": extract_definitions(*src("cost_functions"), ["path_length"], cost_ns)})
    sim_ns: dict[str, Any] = {"np": np, "pd": pd, "Optional": Optional,
                              "cost_functions": types.SimpleNamespace(path_length=cost_ns["path_length"])}
    records.append({"path": FILES["metrics_sim_utils"][0], "sha256": FILES["metrics_sim_utils"][1],
                    "functions": extract_definitions(*src("metrics_sim_utils"),
                                                     ["robot_acceleration", "path_length",
                                                      "closest_pedestrian_distance"], sim_ns)})
    traj_ns: dict[str, Any] = {"np": np, "Optional": Optional}
    records.append({"path": FILES["trajectory"][0], "sha256": FILES["trajectory"][1],
                    "functions": extract_definitions(*src("trajectory"), [], traj_ns, class_methods={
                        "Trajectory": ["position_nk2", "heading_nk1", "position_and_heading_nk3"]})})
    state_ns: dict[str, Any] = {"Optional": Optional}
    records.append({"path": FILES["sim_state"][0], "sha256": FILES["sim_state"][1],
                    "functions": extract_definitions(*src("sim_state"), [], state_ns, class_methods={
                        "SimState": ["get_pedestrians", "get_robots", "get_all_agents"]})})

    class TrajectoryStub:
        position_nk2 = traj_ns["Trajectory__position_nk2"]
        heading_nk1 = traj_ns["Trajectory__heading_nk1"]
        position_and_heading_nk3 = traj_ns["Trajectory__position_and_heading_nk3"]

        def __init__(self, xy: np.ndarray, heading: np.ndarray):
            self._position_nk2 = xy.reshape((1, -1, 2))
            self._heading_nk1 = heading.reshape((1, -1, 1))

    class AgentState:  # stand-in carrying the fields sim_states_to_dataframe reads
        def __init__(self, name: str, current_config: TrajectoryStub, radius: float):
            self.name = name
            self.current_config = current_config
            self.radius = radius

    class SimStateStub:
        get_pedestrians = state_ns["SimState__get_pedestrians"]
        get_robots = state_ns["SimState__get_robots"]
        get_all_agents = state_ns["SimState__get_all_agents"]

        def __init__(self, pedestrians: dict[str, AgentState], robots: dict[str, AgentState]):
            self.pedestrians = pedestrians
            self.robots = robots

    helper_ns: dict[str, Any] = {"np": np, "pd": pd, "AgentState": AgentState}
    records.append({"path": FILES["simulator_helper"][0], "sha256": FILES["simulator_helper"][1],
                    "functions": extract_definitions(*src("simulator_helper"), ["sim_states_to_dataframe"], helper_ns)})
    # sim_states_to_dataframe does 'from simulators.simulator import Simulator' for an isinstance check.
    simulators_pkg = types.ModuleType("simulators")
    simulator_mod = types.ModuleType("simulators.simulator")
    simulator_mod.Simulator = type("Simulator", (), {"__doc__": "placeholder for the isinstance check"})
    simulators_pkg.simulator = simulator_mod
    sys.modules.setdefault("simulators", simulators_pkg)
    sys.modules.setdefault("simulators.simulator", simulator_mod)

    simulator_text = (root / FILES["simulator"][0]).read_text(encoding="utf-8")
    report_line = next(i + 1 for i, line in enumerate(simulator_text.splitlines())
                       if "def generate_episode_score_report" in line)
    df_line = next(i + 1 for i, line in enumerate(simulator_text.splitlines())
                   if "self.sim_df, self.agent_info = sim_states_to_dataframe(self.sim_states)" in line)
    records.append({"path": FILES["simulator"][0], "sha256": pinned_sha(root, *FILES["simulator"]),
                    "functions": [{"name": "Simulator.simulate (sim_df construction)", "lines": [df_line, df_line],
                                   "use": "inspected: sim_df = sim_states_to_dataframe(self.sim_states) before scoring"},
                                  {"name": "Simulator.generate_episode_score_report",
                                   "lines": [report_line, report_line + 85],
                                   "use": "inspected caller: metrics_list includes robot_acceleration, path_length, "
                                          "closest_pedestrian_distance; eval('metrics_sim_utils.' + metric)(self); "
                                          "values pickled without rounding or reduction"}]})
    records.append({"path": FILES["robot_agent"][0], "sha256": pinned_sha(root, *FILES["robot_agent"]),
                    "functions": [{"name": "RobotAgent.generate_robot", "lines": [96, 96],
                                   "use": "inspected: robot_name = 'robot_agent'"}]})
    records.append({"path": FILES["environment"][0], "sha256": pinned_sha(root, *FILES["environment"]),
                    "functions": [{"name": "environment.yml", "use": "inspected: python 3.6.9, pandas 1.1.5, "
                                   "numpy 1.19.2 (the harness runs newer versions; see substitutes)"}]})
    return {"cost": cost_ns, "sim": sim_ns, "helper": helper_ns, "Trajectory": TrajectoryStub,
            "AgentState": AgentState, "SimState": SimStateStub, "records": records}


# ---------------------------------------------------------------------------
# Stand-in construction
# ---------------------------------------------------------------------------

def listify(array: np.ndarray) -> list[Any]:
    return encode(np.asarray(array, dtype=np.float64))


def trajectory_sim(api: dict[str, Any], traj: np.ndarray, dt: float, dtype: Any = np.float64) -> types.SimpleNamespace:
    traj = np.asarray(traj, dtype=dtype).reshape((-1, 3))
    stub = api["Trajectory"](traj[:, :2].copy(), traj[:, 2].copy())
    return types.SimpleNamespace(dt=dt, robot=types.SimpleNamespace(get_trajectory=lambda: stub))


def sampled(motion: sc.Motion, step_ns: int) -> tuple[list[int], np.ndarray]:
    times = grid_ns(step_ns)
    s = motion_samples(motion, times)
    return times, np.column_stack((s["xy"], s["yaw"]))


class Book:
    def __init__(self, api: dict[str, Any]):
        self.api = api
        self.cases: dict[str, list[dict[str, Any]]] = {slug: [] for slug in PROFILES}

    def trajectory_case(self, slug: str, case_id: str, purpose: str, domain: str, traj: np.ndarray, dt: float, *,
                        dtype: Any = np.float64, extra: Optional[dict[str, Any]] = None) -> None:
        traj = np.asarray(traj, dtype=np.float64).reshape((-1, 3))
        inputs = {"positions_heading_n3": listify(traj), "dt_s": dt, "trajectory_storage_dtype": np.dtype(dtype).name,
                  "sample_count": int(traj.shape[0])}
        if extra:
            inputs.update(extra)
        function = PROFILES[slug]
        self.cases[slug].append(case(slug, case_id, purpose, domain, f"episode_score_wrapper:metrics_sim_utils.{function}",
                                     inputs, execute(self.api["sim"][function], trajectory_sim(self.api, traj, dt, dtype))))

    def cpd_case(self, case_id: str, purpose: str, domain: str, times: list[int], dt: float, robot: np.ndarray,
                 pedestrians: list[dict[str, Any]], *, extra: Optional[dict[str, Any]] = None) -> None:
        """robot: (N,3) x, y, heading; pedestrians: [{'name', 'xyh': (N,3) array, 'present': [bool]*N}]."""

        api = self.api
        robot = np.asarray(robot, dtype=np.float64).reshape((-1, 3))
        n = len(robot)

        def config(row: np.ndarray):
            return api["Trajectory"](np.asarray(row[:2], dtype=np.float64).copy(), np.asarray(row[2:3]).copy())

        states = {}
        for step in range(n):
            peds = {p["name"]: api["AgentState"](p["name"], config(p["xyh"][step]), RADIUS)
                    for p in pedestrians if p["present"][step]}
            states[step] = api["SimState"](peds, {ROBOT_NAME: api["AgentState"](ROBOT_NAME, config(robot[step]), RADIUS)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            df, _info = api["helper"]["sim_states_to_dataframe"](states)
        inputs = {
            "timestamps_ns": list(times),
            "dt_s": dt,
            "robot": {"name": ROBOT_NAME, "xy_m": listify(robot[:, :2]) if n else [],
                      "heading_rad": listify(robot[:, 2]), "radius_m": RADIUS},
            "pedestrians": [{"name": p["name"], "radius_m": RADIUS,
                             "xy_m": [encode(list(map(float, p["xyh"][k][:2]))) if p["present"][k] else None
                                      for k in range(n)],
                             "heading_rad": [encode(float(p["xyh"][k][2])) if p["present"][k] else None
                                             for k in range(n)]} for p in pedestrians],
            "sim_df": {"built_by": "simulator_helper.sim_states_to_dataframe (pinned, executed)",
                       "columns": list(map(str, df.columns)), "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
                       "rows": int(len(df)), "pandas_version": pd.__version__,
                       "build_warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught})},
            "trajectory_storage_dtype": "float64",
        }
        if extra:
            inputs.update(extra)
        central_sim = types.SimpleNamespace(sim_df=df, dt=dt)
        slug = "socnavbench_closest_pedestrian_distance"
        self.cases[slug].append(case(slug, case_id, purpose, domain,
                                     "episode_score_wrapper:metrics_sim_utils.closest_pedestrian_distance", inputs,
                                     execute(self.api["sim"]["closest_pedestrian_distance"], central_sim)))


def ped(name: str, xyh: np.ndarray, present: Optional[list[bool]] = None) -> dict[str, Any]:
    xyh = np.asarray(xyh, dtype=np.float64).reshape((-1, 3))
    return {"name": name, "xyh": xyh, "present": present if present is not None else [True] * len(xyh)}


def motion_xyh(motion: sc.Motion, times: list[int]) -> np.ndarray:
    s = motion_samples(motion, times)
    return np.column_stack((s["xy"], s["yaw"]))


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

def rotation(angle: float) -> np.ndarray:
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def acceleration_cases(book: Book) -> None:
    slug = "socnavbench_robot_acceleration"
    run = lambda *a, **k: book.trajectory_case(slug, *a, **k)  # noqa: E731
    for sid, scenario in sc.POSITION_SCENARIOS.items():
        for step, label in RATES:
            times, traj = sampled(scenario.robot, step)
            run(f"{sid.lower()}_{label}_phase0", f"{sid} robot trajectory, {label}, phase 0", "advertised", traj,
                step / 1e9, extra={"timestamps_ns": times, "motion": f"{sid} robot"})
    for step in (50_000_000, 100_000_000, 10_000_000):
        times = [k * step for k in range(21)]
        traj = np.asarray([(1.2 * (t / 1e9) + 0.15 * (t / 1e9) ** 2, 2.0, 0.0) for t in times])
        run(f"quadratic_straight_h{step}", "x = 1.2t + 0.15t^2: physical acceleration (0.3, 0)", "advertised", traj,
            step / 1e9, extra={"timestamps_ns": times, "motion": "x=1.2t+0.15t^2, y=2"})
    run("stationary_n10", "stationary motion", "advertised", np.tile([[3.0, 4.0, 0.5]], (10, 1)), 0.05)
    base = np.asarray([(0.15 * (k * 0.1) ** 2, 2.0, 0.0) for k in range(8)])
    run("quadratic_n8", "reference for heading/translation/rotation comparisons", "advertised", base, 0.1)
    headings = base.copy()
    headings[:, 2] = np.linspace(-3.0, 3.0, 8)
    run("heading_values_changed", "heading column differs from quadratic_n8 (dropped by the wrapper)", "advertised",
        headings, 0.1)
    moved = base.copy()
    moved[:, 0] += 100.0
    moved[:, 1] -= 50.0
    run("quadratic_n8_translated", "translation by (+100, -50) m", "advertised", moved, 0.1)
    rotated = base.copy()
    rotated[:, :2] = base[:, :2] @ rotation(0.7).T
    run("quadratic_n8_rotated", "rotation by 0.7 rad about the origin", "advertised", rotated, 0.1)
    far = base.copy()
    far[:, 0] += 1.0e4
    run("quadratic_n8_far_origin", "float64 cancellation at 1e4 m coordinates", "advertised", far, 0.1)
    for n in (3, 2):
        run(f"short_n{n}", f"{n} samples: output length N-2 clipped at zero", "advertised", base[:n], 0.1)
    run("short_n1", "one sample: squeeze removes the time axis", "outside_release_domain", base[:1], 0.1)
    run("empty_n0", "zero samples", "outside_release_domain", np.zeros((0, 3)), 0.1)
    bad = base.copy()
    bad[3, 0] = float("nan")
    run("nonfinite_position", "NaN position propagates", "outside_release_domain", bad, 0.1)
    for step in (10_000_000, 50_000_000):
        times, traj = sampled(sc.ARC, step)
        run(f"p05_arc_float32_storage_h{step}", "native Trajectory float32 storage (storage semantics diagnostic)",
            "semantic_diagnostic", traj, step / 1e9, dtype=np.float32,
            extra={"timestamps_ns": times, "motion": "P05 robot arc", "compare_to": "float64 storage of same motion"})
    times, traj = sampled(sc.ARC, 50_000_000)
    run("p05_arc_float64_storage_h50000000", "float64 counterpart of p05_arc_float32_storage_h50000000", "advertised",
        traj, 0.05, extra={"timestamps_ns": times, "motion": "P05 robot arc"})


def path_length_cases(book: Book) -> None:
    slug = "socnavbench_path_length"
    run = lambda *a, **k: book.trajectory_case(slug, *a, **k)  # noqa: E731
    for sid, scenario in sc.POSITION_SCENARIOS.items():
        for step, label in RATES:
            times, traj = sampled(scenario.robot, step)
            run(f"{sid.lower()}_{label}_phase0", f"{sid} robot trajectory, {label}, phase 0", "advertised", traj,
                step / 1e9, extra={"timestamps_ns": times, "motion": f"{sid} robot"})
    xyh = lambda pts: np.asarray(pts, dtype=np.float64)  # noqa: E731
    run("straight_3pt", "(0,0)->(1,0)->(2,0)", "advertised", xyh([(0, 0, 0), (1, 0, 0), (2, 0, 0)]), 0.1)
    detour = xyh([(1, 1, 0), (2, 2, 0), (3, 1, 0)])
    run("detour_3pt", "(1,1)->(2,2)->(3,1): 2 sqrt 2", "advertised", detour, 0.1)
    changed = detour.copy()
    changed[:, 2] = [0.3, -1.0, 2.0]
    run("detour_3pt_heading_changed", "heading column differs from detour_3pt (dropped by the wrapper)", "advertised",
        changed, 0.1)
    run("detour_3pt_translated", "detour translated by (+10, -7)", "advertised", detour + [10.0, -7.0, 0.0], 0.1)
    run("stationary_n10", "stationary robot", "advertised", np.tile([[2.0, 2.0, 0.0]], (10, 1)), 0.05)
    run("short_n2", "two samples", "advertised", xyh([(0, 0, 0), (3, 4, 0)]), 0.1)
    far = np.column_stack((1.0e6 + np.linspace(0.0, 2.0, 11), np.zeros(11), np.zeros(11)))
    run("straight_11pt_far_origin_x1e6", "straight 2 m path at x = 1e6 m (float64 cancellation)", "advertised", far, 0.1)
    run("short_n1", "one sample: squeeze removes the time axis before [:, :-1]", "outside_release_domain",
        xyh([(2, 2, 0)]), 0.1)
    run("empty_n0", "zero samples", "outside_release_domain", np.zeros((0, 3)), 0.1)
    run("nonfinite_position", "NaN position", "outside_release_domain", xyh([(0, 0, 0), (float("nan"), 0, 0), (2, 0, 0)]),
        0.1)
    times, traj = sampled(sc.ARC, 10_000_000)
    run("p05_float32_storage_100hz", "native Trajectory float32 storage; float64 counterpart p05_100hz_phase0",
        "semantic_diagnostic", traj, 0.01, dtype=np.float32, extra={"timestamps_ns": times, "motion": "P05 robot arc"})
    # Cost-function layer (relation between metrics_sim_utils.path_length and cost_functions.path_length).
    fn = book.api["cost"]["path_length"]
    for case_id, purpose, traj in (
        ("cost_function_detour_3col", "cost_functions.path_length on the three-column detour (drops heading itself)",
         detour),
        ("cost_function_single_point", "cost_functions.path_length on one (1,3) sample: 0.0 (the wrapper raises)",
         xyh([(2, 2, 0)])),
    ):
        book.cases[slug].append(case(slug, case_id, purpose, "semantic_diagnostic",
                                     "cost_function:cost_functions.path_length",
                                     {"trajectory": listify(traj), "trajectory_columns": 3},
                                     execute(fn, np.asarray(traj, dtype=np.float64))))


def cpd_cases(book: Book) -> None:
    for sid, scenario in sc.POSITION_SCENARIOS.items():
        for step, label in RATES:
            times = grid_ns(step)
            book.cpd_case(f"{sid.lower()}_{label}_phase0", f"{sid} {scenario.description}, {label}, phase 0 (min centre "
                          "distance 0.8 m)", "advertised", times, step / 1e9, motion_xyh(scenario.robot, times),
                          [ped("ped_0", motion_xyh(scenario.person, times))], extra={"scenario": sid})
    times = grid_ns(100_000_000)
    book.cpd_case("multiple_pedestrians_10hz", "P01 robot with three pedestrians (overtaking y=2.55, static (4.8,1.45), "
                  "opposing y=2.9)", "advertised", times, 0.1, motion_xyh(sc.ROBOT_P01, times),
                  [ped("ped_0", motion_xyh(sc.linear(1.6, 2.55, 0.8, 0.0), times)),
                   ped("ped_1", motion_xyh(sc.linear(4.8, 1.45, 0.0, 0.0), times)),
                   ped("ped_2", motion_xyh(sc.linear(9.6, 2.9, -1.2, 0.0), times))])
    _, person, _, _ = encounter("opposing", 0.20)
    book.cpd_case("stationary_robot_10hz", "stationary robot at (4.8, 2.0), P01 person passes (min centre 0.8 m)",
                  "advertised", times, 0.1, motion_xyh(sc.linear(4.8, 2.0, 0.0, 0.0), times),
                  [ped("ped_0", motion_xyh(person, times))])
    one = [4_000_000_000]
    book.cpd_case("single_sample", "one step (P01 at t=4 s)", "advertised", one, 0.1, motion_xyh(sc.ROBOT_P01, one),
                  [ped("ped_0", motion_xyh(sc.POSITION_SCENARIOS["P01"].person, one))])
    ts = [0, 100_000_000, 200_000_000]
    robot3 = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    book.cpd_case("coincident_centres", "pedestrian centre equals robot centre at step 1", "advertised", ts, 0.1, robot3,
                  [ped("ped_0", [[0.0, 2.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.5, 0.0]])])
    book.cpd_case("no_pedestrians_10hz", "no pedestrian at any step: carry-forward of the zero-initialised array",
                  "advertised", times, 0.1, motion_xyh(sc.ROBOT_P01, times), [])
    # Presence changes (not representable with complete synchronized tracks).
    p01 = motion_xyh(sc.POSITION_SCENARIOS["P01"].person, times)
    mid = [not (30 <= k <= 45) for k in range(len(times))]
    book.cpd_case("pedestrian_absent_mid_episode", "P01 pedestrian absent at steps 30-45: previous value carried",
                  "outside_release_domain", times, 0.1, motion_xyh(sc.ROBOT_P01, times), [ped("ped_0", p01, mid)])
    first = [k >= 5 for k in range(len(times))]
    book.cpd_case("pedestrian_absent_first_steps", "P01 pedestrian absent at steps 0-4: cpd[0] = cpd[-1] of the "
                  "zero-initialised array", "outside_release_domain", times, 0.1, motion_xyh(sc.ROBOT_P01, times),
                  [ped("ped_0", p01, first)])
    other = motion_xyh(sc.linear(4.8, 0.8, 0.0, 0.0), times)
    alternating = [k % 2 == 0 for k in range(len(times))]
    book.cpd_case("pedestrians_alternating_presence", "two pedestrians present on alternate steps",
                  "outside_release_domain", times, 0.1, motion_xyh(sc.ROBOT_P01, times),
                  [ped("ped_0", p01, alternating), ped("ped_1", other, [not a for a in alternating])])
    nan_ped = np.asarray([[0.0, 2.0, 0.0], [float("nan"), 0.5, 0.0], [2.0, 1.5, 0.0]])
    book.cpd_case("nonfinite_position", "NaN pedestrian x at step 1", "outside_release_domain", ts, 0.1, robot3,
                  [ped("ped_0", nan_ped)])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socnavbench-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    api = load(args.socnavbench_root)
    geometry = check_geometry()
    book = Book(api)
    acceleration_cases(book)
    path_length_cases(book)
    cpd_cases(book)
    generator = generator_record(Path(__file__), ROOT)
    generator["extra_common_module"] = {"path": "dev/upstream_harness/harness_extra.py",
                                        "sha256": sha256_file(HERE / "harness_extra.py")}
    generator["pandas_version"] = pd.__version__
    generator["release_modules_imported"] = release_modules_imported()
    generator["analytic_inputs"] = geometry
    upstream = {
        "repository": REPOSITORY,
        "commit": COMMIT,
        "files": api["records"],
        "execution_scope": "AST-extracted pinned episode-score wrappers, cost function, Trajectory accessors, "
                           "SimState getters and sim_states_to_dataframe, with simulator substitutes",
        "substitutes": SUBSTITUTE_NOTE,
    }
    for slug, cases in book.cases.items():
        path = args.output_dir / slug / "golden.json"
        write_document(path, generator, upstream, cases)
        print(f"{path}: {len(cases)} cases ({sum(c['domain'] == 'advertised' for c in cases)} advertised)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
