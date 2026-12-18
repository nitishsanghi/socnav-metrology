"""Adapters for the benchmarks added in 0.2 (CrowdNav, CrowdNav++, iGibson, SRPB).

Each adapter reshapes validated channels into the native call of a port and
labels the result. Where a benchmark consumes a quantity that a trajectory does
not store (a commanded action, a pedestrian's stored velocity, an episode goal
or length), the adapter derives it by a declared, parameterised rule that
matches the benchmark's own step model; the rule is part of the profile record
and of the reporting signature. Nothing is interpolated, filtered or clipped.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .adapters import AdapterOutput
from .metrics import crowdnav, crowdnav_pp, igibson, srpb
from .models import Diagnostic, Episode

UNREACHABLE_GOAL_OFFSET_M = 1.0e6


def _step_seconds(episode: Episode) -> float:
    steps = np.diff(np.asarray(episode.robot.timestamps_ns, dtype=np.int64))
    return int(steps[0]) / 1e9


def _duration_seconds(episode: Episode) -> float:
    t = np.asarray(episode.robot.timestamps_ns, dtype=np.int64)
    return int(t[-1] - t[0]) / 1e9


def _goal(episode: Episode, policy: str) -> np.ndarray:
    xy = np.asarray(episode.robot.xy_m, dtype=np.float64)
    if policy == "endpoint":
        return xy[-1].copy()
    if policy == "explicit":
        return np.asarray(episode.robot.goal_xy_m, dtype=np.float64)
    if policy == "unreachable":
        return xy[0] + np.array([UNREACHABLE_GOAL_OFFSET_M, UNREACHABLE_GOAL_OFFSET_M])
    raise ValueError(f"unknown goal policy {policy!r}")


def _domain_failure(episode: Episode, exc: Exception, kind: str, channel: str, aggregation: str) -> AdapterOutput:
    code = getattr(exc, "code", type(exc).__name__)
    return AdapterOutput(None, kind, None, {}, channel, aggregation, status="unsupported",
                         diagnostics=(Diagnostic(f"outside_native_domain:{code}", str(exc), episode.episode_id),))


# ---------------------------------------------------------------------------
# CrowdNav (vita-epfl/CrowdNav 20d6780)
# ---------------------------------------------------------------------------


def crowdnav_inputs(episode: Episode, params: Mapping[str, Any]) -> dict[str, Any]:
    """Map a recorded episode to CrowdNav's step inputs.

    * time step: the sampling interval;
    * robot commanded action for step k (holonomic ActionXY): (p[k+1] - p[k]) / h,
      the velocity that CrowdNav's constant-velocity step turns into the next sample;
    * pedestrian stored velocity at step k: (p[k] - p[k-1]) / h and 0 at k = 0,
      which is what CrowdNav stores after moving a human by its last action;
    * time limit: ``time_limit_s`` (int seconds; timeout fires at time_limit - 1 s);
    * goal: ``goal_policy`` (``unreachable`` evaluates the whole recording).
    """

    h = _step_seconds(episode)
    robot_xy = np.asarray(episode.robot.xy_m, dtype=np.float64)
    action = np.diff(robot_xy, axis=0) / h
    humans_xy, humans_v, radii = [], [], []
    for human in episode.humans:
        xy = np.asarray(human.xy_m, dtype=np.float64)
        velocity = np.zeros_like(xy)
        velocity[1:] = np.diff(xy, axis=0) / h
        humans_xy.append(xy)
        humans_v.append(velocity)
        radii.append(float(human.radius_m))
    limit = params.get("time_limit_s", "recording")
    time_limit = int(math.floor(_duration_seconds(episode))) if limit == "recording" else int(limit)
    return {
        "robot_xy": robot_xy, "robot_action": action, "human_xy": humans_xy, "human_vxy": humans_v,
        "robot_radius": float(episode.robot.radius_m), "human_radius": radii,
        "goal_xy": _goal(episode, str(params["goal_policy"])), "time_step": h,
        "discomfort_dist": float(params["discomfort_dist_m"]), "time_limit": time_limit,
        "kinematics": crowdnav.HOLONOMIC,
    }


class ReplayStepError(ValueError):
    """The requested replay step is not an integer multiple of the logging interval."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def replay_episode(episode: Episode, params: Mapping[str, Any]) -> Episode:
    """``replay_step_s`` = ``log`` (default) replays at the logging interval; a number thins the log to that step.

    Thinning keeps samples 0, k, 2k, ... with k = step / interval, which must be a whole number (R4 variant)."""

    step = params.get("replay_step_s", "log")
    if step == "log":
        return episode
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step <= 0:
        raise ReplayStepError("invalid_replay_step", f"replay_step_s must be 'log' or a positive number, got {step!r}")
    interval = _step_seconds(episode)
    ratio = float(step) / interval
    stride = int(round(ratio))
    if stride < 1 or abs(ratio - stride) > 1e-9:
        raise ReplayStepError("replay_step_not_multiple",
                              f"replay step {step} s is not a whole multiple of the logging interval {interval} s")
    if stride == 1:
        return episode

    def thin(track):
        if track is None:
            return None
        fields = {name: (None if getattr(track, name) is None else np.asarray(getattr(track, name))[::stride])
                  for name in ("timestamps_ns", "xy_m", "yaw_rad", "linear_vel_mps", "velocity_xy_mps")}
        return dataclasses.replace(track, **fields)

    return dataclasses.replace(episode, robot=thin(episode.robot), humans=tuple(thin(h) for h in episode.humans))


def _crowdnav(episode: Episode, params: Mapping[str, Any], native_fn, summary_keys: dict[str, str],
              kind: str) -> AdapterOutput:
    try:
        episode = replay_episode(episode, params)
        trace = crowdnav.simulate_episode(**crowdnav_inputs(episode, params))
        native = native_fn([trace])
    except (crowdnav.CrowdNavDomainError, ReplayStepError) as exc:
        return _domain_failure(episode, exc, kind, "position (derived commanded action and stored velocity)",
                               "episode replay")
    summaries = {name: native[key] for name, key in summary_keys.items()}
    return AdapterOutput(native, kind, None, summaries, "position (derived commanded action and stored velocity)",
                         "episode replay (explorer layer, one episode)")


def crowdnav_collision(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _crowdnav(episode, params, crowdnav.collision_native,
                     {"collision": "collision", "collision_rate": "collision_rate"}, "mapping")


def crowdnav_danger_frequency(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _crowdnav(episode, params, crowdnav.danger_frequency_native,
                     {"frequency": "frequency", "too_close": "too_close"}, "mapping")


def crowdnav_danger_min_separation(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _crowdnav(episode, params, crowdnav.danger_min_separation_native,
                     {"average_min_dist": "average_min_dist"}, "mapping")


def crowdnav_success_nav_time(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _crowdnav(episode, params, crowdnav.success_nav_time_native,
                     {"success_rate": "success_rate", "avg_nav_time_s": "avg_nav_time_s"}, "mapping")


# ---------------------------------------------------------------------------
# iGibson Social Nav (StanfordVL/iGibson cvpr21_challenge c1bc8e8)
# ---------------------------------------------------------------------------


def igibson_inputs(episode: Episode, params: Mapping[str, Any]) -> dict[str, Any]:
    """Sample 0 is the state after reset; sample k the state after action step k.

    ``max_step`` = ``recording`` sets the episode length to the recorded steps
    (N - 1), so the episode ends with the recording; ``challenge`` keeps 500.
    """

    robot_xy = np.asarray(episode.robot.xy_m, dtype=np.float64)
    max_step = params.get("max_step", "recording")
    return {
        "robot_xy": robot_xy,
        "pedestrians_xy": [np.asarray(h.xy_m, dtype=np.float64) for h in episode.humans],
        "goal_xy": _goal(episode, str(params["goal_policy"])),
        "max_step": (len(robot_xy) - 1 if max_step == "recording"
                     else igibson.NATIVE_PARAMETERS["max_step"] if max_step == "challenge" else int(max_step)),  # R6
        "dist_tol": float(params["dist_tol_m"]),
        "orca_radius": float(params["orca_radius_m"]),
        "pedestrian_collision_threshold": float(params["pedestrian_collision_threshold_m"]),
    }


def _igibson(episode: Episode, params: Mapping[str, Any], native_fn, summary_keys: dict[str, str]) -> AdapterOutput:
    try:
        episode = replay_episode(episode, params)
    except ReplayStepError as exc:
        return _domain_failure(episode, exc, "mapping", "position", "episode replay")
    inputs = igibson_inputs(episode, params)
    robot_xy, peds, goal = inputs.pop("robot_xy"), inputs.pop("pedestrians_xy"), inputs.pop("goal_xy")
    try:
        status, reasons = igibson.validate_inputs(robot_xy, peds, goal, **inputs)
    except ValueError as exc:
        return _domain_failure(episode, exc, "mapping", "position", "episode replay")
    if status != "ok":  # e.g. no pedestrians: SocialNavRandomTask always instantiates at least one
        return AdapterOutput(None, "mapping", None, {}, "position", "episode replay", status=status,
                             diagnostics=(Diagnostic(f"outside_native_domain:{status}", "; ".join(reasons),
                                                     episode.episode_id),))
    native = native_fn(robot_xy, peds, goal, **inputs)
    summaries = {name: native[key] for name, key in summary_keys.items()}
    return AdapterOutput(native, "mapping", None, summaries, "position", "episode replay (info at termination)")


def igibson_personal_space_violation_steps(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _igibson(episode, params, igibson.personal_space_violation_steps_native,
                    {"violation_steps": "personal_space_violation_steps"})


def igibson_psc(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _igibson(episode, params, igibson.psc_native, {"psc": "psc"})


def igibson_success(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _igibson(episode, params, igibson.success_native, {"success": "success"})


def igibson_pedestrian_collision(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _igibson(episode, params, igibson.pedestrian_collision_native, {"collision_step": "collision_step"})


# ---------------------------------------------------------------------------
# CrowdNav++ (Shuijing725/CrowdNav_Prediction_AttnGraph 3907731)
# ---------------------------------------------------------------------------


def crowdnav_pp_run(episode: Episode, params: Mapping[str, Any]) -> tuple[Any, np.ndarray]:
    """Replay a recorded episode with CrowdNav++'s per-step scoring.

    People's future positions come from later samples of their own tracks at
    CrowdNav++'s native stride ``int(pred_timestep // time_step)``. With
    ``time_limit_s`` = ``recording`` the time limit is the largest integer that
    keeps every scored step's future window inside the recording, so timeouts
    end the replay before the tracks run out; ``goal_policy`` = ``unreachable``
    replays until that timeout.
    """

    h = _step_seconds(episode)
    pred_timestep = params.get("pred_timestep_s", 0.25)
    if isinstance(pred_timestep, bool) or not isinstance(pred_timestep, (int, float)) or not math.isfinite(pred_timestep) \
            or pred_timestep <= 0:
        raise crowdnav_pp.CrowdNavPPDomainError("invalid_pred_timestep",
                                                f"pred_timestep_s must be a positive finite number, got {pred_timestep!r}")
    base = crowdnav_pp.CrowdNavPPParams(time_step=h, pred_timestep=float(pred_timestep))
    if base.pred_interval < 1:
        raise crowdnav_pp.CrowdNavPPDomainError(
            "pred_interval_zero", f"int(pred_timestep // time_step) = int({base.pred_timestep} // {h}) is 0; upstream "
            "raises for sampling intervals longer than its prediction step (set pred_timestep_s >= the interval)")
    horizon = base.buffer_len * h
    limit = params.get("time_limit_s", "recording")
    robot_xy = np.asarray(episode.robot.xy_m, dtype=np.float64)
    # Zero people is an advertised upstream input (fixture no_humans): pass an empty (0, N, 2) array.
    people = (np.stack([np.asarray(hm.xy_m, dtype=np.float64) for hm in episode.humans]) if episode.humans
              else np.zeros((0, len(robot_xy), 2), dtype=np.float64))
    radii = [float(hm.radius_m) for hm in episode.humans]
    goal = _goal(episode, str(params["goal_policy"]))
    if limit == "recording":
        # The largest whole-second limit whose scored steps all keep their future window inside the recording (R5):
        # timeout fires at time_limit - 1 s, so floor(duration - horizon) + 1 usually fits; fall back if it does not.
        base_limit = int(math.floor(_duration_seconds(episode) - horizon))
        candidates = [base_limit + 1, base_limit]
    else:
        candidates = [int(limit)]
    for index, time_limit in enumerate(candidates):
        run_params = crowdnav_pp.CrowdNavPPParams(time_step=h, time_limit=time_limit, pred_timestep=float(pred_timestep),
                                                   robot_radius=float(episode.robot.radius_m),
                                                   humans_config_radius=float(params["humans_config_radius_m"]))
        try:
            trace = crowdnav_pp.simulate_episode(robot_xy, goal, people, radii, run_params, strict=True)
        except crowdnav_pp.CrowdNavPPDomainError as exc:
            if index + 1 < len(candidates) and getattr(exc, "code", "") in {"future_window_exhausted", "no_terminal_event"}:
                continue
            raise
        return trace, robot_xy
    raise AssertionError("unreachable")


def _crowdnav_pp(episode: Episode, params: Mapping[str, Any], scorer, summary_keys: dict[str, str]) -> AdapterOutput:
    try:
        trace, robot_xy = crowdnav_pp_run(episode, params)
        native = scorer(trace, robot_xy)
    except crowdnav_pp.CrowdNavPPDomainError as exc:
        return _domain_failure(episode, exc, "mapping", "position (people's future positions from their tracks)",
                               "episode replay")
    summaries = {name: native[key] for name, key in summary_keys.items()}
    return AdapterOutput(native, "mapping", None, summaries, "position (people's future positions from their tracks)",
                         "episode replay (evaluation layer, one episode)")


def crowdnav_pp_episode_outcome(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _crowdnav_pp(episode, params, lambda trace, _: crowdnav_pp.episode_outcome(trace),
                        {"collision": "collision", "success": "success"})


def crowdnav_pp_intrusion_ratio(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _crowdnav_pp(episode, params, lambda trace, _: crowdnav_pp.intrusion_ratio(trace),
                        {"intrusion_ratio_percent": "intrusion_ratio_percent", "intrusion_steps": "intrusion_steps"})


def crowdnav_pp_social_distance_during_intrusions(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _crowdnav_pp(episode, params, lambda trace, _: crowdnav_pp.social_distance_during_intrusions(trace),
                        {"mean_m": "mean_m"})


def crowdnav_pp_navigation_time(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _crowdnav_pp(episode, params, lambda trace, _: crowdnav_pp.navigation_time(trace),
                        {"recorded_time_s": "recorded_time_s"})


def crowdnav_pp_path_length(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    def score(trace, robot_xy):
        value = crowdnav_pp.evaluation_path_length(robot_xy, trace, None, str(params["accumulator"]))
        return {"path_length_m": value, "next_reset": "terminal sample (zero jump)"}
    return _crowdnav_pp(episode, params, score, {"path_length_m": "path_length_m"})


# ---------------------------------------------------------------------------
# SRPB (rayvburn/srpb 92db40f; social_nav_utils 2da2502; people_msgs_utils 754340d)
# ---------------------------------------------------------------------------


def _seconds(episode: Episode) -> list[float]:
    return (np.asarray(episode.robot.timestamps_ns, dtype=np.int64) / 1e9).tolist()


# Below this derived speed a track counts as stationary when deriving heading: numpy.gradient over
# float timestamps leaves round-off velocities (~1e-15 m/s) on exactly constant positions.
STATIONARY_SPEED_MPS = 1e-9


def derived_velocity(xy: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """World-frame velocity from positions: central differences inside, one-sided at the ends (numpy.gradient)."""

    if len(xy) < 2:
        return np.zeros_like(xy)
    return np.column_stack([np.gradient(xy[:, 0], t_s), np.gradient(xy[:, 1], t_s)])


def windowed_velocity(xy: np.ndarray, t_s: np.ndarray, window_s: float) -> np.ndarray:
    """Velocity as the difference over +-window_s (k = round(window / interval) samples; one-sided at the ends)."""

    n = len(xy)
    k = max(1, int(round(window_s / float(np.median(np.diff(t_s)))))) if n > 1 else 1
    lo = np.clip(np.arange(n) - k, 0, n - 1)
    hi = np.clip(np.arange(n) + k, 0, n - 1)
    dt = (t_s[hi] - t_s[lo])[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(dt > 0, (xy[hi] - xy[lo]) / np.where(dt > 0, dt, 1.0), 0.0)


def srpb_people(episode: Episode, velocity_window_s: float = 0.0) -> list[srpb.PersonRow]:
    """People-log rows: position, velocity derived from positions, heading = direction of that velocity
    (the tracker's orientation; 0 while stationary), zero pose covariance.

    ``velocity_window_s`` = 0 uses neighbouring samples (central differences, the release rule); a positive value
    differences over +-window, a stand-in for a smoothing people tracker (R3 variant)."""

    t_s = np.asarray(episode.robot.timestamps_ns, dtype=np.int64) / 1e9
    rows = []
    for human in episode.humans:
        xy = np.asarray(human.xy_m, dtype=np.float64)
        v = derived_velocity(xy, t_s) if velocity_window_s <= 0 else windowed_velocity(xy, t_s, velocity_window_s)
        yaw = np.where(np.hypot(v[:, 0], v[:, 1]) > STATIONARY_SPEED_MPS, np.arctan2(v[:, 1], v[:, 0]), 0.0)
        rows.extend(srpb.PersonRow(float(t), float(x), float(y), float(a), float(vx), float(vy))
                    for t, (x, y), a, (vx, vy) in zip(t_s, xy, yaw, v, strict=True))
    rows.sort(key=lambda row: row.t)
    return rows


def srpb_personal_space_intrusion(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    try:
        native = srpb.personal_space_intrusion_native(
            _seconds(episode), episode.robot.xy_m,
            srpb_people(episode, float(params.get("person_velocity_window_s", 0.0))),
            float(params["personal_space_threshold"]))
    except srpb.UpstreamIndeterminate as exc:
        return _domain_failure(episode, exc, "list", "position (people velocity and heading derived)",
                               "time-normalised Gaussian intrusion")
    summaries = {"intrusion_percent": native[0], "min_percent": native[1], "max_percent": native[2],
                 "violations_percent": native[3]}
    return AdapterOutput(native, "list", [4], summaries, "position (people velocity and heading derived)",
                         "time-normalised Gaussian intrusion")


def srpb_velocity_smoothness(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    t_s = np.asarray(episode.robot.timestamps_ns, dtype=np.int64) / 1e9
    v = derived_velocity(np.asarray(episode.robot.xy_m, dtype=np.float64), t_s)
    yaw = np.asarray(episode.robot.yaw_rad, dtype=np.float64)
    body_vx = np.cos(yaw) * v[:, 0] + np.sin(yaw) * v[:, 1]
    body_vy = -np.sin(yaw) * v[:, 0] + np.cos(yaw) * v[:, 1]
    value = srpb.velocity_smoothness_native(t_s.tolist(), body_vx.tolist(), body_vy.tolist())
    return AdapterOutput(value, "scalar_float64", [], {"value": value}, "position (body-frame velocity derived)",
                         "mean |dv|/dt over steps")


def srpb_heading_change_smoothness(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    t_s = np.asarray(episode.robot.timestamps_ns, dtype=np.int64) / 1e9
    yaw = np.unwrap(np.asarray(episode.robot.yaw_rad, dtype=np.float64))
    rate = np.gradient(yaw, t_s) if len(yaw) >= 2 else np.zeros_like(yaw)
    value = srpb.heading_change_smoothness_native(t_s.tolist(), rate.tolist())
    return AdapterOutput(value, "scalar_float64", [], {"value": value}, "heading (angular velocity derived)",
                         "mean |d omega|/dt over steps")


def srpb_cumulative_heading_change(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    value = srpb.cumulative_heading_change_native(_seconds(episode), np.asarray(episode.robot.yaw_rad).tolist())
    return AdapterOutput(value, "scalar_float64", [], {"value": value}, "heading", "sum of |wrapped heading steps|")


def srpb_path_linear_length(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    value = srpb.path_linear_length_native(_seconds(episode), episode.robot.xy_m)
    return AdapterOutput(value, "scalar_float64", [], {"value": value}, "position", "sum of step lengths")


def srpb_motion_efficiency(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    value = srpb.motion_efficiency_native(_seconds(episode))
    return AdapterOutput(value, "scalar_float64", [], {"value": value}, "timestamps", "last minus first stamp")


def srpb_goal_reached(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    goal = _goal(episode, str(params["goal_policy"]))
    goal_yaw = (float(episode.robot.goal_yaw_rad) if params["goal_policy"] == "explicit"
                else float(np.asarray(episode.robot.yaw_rad)[-1]))
    native = srpb.goal_reached_native(_seconds(episode), episode.robot.xy_m, np.asarray(episode.robot.yaw_rad).tolist(),
                                      goal, goal_yaw)
    return AdapterOutput(native, "list", [3], {"value": native[0]}, "position and heading", "final-sample test")


# ---------------------------------------------------------------------------
# Extra HuNavSim (35c2d81) and SocNavBench (2724ea85) scores added in 0.2
# ---------------------------------------------------------------------------

from .metrics import hunav, socnavbench  # noqa: E402


def _speed_and_heading(track, t_s: np.ndarray, use_supplied_heading: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Supplied linear speed and heading when present; otherwise |v| and atan2(v) of the derived velocity."""

    xy = np.asarray(track.xy_m, dtype=np.float64)
    velocity = derived_velocity(xy, t_s)
    # Derived speeds are rounded to 1e-9 m/s: round-off of numpy.gradient must not break
    # exact speed ties, which HuNavSim's collision blame treats specially (equal speeds count no contact).
    speed = (np.asarray(track.linear_vel_mps, dtype=np.float64) if track.linear_vel_mps is not None
             else np.round(np.hypot(velocity[:, 0], velocity[:, 1]), 9))
    if use_supplied_heading and track.yaw_rad is not None:
        heading = np.asarray(track.yaw_rad, dtype=np.float64)
    else:
        heading = np.where(np.hypot(velocity[:, 0], velocity[:, 1]) > STATIONARY_SPEED_MPS,
                           np.arctan2(velocity[:, 1], velocity[:, 0]), 0.0)
    return speed, heading


def _hunav_space(episode: Episode, band: str) -> AdapterOutput:
    people = [(np.asarray(h.xy_m, dtype=np.float64), float(h.radius_m)) for h in episode.humans]
    native = hunav.space_intrusions_native(episode.robot.xy_m, float(episode.robot.radius_m), people, band)
    return AdapterOutput(native, "heterogeneous_list", {"outer_length": 2}, {"percentage": native[0]},
                         "position and radius", "percentage of samples with the closest edge clearance in the band")


def hunav_intimate_space_intrusions(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _hunav_space(episode, "intimate")


def hunav_personal_space_intrusions(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _hunav_space(episode, "personal")


def hunav_social_space_intrusions(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _hunav_space(episode, "social")


def _hunav_collision(episode: Episode, native_fn) -> AdapterOutput:
    t_s = np.asarray(episode.robot.timestamps_ns, dtype=np.int64) / 1e9
    robot_speed, robot_yaw = _speed_and_heading(episode.robot, t_s)
    people = []
    for human in episode.humans:
        speed, heading = _speed_and_heading(human, t_s)
        people.append((np.asarray(human.xy_m, dtype=np.float64), heading, speed, float(human.radius_m)))
    native = native_fn(np.asarray(episode.robot.xy_m, dtype=np.float64), robot_yaw, robot_speed,
                       float(episode.robot.radius_m), people)
    return AdapterOutput(native, "heterogeneous_list", {"outer_length": 2}, {"count": native[0]},
                         "position, radius, heading and speed (derived when not supplied)",
                         "count of (sample, person) contacts attributed by the upstream rule")


def hunav_robot_on_person_collision(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _hunav_collision(episode, hunav.robot_on_person_collision_native)


def hunav_person_on_robot_collision(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    return _hunav_collision(episode, hunav.person_on_robot_collision_native)


def hunav_robot_path_length(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    native = hunav.robot_path_length_native(np.asarray(episode.robot.xy_m, dtype=np.float64))
    return AdapterOutput(native, "one_element_list", [1], {"value": native[0]}, "position", "sum of step lengths")


def hunav_cumulative_heading_changes(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    native = hunav.cumulative_heading_changes_native(np.asarray(episode.robot.yaw_rad, dtype=np.float64))
    return AdapterOutput(native, "heterogeneous_list", {"outer_length": 2}, {"value": native[0]}, "heading",
                         "sum of |wrapped heading steps|")


def hunav_avg_acceleration(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    native = hunav.avg_acceleration_native(np.asarray(episode.robot.timestamps_ns, dtype=np.int64),
                                           np.asarray(episode.robot.linear_vel_mps, dtype=np.float64))
    return AdapterOutput(native, "heterogeneous_list", {"outer_length": 2}, {"native_mean": native[0]},
                         "supplied scalar speed and message stamps", "sum |dv/dt| over N-1 steps divided by N")


def socnavbench_closest_pedestrian_distance(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    native = socnavbench.closest_pedestrian_distance_native(
        np.asarray(episode.robot.xy_m, dtype=np.float64), [np.asarray(h.xy_m, dtype=np.float64) for h in episode.humans])
    summary = socnavbench.closest_pedestrian_distance_episode_min(native, None) if episode.humans else None
    return AdapterOutput(native, "array", list(np.shape(native)), {"episode_min": summary},
                         "position (radii not used)", "per-step centre distance; episode minimum added")


def socnavbench_robot_acceleration(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    h = _step_seconds(episode)
    native = socnavbench.robot_acceleration_native(np.asarray(episode.robot.xy_m, dtype=np.float64), h)
    rms = float(np.sqrt(np.mean(np.sum(native**2, axis=1)))) if len(native) else None
    return AdapterOutput(native, "array", list(np.shape(native)), {"vector_acceleration_rms": rms},
                         "position, fixed simulator dt", "(N-2) x 2 vectors; RMS added")


def socnavbench_path_length(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    value = float(socnavbench.episode_path_length_native(np.asarray(episode.robot.xy_m, dtype=np.float64)))
    return AdapterOutput(value, "scalar_float64", [], {"value": value}, "position", "sum of step lengths")
