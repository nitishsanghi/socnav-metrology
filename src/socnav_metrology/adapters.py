"""Adapters from the typed Episode model to each profile's native call.

An adapter only reshapes validated channels into the native input form and
labels the result. It never repairs, interpolates or clips data.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .metrics import hunav, reference, socnavbench
from .models import Diagnostic, Episode


@dataclass(frozen=True)
class AdapterOutput:
    native: Any
    native_kind: str
    native_shape: Any
    summaries: dict[str, Any]
    channel: str
    aggregation: str
    status: str = "ok"
    diagnostics: tuple[Diagnostic, ...] = field(default_factory=tuple)


def _step_seconds(episode: Episode) -> float:
    steps = np.diff(np.asarray(episode.robot.timestamps_ns, dtype=np.int64))
    return int(steps[0]) / 1e9


def _people(episode: Episode) -> list[tuple[np.ndarray, float]]:
    return [(human.xy_m, float(human.radius_m)) for human in episode.humans]


def _no_people(episode: Episode, code: str, message: str, status: str, channel: str, aggregation: str,
               kind: str) -> AdapterOutput:
    return AdapterOutput(
        native=None,
        native_kind=kind,
        native_shape=None,
        summaries={},
        channel=channel,
        aggregation=aggregation,
        status=status,
        diagnostics=(Diagnostic(code, message, episode.episode_id),),
    )


def hunav_avg_overacceleration(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    native = hunav.avg_overacceleration_native(episode)
    return AdapterOutput(
        native=native,
        native_kind="heterogeneous_list",
        native_shape={"outer_length": 2, "elements": ["scalar", {"sequence_length": len(native[1])}]},
        summaries={"native_mean": native[0]},
        channel="supplied_scalar_speed",
        aggregation="native_mean_abs",
    )


def hunav_minimum_distance_to_people(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    if not episode.humans:
        return _no_people(
            episode,
            "upstream_raises_on_empty_people",
            "pinned HuNav minimum_distance_to_people raises ValueError (min() of an empty sequence) when no "
            "person is present; no value is substituted",
            "upstream_error",
            "position_radius",
            "native_min_clipped",
            "one_element_list",
        )
    native = hunav.minimum_distance_to_people_native(episode.robot.xy_m, float(episode.robot.radius_m),
                                                     _people(episode))
    return AdapterOutput(
        native=native,
        native_kind="one_element_list",
        native_shape={"length": 1},
        summaries={"native_min_clearance": native[0]},
        channel="position_radius",
        aggregation="native_min_clipped",
    )


def socnavbench_robot_jerk(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    native = socnavbench.robot_jerk_native(episode.robot.xy_m, _step_seconds(episode))
    return AdapterOutput(
        native=native,
        native_kind="ndarray_float64",
        native_shape=list(native.shape),
        summaries={"vector_jerk_rms": reference.jerk_vector_rms(native) if np.all(np.isfinite(native)) else None},
        channel="position",
        aggregation="native_sequence",
    )


def socnavbench_path_length_ratio(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    goal = None if params["goal_policy"] == "endpoint" else np.asarray(episode.robot.goal_xy_m, dtype=np.float64)
    native = socnavbench.path_length_ratio_native(episode.robot.xy_m, goal)
    return AdapterOutput(
        native=native,
        native_kind="scalar_float64",
        native_shape=[],
        summaries={"native_value": native},
        channel="position",
        aggregation="native_scalar",
    )


def socnavbench_path_irregularity(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    robot = episode.robot
    trajectory = np.column_stack((robot.xy_m, robot.yaw_rad))
    goal = None
    if params["goal_policy"] == "explicit":
        goal = np.asarray([*np.asarray(robot.goal_xy_m, dtype=np.float64), float(robot.goal_yaw_rad)])
    native = socnavbench.path_irregularity_native(trajectory, goal)
    return AdapterOutput(
        native=native,
        native_kind="scalar_float64",
        native_shape=[],
        summaries={"native_value": native},
        channel="position_heading",
        aggregation="native_mean_angle",
    )


def ref_jerk_vector(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    result = reference.jerk_vector(episode.robot.timestamps_ns, episode.robot.xy_m)
    return AdapterOutput(
        native={"jerk_xy_mps3": result.jerk_xy, "stencil_midpoint_ns": result.midpoint_ns},
        native_kind="object",
        native_shape={"jerk_xy_mps3": list(result.jerk_xy.shape)},
        summaries={"vector_jerk_rms": reference.jerk_vector_rms(result.jerk_xy)},
        channel="position",
        aggregation="reference_sequence",
    )


def ref_path_length(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    value = reference.path_length(episode.robot.xy_m)
    return AdapterOutput(value, "scalar_float64", [], {"value": value}, "position", "reference_scalar")


def ref_path_ratio(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
    goal = None if params["denominator"] == "endpoint" else episode.robot.goal_xy_m
    if params["denominator"] == "goal" and (goal is None or np.asarray(goal).shape != (2,)
                                            or not np.all(np.isfinite(np.asarray(goal, dtype=float)))):
        return AdapterOutput(
            None, "scalar_float64", [], {}, "position", "reference_scalar", status="invalid_input",
            diagnostics=(Diagnostic("missing_goal_xy_m", "denominator=goal requires a finite goal_xy_m of shape (2,)",
                                    episode.episode_id, field="goal_xy_m"),),
        )
    value = reference.path_ratio(episode.robot.xy_m, goal)
    if value is None:
        return AdapterOutput(
            None, "scalar_float64", [], {}, "position", "reference_scalar", status="undefined",
            diagnostics=(Diagnostic("zero_displacement", "L/D is undefined when the displacement D is zero",
                                    episode.episode_id),),
        )
    return AdapterOutput(value, "scalar_float64", [], {"value": value}, "position", "reference_scalar")


def _ref_min(function: Any, name: str):
    def adapter(episode: Episode, params: Mapping[str, Any]) -> AdapterOutput:
        if not episode.humans:
            return _no_people(episode, "no_people", f"{name} is undefined without a person", "undefined",
                              "position_radius", "reference_min", "scalar_float64")
        value = function(episode.robot.xy_m, float(episode.robot.radius_m or 0.0), _people(episode),
                         mode=params["mode"], clip=params["clip"])
        return AdapterOutput(value, "scalar_float64", [], {"value": value}, "position_radius", "reference_min")

    return adapter


ref_min_sampled = _ref_min(reference.min_sampled, "ref.min_sampled")
ref_min_segment = _ref_min(reference.min_segment, "ref.min_segment")
