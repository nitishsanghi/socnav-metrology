"""Profile-specific input validation.

Two outcomes are distinguished:

* ``invalid_input`` — the episode violates the public data contract or a
  channel the profile requires is missing, malformed or non-finite;
* ``unsupported`` — the input is valid but outside the profile's declared
  supported domain (for example an irregular grid for a fixed-dt profile).

Nothing is repaired, interpolated or clipped here. Every declared channel must
be finite, including channels a legacy function receives but does not read
(for example robot positions for HuNav's speed-based score, or the heading
column of SocNavBench's path irregularity). This is deliberately stricter than
upstream, which would ignore such values.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .models import AgentTrack, Diagnostic, Episode


ROS_INT32_SECONDS_LIMIT_NS = (2**31) * 1_000_000_000


@dataclass(frozen=True)
class Requirements:
    robot_channels: tuple[str, ...] = ("xy_m",)
    human_channels: tuple[str, ...] = ()
    robot_radius: bool = False
    humans: str = "ignored"  # ignored | optional_synchronized | required_synchronized
    time_grid: str = "strictly_increasing"  # strictly_increasing | exactly_regular
    timestamp_domain: str = "int64"  # int64 | ros_time
    min_samples: int = 1
    goal: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "Requirements":
        raw = dict(record.get("requirements", {}))
        return cls(
            robot_channels=tuple(raw.get("robot_channels", ("xy_m",))),
            human_channels=tuple(raw.get("human_channels", ())),
            robot_radius=bool(raw.get("robot_radius", False)),
            humans=str(raw.get("humans", "ignored")),
            time_grid=str(raw.get("time_grid", "strictly_increasing")),
            timestamp_domain=str(raw.get("timestamp_domain", "int64")),
            min_samples=int(raw.get("min_samples", 1)),
            goal=dict(raw.get("goal", {})),
        )


def _channel(track: AgentTrack, name: str) -> np.ndarray | None:
    return {
        "xy_m": track.xy_m,
        "linear_vel_mps": track.linear_vel_mps,
        "yaw_rad": track.yaw_rad,
        "velocity_xy_mps": track.velocity_xy_mps,
    }.get(name)


def _track_integrity(track: AgentTrack, episode_id: str, channels: tuple[str, ...]) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []

    def add(code: str, message: str, **extra: Any) -> None:
        diagnostics.append(Diagnostic(code=code, message=message, episode_id=episode_id, agent_id=track.agent_id, **extra))

    timestamps = np.asarray(track.timestamps_ns)
    if timestamps.dtype != np.dtype("int64") or timestamps.ndim != 1:
        add("timestamp_dtype", "timestamps_ns must be a one-dimensional signed int64 array", field="timestamps_ns")
        return diagnostics
    n = len(timestamps)
    if n == 0:
        add("empty_track", "track has no samples")
        return diagnostics
    bad = np.flatnonzero(np.diff(timestamps) <= 0)
    for index in bad:
        add("non_increasing_timestamp", "timestamps must be strictly increasing; duplicates are rejected",
            field="timestamps_ns", sample_index=int(index + 1))
    expected_shapes = {"xy_m": (n, 2), "linear_vel_mps": (n,), "yaw_rad": (n,), "velocity_xy_mps": (n, 2)}
    for name in channels:
        value = _channel(track, name)
        if value is None:
            add(f"missing_{name}", f"{name} is required by this profile", field=name)
            continue
        value = np.asarray(value)
        if value.shape != expected_shapes[name]:
            add(f"{name}_shape", f"{name} must have shape {expected_shapes[name]}, got {value.shape}", field=name)
            continue
        nonfinite = np.flatnonzero(~np.all(np.isfinite(value.reshape((n, -1))), axis=1))
        for index in nonfinite:
            add(f"nonfinite_{name}", f"{name} contains a non-finite value", field=name, sample_index=int(index))
    return diagnostics


def _radius(track: AgentTrack, episode_id: str) -> list[Diagnostic]:
    if track.radius_m is None:
        return [Diagnostic("missing_radius_m", "radius_m is required by this profile", episode_id,
                           agent_id=track.agent_id, field="radius_m")]
    radius = float(track.radius_m)
    if not np.isfinite(radius) or radius < 0.0:
        return [Diagnostic("invalid_radius_m", "radius_m must be finite and non-negative", episode_id,
                           agent_id=track.agent_id, field="radius_m")]
    return []


def validate_for_profile(
    episode: Episode, requirements: Requirements, params: Mapping[str, Any] | None = None
) -> tuple[str | None, list[Diagnostic]]:
    """Return (failing status or None, diagnostics)."""

    params = dict(params or {})
    invalid: list[Diagnostic] = []
    robot = episode.robot
    invalid.extend(_track_integrity(robot, episode.episode_id, requirements.robot_channels))
    if requirements.robot_radius:
        invalid.extend(_radius(robot, episode.episode_id))

    use_humans = requirements.humans != "ignored"
    if requirements.humans == "required_synchronized" and not episode.humans:
        # Upstream behavior for empty people is profile-specific and handled by
        # the adapter; this is not a data-contract failure.
        pass
    if use_humans:
        for human in episode.humans:
            array_channels = tuple(c for c in requirements.human_channels if c != "radius_m") or ("xy_m",)
            invalid.extend(_track_integrity(human, episode.episode_id, array_channels))
            if "radius_m" in requirements.human_channels or requirements.robot_radius:
                invalid.extend(_radius(human, episode.episode_id))
            if not np.array_equal(np.asarray(human.timestamps_ns), np.asarray(robot.timestamps_ns)):
                invalid.append(Diagnostic("unsynchronized_tracks",
                                          "profile requires identical robot and person timestamp arrays; "
                                          "no implicit matching or interpolation is performed",
                                          episode.episode_id, agent_id=human.agent_id, field="timestamps_ns"))

    goal_policy = str(params.get("goal_policy", requirements.goal.get("default_policy", "endpoint")))
    if requirements.goal:
        allowed = tuple(requirements.goal.get("policies", ("endpoint",)))
        if goal_policy not in allowed:
            invalid.append(Diagnostic("unknown_goal_policy", f"goal_policy must be one of {list(allowed)}",
                                      episode.episode_id, field="goal_policy"))
        elif goal_policy == "explicit":
            if robot.goal_xy_m is None or not np.all(np.isfinite(np.asarray(robot.goal_xy_m, dtype=float))):
                invalid.append(Diagnostic("missing_goal_xy_m", "explicit goal policy requires finite goal_xy_m",
                                          episode.episode_id, agent_id=robot.agent_id, field="goal_xy_m"))
            elif np.asarray(robot.goal_xy_m).shape != (2,):
                invalid.append(Diagnostic("goal_xy_m_shape",
                                          f"goal_xy_m must have shape (2,), got {np.asarray(robot.goal_xy_m).shape}",
                                          episode.episode_id, agent_id=robot.agent_id, field="goal_xy_m"))
            if requirements.goal.get("explicit_requires_yaw") and (
                robot.goal_yaw_rad is None or not np.isfinite(float(robot.goal_yaw_rad))
            ):
                invalid.append(Diagnostic("missing_goal_yaw_rad",
                                          "the native explicit goal has three elements; goal_yaw_rad is required "
                                          "(its value is not used by the calculation)",
                                          episode.episode_id, agent_id=robot.agent_id, field="goal_yaw_rad"))
    if invalid:
        return "invalid_input", invalid

    unsupported: list[Diagnostic] = []
    timestamps = np.asarray(robot.timestamps_ns, dtype=np.int64)
    if len(timestamps) < requirements.min_samples:
        unsupported.append(Diagnostic("below_minimum_samples",
                                      f"profile supports at least {requirements.min_samples} samples; got {len(timestamps)}",
                                      episode.episode_id, agent_id=robot.agent_id))
    if requirements.time_grid == "exactly_regular" and len(timestamps) >= 2:
        steps = np.diff(timestamps)
        if not np.all(steps == steps[0]):
            unsupported.append(Diagnostic("irregular_time_grid",
                                          "fixed-dt profile requires exactly equal integer-nanosecond steps; "
                                          "resample explicitly with a recorded policy",
                                          episode.episode_id, agent_id=robot.agent_id, field="timestamps_ns"))
    if requirements.timestamp_domain == "ros_time":
        if timestamps.min() < 0 or timestamps.max() >= ROS_INT32_SECONDS_LIMIT_NS:
            unsupported.append(Diagnostic("timestamp_outside_ros_time_domain",
                                          "ROS 2 builtin_interfaces/Time requires 0 <= sec < 2^31; upstream raises "
                                          "outside this domain",
                                          episode.episode_id, agent_id=robot.agent_id, field="timestamps_ns"))
    if unsupported:
        return "unsupported", unsupported
    return None, []
