from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from ..models import Episode


NANOSECONDS_PER_SECOND = 1_000_000_000


@lru_cache(maxsize=4096)
def ros_duration_seconds(step_ns: int) -> float:
    """Seconds as HuNav computes them from a ROS 2 Duration message.

    ``Duration.to_msg`` splits integer nanoseconds with ``divmod`` and HuNav
    evaluates ``float(dur.sec + dur.nanosec / 1e9)``.
    """

    seconds, nanoseconds = divmod(int(step_ns), NANOSECONDS_PER_SECOND)
    return float(seconds + nanoseconds / 1e9)


def avg_overacceleration_native(episode: Episode) -> list[Any]:
    """Port the pinned HuNav avg_overacceleration native return contract.

    Supported inputs have at least two strictly increasing, non-negative
    samples and a supplied scalar linear-speed channel. Validation is performed
    by the public engine before this function is called.
    """

    timestamps = episode.robot.timestamps_ns
    if episode.robot.linear_vel_mps is None:
        raise ValueError("linear_vel_mps is required")
    # Upstream reads message fields as Python floats, so arithmetic is float64
    # even when the supplied array (for example a ROS float32 field) is not.
    speed = np.asarray(episode.robot.linear_vel_mps, dtype=np.float64)

    total: float | np.floating[Any] = 0.0
    sequence: list[float] = [0.0]
    for index in range(len(speed) - 1):
        dv = speed[index + 1] - speed[index]
        dt = ros_duration_seconds(int(timestamps[index + 1]) - int(timestamps[index]))
        if dt != 0.0:
            acceleration = dv / dt
            value = acceleration / dt
            total += np.abs(value)
            sequence.append(float(value))
        else:
            sequence.append(0.0)
    mean = total / len(speed)
    return [float(mean), sequence]


def minimum_distance_to_people_native(
    robot_xy: np.ndarray,
    robot_radius: float,
    people: Sequence[tuple[np.ndarray, float]],
) -> list[float]:
    """Port the pinned HuNav minimum_distance_to_people native contract.

    For every synchronized sample and person, clearance is the centre distance
    minus the robot radius and then the person radius, clipped at zero with
    ``max(d, 0.0)``. The native result is a one-element list. Empty people
    raise ``ValueError`` as the upstream ``min`` does.
    """

    robot_rows = np.asarray(robot_xy, dtype=np.float64).tolist()
    person_rows = [(np.asarray(xy, dtype=np.float64).tolist(), float(radius)) for xy, radius in people]
    robot_radius = float(robot_radius)
    clearances: list[float] = []
    for index, (rx, ry) in enumerate(robot_rows):
        for rows, person_radius in person_rows:
            px, py = rows[index]
            d = math.sqrt((rx - px) ** 2 + (ry - py) ** 2) - robot_radius - person_radius
            clearances.append(max(d, 0.0))
    return [min(clearances)]


# ---------------------------------------------------------------------------
# Additional HuNav scores (pinned hunav_metrics.py at 35c2d81fc0e8). Pure
# functions on supplied arrays; each repeats the upstream Python-float
# operation order. Domain checks belong to the profile/adapter layer.
# ---------------------------------------------------------------------------

# Proxemic bands of indicator_function_space (edge-to-edge clearance, metres).
SPACE_BAND_LIMITS_M = {"intimate": (None, 0.45), "personal": (0.45, 1.2), "social": (1.2, 3.6)}
# collisions(): an edge distance strictly below this value is a contact.
COLLISION_EDGE_THRESHOLD_M = 0.02


def _edge_distance(rx: float, ry: float, px: float, py: float, robot_radius: float, person_radius: float) -> float:
    """Centre distance minus the robot radius, then minus the person radius (upstream agent_distance order)."""

    return math.sqrt((rx - px) ** 2 + (ry - py) ** 2) - robot_radius - person_radius


def in_space_band(clearance: float, band: str) -> bool:
    """Half-open band test: intimate < 0.45 <= personal < 1.2 <= social < 3.6."""

    lower, upper = SPACE_BAND_LIMITS_M[band]
    if lower is None:
        return clearance < upper
    return lower <= clearance < upper


def space_intrusions_native(
    robot_xy: np.ndarray,
    robot_radius: float,
    people: Sequence[tuple[np.ndarray, float]],
    band: str,
) -> list[Any]:
    """Port of space_intrusions and its intimate/personal/social wrappers.

    Per robot sample the running minimum over people of the edge clearance is
    clipped at zero after every person (``max(min(m, d), 0.0)``, starting from
    +inf) and tested against one half-open band. Returns
    ``[percentage, per-sample 0/1 list]`` with percentage ``(count / N) * 100.0``.
    With no person at a sample the clearance stays +inf (never in a band).
    """

    if band not in SPACE_BAND_LIMITS_M:
        raise ValueError(f"unknown band {band!r}")
    robot_rows = np.asarray(robot_xy, dtype=np.float64).tolist()
    person_rows = [(np.asarray(xy, dtype=np.float64).tolist(), float(radius)) for xy, radius in people]
    robot_radius = float(robot_radius)
    flags: list[int] = []
    for index, (rx, ry) in enumerate(robot_rows):
        nearest = math.inf
        for rows, person_radius in person_rows:
            px, py = rows[index]
            nearest = max(min(nearest, _edge_distance(rx, ry, px, py, robot_radius, person_radius)), 0.0)
        flags.append(1 if in_space_band(nearest, band) else 0)
    count = sum(flags)
    return [(count / len(flags)) * 100.0, flags]


def intimate_space_intrusions_native(robot_xy, robot_radius, people) -> list[Any]:
    return space_intrusions_native(robot_xy, robot_radius, people, "intimate")


def personal_space_intrusions_native(robot_xy, robot_radius, people) -> list[Any]:
    return space_intrusions_native(robot_xy, robot_radius, people, "personal")


def social_space_intrusions_native(robot_xy, robot_radius, people) -> list[Any]:
    return space_intrusions_native(robot_xy, robot_radius, people, "social")


def _contact_bearings(rx: float, ry: float, ryaw: float, px: float, py: float, pyaw: float) -> tuple[float, float]:
    """The two angles compared by the upstream attribution rule.

    ``alpha``: robot position expressed in the person's heading frame,
    ``atan2(lateral, forward)``. ``alpha2``: person position in the robot's
    heading frame with the upstream argument order ``atan2(forward, lateral)``
    (swapped with respect to ``alpha``; reproduced, not corrected).
    """

    dx = rx - px
    dy = ry - py
    forward = dx * math.cos(pyaw) + dy * math.sin(pyaw)
    lateral = -dx * math.sin(pyaw) + dy * math.cos(pyaw)
    alpha = math.atan2(lateral, forward)
    ex = px - rx
    ey = py - ry
    forward2 = ex * math.cos(ryaw) + ey * math.sin(ryaw)
    lateral2 = -ex * math.sin(ryaw) + ey * math.cos(ryaw)
    alpha2 = math.atan2(forward2, lateral2)
    return alpha, alpha2


def _attribute_contact(alpha: float, alpha2: float, robot_speed: float, person_speed: float) -> tuple[bool, bool]:
    """(robot_counted, person_counted) following the upstream if/elif chain literally.

    Unequal angles decide the side whenever the signed speeds differ; equal
    speeds count only when the absolute angles are exactly equal (then both);
    every other combination (including NaN) counts nothing.
    """

    a = abs(alpha)
    b = abs(alpha2)
    if a < b and robot_speed > person_speed:
        return True, False
    if a > b and robot_speed < person_speed:
        return False, True
    if a < b and robot_speed < person_speed:
        return True, False
    if a > b and robot_speed > person_speed:
        return False, True
    if a == b and robot_speed == person_speed:
        return True, True
    return False, False


def collisions_native(
    robot_xy: np.ndarray,
    robot_yaw: np.ndarray,
    robot_linear_vel: np.ndarray,
    robot_radius: float,
    people: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
) -> tuple[int, int, list[int], list[int]]:
    """Port of collisions(): (robot_count, person_count, robot_flags, person_flags).

    ``people`` holds (xy (N,2), yaw (N,), linear_vel (N,), radius) per person.
    Counts are per (sample, person) contact; flags are per sample.
    """

    robot_rows = np.asarray(robot_xy, dtype=np.float64).tolist()
    robot_yaw_rows = np.asarray(robot_yaw, dtype=np.float64).tolist()
    robot_speed_rows = np.asarray(robot_linear_vel, dtype=np.float64).tolist()
    robot_radius = float(robot_radius)
    person_rows = [
        (np.asarray(xy, dtype=np.float64).tolist(), np.asarray(yaw, dtype=np.float64).tolist(),
         np.asarray(speed, dtype=np.float64).tolist(), float(radius))
        for xy, yaw, speed, radius in people
    ]
    n = len(robot_rows)
    robot_flags = [0] * n
    person_flags = [0] * n
    robot_count = 0
    person_count = 0
    for index, (rx, ry) in enumerate(robot_rows):
        ryaw = robot_yaw_rows[index]
        rspeed = robot_speed_rows[index]
        for xy_rows, yaw_rows, speed_rows, person_radius in person_rows:
            px, py = xy_rows[index]
            if _edge_distance(rx, ry, px, py, robot_radius, person_radius) < COLLISION_EDGE_THRESHOLD_M:
                alpha, alpha2 = _contact_bearings(rx, ry, ryaw, px, py, yaw_rows[index])
                robot_hit, person_hit = _attribute_contact(alpha, alpha2, rspeed, speed_rows[index])
                if robot_hit:
                    robot_count += 1
                    robot_flags[index] = 1
                if person_hit:
                    person_count += 1
                    person_flags[index] = 1
    return robot_count, person_count, robot_flags, person_flags


def robot_on_person_collision_native(robot_xy, robot_yaw, robot_linear_vel, robot_radius, people) -> list[Any]:
    """``[robot_count, robot_flags]`` of collisions()."""

    robot_count, _, robot_flags, _ = collisions_native(robot_xy, robot_yaw, robot_linear_vel, robot_radius, people)
    return [robot_count, robot_flags]


def person_on_robot_collision_native(robot_xy, robot_yaw, robot_linear_vel, robot_radius, people) -> list[Any]:
    """``[person_count, person_flags]`` of collisions()."""

    _, person_count, _, person_flags = collisions_native(robot_xy, robot_yaw, robot_linear_vel, robot_radius, people)
    return [person_count, person_flags]


def robot_path_length_native(robot_xy: np.ndarray) -> list[float]:
    """Port of robot_path_length: left-to-right sum of math.sqrt segment lengths, starting from 0.0."""

    rows = np.asarray(robot_xy, dtype=np.float64).tolist()
    total = 0.0
    for (x0, y0), (x1, y1) in zip(rows, rows[1:]):
        total += math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
    return [total]


def ros_normalize_angle(angle: float) -> float:
    """ROS ``angles`` (Python) normalize_angle: ``angle % 2pi`` then minus 2pi when above pi; result in (-pi, pi]."""

    wrapped = angle % (2.0 * math.pi)
    if wrapped > math.pi:
        wrapped -= 2.0 * math.pi
    return wrapped


def ros_shortest_angular_distance(from_angle: float, to_angle: float) -> float:
    return ros_normalize_angle(to_angle - from_angle)


def cumulative_heading_changes_native(yaw: np.ndarray) -> list[Any]:
    """Port of cumulative_heading_changes: ``[sum |wrapped step|, [0.0, |step|...]]``.

    The accumulator starts as the integer 0, so fewer than two samples return
    the int 0 (a float otherwise).
    """

    values = np.asarray(yaw, dtype=np.float64).tolist()
    total: int | float = 0
    steps = [0.0]
    for previous, current in zip(values, values[1:]):
        change = abs(ros_shortest_angular_distance(previous, current))
        total += change
        steps.append(change)
    return [total, steps]


def avg_acceleration_native(timestamps_ns: Sequence[int], linear_vel: np.ndarray) -> list[Any]:
    """Port of avg_acceleration: mean of |dv/dt| over N (not N-1) with the signed sequence.

    ``dt = (t[i+1] - t[i]) nanoseconds / 1e9`` (Duration.nanoseconds path, unlike
    avg_overacceleration's sec + nanosec/1e9). A zero step appends 0.0 and adds
    nothing. The mean is a numpy.float64 once any step is non-zero.
    """

    stamps = [int(value) for value in timestamps_ns]
    speeds = np.asarray(linear_vel, dtype=np.float64).tolist()
    total: Any = 0
    sequence: list[float] = [0.0]
    for index in range(len(speeds) - 1):
        dv = speeds[index + 1] - speeds[index]
        dt = (stamps[index + 1] - stamps[index]) / 1e9
        if dt != 0.0:
            acceleration = dv / dt
            total += np.abs(acceleration)
            sequence.append(acceleration)
        else:
            sequence.append(0.0)
    return [total / len(speeds), sequence]
