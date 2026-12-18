"""Ports of pinned SRPB metric contracts (rayvburn/srpb commit 92db40f9a069).

This module is an independent Python reimplementation of the semantics of the
SRPB evaluation metrics (Karwowski and Szynkiewicz, IEEE Access 2023) and of the
social_nav_utils personal-space Gaussian (commit 2da250222b96) that SRPB calls.
No upstream source is copied. Attribution: SRPB, social_nav_utils and
people_msgs_utils are distributed under the BSD-3-Clause licence, Copyright (c)
2022-2023 Jaroslaw Karwowski.

Each function reproduces the double-precision operation order of the upstream
C++ so that results agree bitwise with the compiled upstream code on the same
platform:

* ``std::hypot`` is reproduced with ``numpy.hypot`` (glibc ``hypot``);
  ``math.hypot`` uses a different algorithm and differs in the last bit for
  some inputs.
* ``std::pow``, ``std::exp``, ``std::sin``, ``std::cos``, ``std::atan2`` and
  ``std::fmod`` are reproduced with the ``math`` module (glibc libm).
* Division and power follow IEEE semantics (inf/NaN instead of Python
  exceptions) through small helpers.

Angles pass through ``tf2::Quaternion::setRPY(0, 0, a)`` and ``tf2::getYaw``
upstream (robot/person orientation, robot angular velocity, goal orientation);
``quaternion_yaw`` reproduces that round trip. Timestamps are float64 seconds.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np


DBL_MAX = sys.float_info.max
DBL_MIN = sys.float_info.min  # std::numeric_limits<double>::min(), the smallest positive normal
M_PI = math.pi
M_PI_2 = math.pi / 2.0
SQRT_2PI = math.sqrt(2.0 * math.pi)  # folded at compile time upstream; sqrt is correctly rounded

# Default parameters of srpb_evaluation/src/main.cpp at the pinned commit.
PERSONAL_SPACE_THRESHOLD = 0.50
GOAL_TOLERANCE_XY = 0.2
GOAL_TOLERANCE_YAW = 0.2
EMPTY_ROBOT_LOG_MESSAGE = "Cannot obtain last timestamp as robot data is empty\r\n"


class UpstreamIndeterminate(ValueError):
    """The upstream result is undefined (reads uninitialised memory); no value exists to reproduce."""


class GaussianStatistics(NamedTuple):
    minimum: float
    maximum: float
    total: float
    violations: float


class PersonRow(NamedTuple):
    """One SRPB people-log detection (people_msgs_utils::Person fields read by the metrics)."""

    t: float
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    cov_xx: float = 0.0
    cov_xy: float = 0.0
    cov_yx: float = 0.0
    cov_yy: float = 0.0


# ---------------------------------------------------------------------------
# IEEE helpers.
# ---------------------------------------------------------------------------


def _div(a: float, b: float) -> float:
    try:
        return a / b
    except ZeroDivisionError:
        if math.isnan(a) or a == 0.0:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _pow(base: float, exponent: float) -> float:
    try:
        return math.pow(base, exponent)
    except (ValueError, OverflowError):
        if base == 0.0 and exponent < 0.0:
            return math.inf
        if base < 0.0 and not float(exponent).is_integer():
            return math.nan
        return float(np.float64(base) ** np.float64(exponent))


def _exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _cos(x: float) -> float:
    return math.cos(x) if math.isfinite(x) else math.nan


def _sin(x: float) -> float:
    return math.sin(x) if math.isfinite(x) else math.nan


def _fmod(x: float, y: float) -> float:
    return math.fmod(x, y) if math.isfinite(x) else math.nan


def _hypot(a: float, b: float) -> float:
    return float(np.hypot(a, b))


def _max(a: float, b: float) -> float:
    """std::max(a, b): returns a unless a < b."""

    return b if a < b else a


# ---------------------------------------------------------------------------
# ROS angle conventions.
# ---------------------------------------------------------------------------


def normalize_angle(angle: float) -> float:
    """ROS angles::normalize_angle: result in (-pi, pi]."""

    result = _fmod(angle + M_PI, 2.0 * M_PI)
    if result <= 0.0:
        return result + M_PI
    return result - M_PI


def shortest_angular_distance(from_angle: float, to_angle: float) -> float:
    return normalize_angle(to_angle - from_angle)


def quaternion_yaw(yaw: float) -> float:
    """tf2::getYaw of the quaternion produced by tf2::Quaternion::setRPY(0, 0, yaw).

    Wraps the value to [-pi, pi] and carries the round-trip rounding of the
    half-angle sine/cosine and atan2.
    """

    half_yaw = yaw * 0.5
    half_pitch = 0.0 * 0.5
    half_roll = 0.0 * 0.5
    cos_yaw = _cos(half_yaw)
    sin_yaw = _sin(half_yaw)
    cos_pitch = _cos(half_pitch)
    sin_pitch = _sin(half_pitch)
    cos_roll = _cos(half_roll)
    sin_roll = _sin(half_roll)
    qx = sin_roll * cos_pitch * cos_yaw - cos_roll * sin_pitch * sin_yaw
    qy = cos_roll * sin_pitch * cos_yaw + sin_roll * cos_pitch * sin_yaw
    qz = cos_roll * cos_pitch * sin_yaw - sin_roll * sin_pitch * cos_yaw
    qw = cos_roll * cos_pitch * cos_yaw + sin_roll * sin_pitch * sin_yaw
    sqx = qx * qx
    sqy = qy * qy
    sqz = qz * qz
    sqw = qw * qw
    sarg = _div(-2.0 * (qx * qz - qw * qy), sqx + sqy + sqz + sqw)
    if sarg <= -0.99999:
        return -2.0 * math.atan2(qy, qx)
    if sarg >= 0.99999:
        return 2.0 * math.atan2(qy, qx)
    return math.atan2(2.0 * (qx * qy + qw * qz), sqw + sqx - sqy - sqz)


# ---------------------------------------------------------------------------
# social_nav_utils personal-space Gaussian (2x2 matrices as row-major tuples).
# ---------------------------------------------------------------------------

Matrix = tuple[float, float, float, float]


def _mat_mul(a: Matrix, b: Matrix) -> Matrix:
    """social_nav_utils Matrix2::operator*(other) with this=a, other=b (summation order kept)."""

    a00, a01, a10, a11 = a
    b00, b01, b10, b11 = b
    return (b00 * a00 + b10 * a01, b01 * a00 + b11 * a01, b00 * a10 + b10 * a11, b01 * a10 + b11 * a11)


def _mat_add(a: Matrix, b: Matrix) -> Matrix:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])


def _determinant(m: Matrix) -> float:
    return m[0] * m[3] - m[1] * m[2]


def _inverse(m: Matrix) -> Matrix:
    det = _determinant(m)
    return (_div(m[3], det), _div(-m[1], det), _div(-m[2], det), _div(m[0], det))


def _rotation(angle: float) -> Matrix:
    c = _cos(angle)
    s = _sin(angle)
    return (c, -s, s, c)


def _transpose(m: Matrix) -> Matrix:
    return (m[0], m[2], m[1], m[3])


def gaussian_2d(x: tuple[float, float], mean: tuple[float, float], cov: Matrix) -> float:
    """Bivariate normal density (social_nav_utils calculateGaussian template, n = 2)."""

    d0 = x[0] - mean[0]
    d1 = x[1] - mean[1]
    inv = _inverse(cov)
    r0 = inv[0] * d0 + inv[2] * d1
    r1 = inv[1] * d0 + inv[3] * d1
    quadform = d0 * r0 + d1 * r1
    norm = _pow(SQRT_2PI, -2.0) * _pow(_determinant(cov), -0.5)
    return norm * _exp(-0.5 * quadform)


def relative_location_angle(x_ego: float, y_ego: float, yaw_ego: float, x_other: float, y_other: float) -> float:
    """social_nav_utils RelativeLocation angle: normalize(atan2(other - ego) - yaw_ego)."""

    return normalize_angle(math.atan2(y_other - y_ego, x_other - x_ego) - yaw_ego)


def is_front(angle: float) -> bool:
    """RelativeLocation::isFront as implemented upstream: std::abs(angle <= M_PI_2).

    Every relative angle in (-pi, pi/2] counts as front; only (pi/2, pi] is rear.
    """

    return angle <= M_PI_2


def gaussian_asymmetrical(x: tuple[float, float], mean: tuple[float, float], mean_orientation: float,
                          cov_front: Matrix, cov_rear: Matrix, unify_cov_scale: bool = False) -> float:
    front = is_front(relative_location_angle(mean[0], mean[1], mean_orientation, x[0], x[1]))
    cov = cov_front if front else cov_rear
    scale = 1.0
    if unify_cov_scale:
        max_front = gaussian_2d(mean, mean, cov_front)
        max_rear = gaussian_2d(mean, mean, cov_rear)
        max_current = max_front if front else max_rear
        scale = _div(_max(max_rear, max_front), max_current)
    return scale * gaussian_2d(x, mean, cov)


def personal_space_gaussian(person_x: float, person_y: float, person_yaw: float, cov_xx: float, cov_xy: float,
                            cov_yx: float, cov_yy: float, var_front: float, var_rear: float, var_side: float,
                            robot_x: float, robot_y: float, unify_asymmetry_scale: bool = False) -> float:
    """social_nav_utils PersonalSpaceIntrusion::computePersonalSpaceGaussian."""

    rot = _rotation(person_yaw)
    rot_inverse = _transpose(rot)
    cov_p: Matrix = (cov_xx, cov_xy, cov_yx, cov_yy)
    x_pos = (robot_x, robot_y)
    mean_pos = (person_x, person_y)
    if not unify_asymmetry_scale:
        angle = relative_location_angle(person_x, person_y, person_yaw, robot_x, robot_y)
        var_heading = var_front if angle <= M_PI_2 else var_rear
        cov_psi = _mat_mul(_mat_mul(rot, (var_heading, 0.0, 0.0, var_side)), rot_inverse)
        return gaussian_2d(x_pos, mean_pos, _mat_add(cov_p, cov_psi))
    cov_front = _mat_add(cov_p, _mat_mul(_mat_mul(rot, (var_front, 0.0, 0.0, var_side)), rot_inverse))
    cov_rear = _mat_add(cov_p, _mat_mul(_mat_mul(rot, (var_rear, 0.0, 0.0, var_side)), rot_inverse))
    return gaussian_asymmetrical(x_pos, mean_pos, person_yaw, cov_front, cov_rear, True)


def personal_space_intrusion_scale(person_x: float, person_y: float, person_yaw: float, cov_xx: float, cov_xy: float,
                                   cov_yx: float, cov_yy: float, var_front: float, var_rear: float, var_side: float,
                                   robot_x: float, robot_y: float, unify_asymmetry_scale: bool = False,
                                   *, normalize: bool = True) -> float:
    """social_nav_utils PersonalSpaceIntrusion(...).getScale(), after normalize() when requested."""

    args = (person_x, person_y, person_yaw, cov_xx, cov_xy, cov_yx, cov_yy, var_front, var_rear, var_side)
    scale = personal_space_gaussian(*args, robot_x, robot_y, unify_asymmetry_scale)
    if not normalize:
        return scale
    return _div(scale, personal_space_gaussian(*args, person_x, person_y, unify_asymmetry_scale))


def srpb_personal_space_variances(vx: float, vy: float) -> tuple[float, float, float]:
    """SRPB PersonalSpaceIntrusion variances (front, rear, side) from the person velocity."""

    var_heading = _max(2.0 * _hypot(vx, vy), 0.5)
    return var_heading, (1.0 / 2.0) * var_heading, (2.0 / 3.0) * var_heading


def person_intrusion(robot_x: float, robot_y: float, person: PersonRow) -> float:
    """Normalised personal-space value of one person at the robot position (one Rewinder person event)."""

    var_front, var_rear, var_side = srpb_personal_space_variances(person.vx, person.vy)
    return personal_space_intrusion_scale(person.x, person.y, quaternion_yaw(person.yaw), person.cov_xx, person.cov_xy,
                                          person.cov_yx, person.cov_yy, var_front, var_rear, var_side, robot_x, robot_y,
                                          True)


# ---------------------------------------------------------------------------
# Aggregation.
# ---------------------------------------------------------------------------


def gaussian_statistics(timed_values: Sequence[tuple[float, Sequence[float]]], violation_threshold: float,
                        max_method: bool = True) -> GaussianStatistics:
    """MetricGaussian::calculateGaussianStatistics."""

    duration = 0.0
    for dt, _ in timed_values:
        duration += dt
    violations = 0
    total = 0
    metrics = 0.0
    minimum = DBL_MAX
    maximum = DBL_MIN
    for dt, values in timed_values:
        if len(values) == 0:
            return GaussianStatistics(0.0, 0.0, 0.0, 0.0)
        for value in values:
            total += 1
            violations += value > violation_threshold
        local_min = values[0]
        local_max = values[0]
        for value in values[1:]:
            if value < local_min:
                local_min = value
            if local_max < value:
                local_max = value
        if local_min < minimum:
            minimum = local_min
        if local_max > maximum:
            maximum = local_max
        if max_method:
            element = local_max
        else:
            accumulated = 0.0
            for value in values:
                accumulated += value
            element = accumulated / float(len(values))
        metrics += element * _div(dt, duration)
    return GaussianStatistics(minimum, maximum, metrics, _div(float(violations), float(total)))


def timed_person_values(robot_t: Sequence[float], robot_xy: Sequence[Sequence[float]],
                        people: Sequence[PersonRow]) -> list[tuple[float, list[float]]]:
    """Per-step personal-space values as SRPB's Rewinder and PersonalSpaceIntrusion handlers collect them.

    * Robot samples 0..N-2 open a new container with dt = t[k+1] - t[k]; the last
      sample opens none, so its detections are appended to the previous
      container (and that container is stored again with the previous dt).
    * People rows are consumed in log order while their stamp equals the current
      robot stamp (float64 equality); a row with any other stamp blocks the rest
      until a robot sample with that exact stamp arrives.
    * A container is stored when the rows of a stamp are exhausted, if non-empty.
    """

    n = len(robot_t)
    m = len(people)
    timed: list[tuple[float, list[float]]] = []
    if n < 2:
        return timed
    current_dt = 0.0
    current: list[float] = []
    cursor = 0

    def flush() -> None:
        if current:
            timed.append((current_dt, list(current)))

    for k in range(n):
        stamp = robot_t[k]
        if k < n - 1:
            current_dt = robot_t[k + 1] - stamp
            current = []
        if cursor < m and people[cursor].t == stamp:
            while cursor < m:
                if people[cursor].t != stamp:
                    flush()
                    break
                current.append(person_intrusion(float(robot_xy[k][0]), float(robot_xy[k][1]), people[cursor]))
                if cursor == m - 1:
                    flush()
                cursor += 1
    return timed


# ---------------------------------------------------------------------------
# Native metric contracts.
# ---------------------------------------------------------------------------


def _floats(values: Any) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=np.float64).reshape(-1).tolist()]


def _size_t_denominator(n: int) -> float:
    """(robot_data.size() - 1) converted to double, with size_t wrap-around for n = 0."""

    return float((n - 1) % 2**64)


def personal_space_intrusion_native(robot_t: Sequence[float], robot_xy: Any, people: Sequence[PersonRow],
                                    personal_space_threshold: float = PERSONAL_SPACE_THRESHOLD,
                                    max_method: bool = True) -> list[float]:
    """SRPB PersonalSpaceIntrusion: [getValue, getValueMin, getValueMax, getViolations] in percent.

    Raises UpstreamIndeterminate for an empty people log (the upstream result
    members are never initialised).
    """

    if len(people) == 0:
        raise UpstreamIndeterminate("SRPB PersonalSpaceIntrusion skips compute() for an empty people log")
    xy = np.asarray(robot_xy, dtype=np.float64).reshape((-1, 2)).tolist()
    timed = timed_person_values(_floats(robot_t), xy, people)
    stats = gaussian_statistics(timed, personal_space_threshold, max_method)
    return [stats.total * 100.0, stats.minimum * 100.0, stats.maximum * 100.0, stats.violations * 100.0]


def velocity_smoothness_native(robot_t: Sequence[float], body_vx: Any, body_vy: Any) -> float:
    """SRPB VelocitySmoothness (m/s^2) from the logged body-frame velocity."""

    t = _floats(robot_t)
    vx = _floats(body_vx)
    vy = _floats(body_vy)
    n = len(t)
    mean = 0.0
    if n >= 2:
        for k in range(n - 1):
            dt = t[k + 1] - t[k]
            acc_x = _div(abs(vx[k + 1] - vx[k]), dt)
            acc_y = _div(abs(vy[k + 1] - vy[k]), dt)
            mean += _hypot(acc_x, acc_y)
    return _div(mean, _size_t_denominator(n))


def heading_change_smoothness_native(robot_t: Sequence[float], yaw_rate: Any) -> float:
    """SRPB HeadingChangeSmoothness (rad/s^2) from the logged angular velocity."""

    t = _floats(robot_t)
    omega = [quaternion_yaw(v) for v in _floats(yaw_rate)]
    n = len(t)
    hsm = 0.0
    if n >= 2:
        for k in range(n - 1):
            dt = t[k + 1] - t[k]
            hsm += _div(abs(omega[k + 1] - omega[k]), dt)
    return _div(hsm, _size_t_denominator(n))


def cumulative_heading_change_native(robot_t: Sequence[float], yaw: Any) -> float:
    """SRPB CumulativeHeadingChange (rad): sum of |differences| of wrapped headings."""

    n = len(_floats(robot_t))
    heading = [quaternion_yaw(v) for v in _floats(yaw)]
    chc = 0.0
    if n >= 2:
        for k in range(n - 1):
            chc += abs(heading[k + 1] - heading[k])
    return chc


def path_linear_length_native(robot_t: Sequence[float], robot_xy: Any) -> float:
    """SRPB PathLinearLength (m)."""

    n = len(_floats(robot_t))
    xy = np.asarray(robot_xy, dtype=np.float64).reshape((-1, 2)).tolist()
    length = 0.0
    if n >= 2:
        for k in range(n - 1):
            dx = abs(xy[k + 1][0] - xy[k][0])
            dy = abs(xy[k + 1][1] - xy[k][1])
            length += _hypot(dx, dy)
    return length


def motion_efficiency_native(robot_t: Sequence[float]) -> float:
    """SRPB MotionEfficiency (s): last minus first robot stamp.

    Raises RuntimeError with the upstream message for an empty robot log.
    """

    t = _floats(robot_t)
    if not t:
        raise RuntimeError(EMPTY_ROBOT_LOG_MESSAGE)
    return t[-1] - t[0]


def goal_reached_native(robot_t: Sequence[float], robot_xy: Any, yaw: Any, goal_xy: Any, goal_yaw: Any,
                        tolerance_xy: float = GOAL_TOLERANCE_XY,
                        tolerance_yaw: float = GOAL_TOLERANCE_YAW) -> list[float]:
    """SRPB GoalReached: [getValue, tolerance_xy_violated_, tolerance_yaw_violated_] as 0.0/1.0.

    goal_xy may be a single (2,) goal or per-sample (N, 2) goals and goal_yaw a
    scalar or (N,) array; only the last sample's goal is read upstream. Fewer
    than two samples leave both flags false (value 1.0).
    """

    n = len(_floats(robot_t))
    xy_violated = False
    yaw_violated = False
    if n >= 2:
        xy = np.asarray(robot_xy, dtype=np.float64).reshape((-1, 2))
        goals = np.asarray(goal_xy, dtype=np.float64)
        goal = goals.reshape((-1, 2))[-1]
        goal_yaws = _floats(goal_yaw)
        headings = _floats(yaw)
        last = n - 1
        distance_xy = _hypot(float(xy[last, 0]) - float(goal[0]), float(xy[last, 1]) - float(goal[1]))
        distance_yaw = abs(shortest_angular_distance(quaternion_yaw(headings[last]), quaternion_yaw(goal_yaws[-1])))
        xy_violated = distance_xy > tolerance_xy
        yaw_violated = abs(distance_yaw) > abs(tolerance_yaw)
    return [float(not xy_violated and not yaw_violated), float(xy_violated), float(yaw_violated)]


def seconds_from_ns(timestamps_ns: Any) -> list[float]:
    """float64 seconds as SRPB consumes them: int64 nanoseconds / 1e9."""

    return (np.asarray(timestamps_ns, dtype=np.int64).astype(np.float64) / 1e9).tolist()
