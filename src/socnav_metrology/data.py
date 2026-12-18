from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from pathlib import Path
from typing import Any

import numpy as np

from .models import AgentTrack, Episode


INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
NANOSECONDS_PER_SECOND = Decimal("1000000000")
# Plain decimal numerals only (no underscores, no surrounding whitespace).
_DECIMAL_NUMERAL = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


class InputError(ValueError):
    """Raised when input cannot be represented under the public data contract."""


def timestamp_seconds_to_ns(value: str | int | float | Decimal) -> np.int64:
    """Convert decimal seconds directly to int64 nanoseconds, round-half-even."""

    try:
        if isinstance(value, Decimal):
            seconds = value
        else:
            text = str(value)
            if isinstance(value, float) and not math.isfinite(value):
                raise InputError(f"timestamp is not finite: {value!r}")
            if not _DECIMAL_NUMERAL.fullmatch(text):
                raise InputError(f"invalid decimal timestamp: {value!r}")
            seconds = Decimal(text)
        if not seconds.is_finite():
            raise InputError(f"timestamp is not finite: {value!r}")
        # Exact product (enough digits for any input), then one half-even rounding.
        with localcontext() as context:
            context.prec = max(60, len(seconds.as_tuple().digits) + 12)
            rounded = (seconds * NANOSECONDS_PER_SECOND).quantize(
                Decimal("1"), rounding=ROUND_HALF_EVEN
            )
    except InputError:
        raise
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise InputError(f"invalid decimal timestamp: {value!r}") from exc
    integer = int(rounded)
    if integer < INT64_MIN or integer > INT64_MAX:
        raise InputError(f"timestamp overflows signed int64 nanoseconds: {value!r}")
    return np.int64(integer)


def _optional_float(row: dict[str, str], name: str) -> float | None:
    raw = row.get(name, "")
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise InputError(f"field {name!r} is not numeric: {raw!r}") from exc
    return value


def _optional_array(values: list[float | None], *, width: int | None = None) -> np.ndarray | None:
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise InputError("optional channel is present for only part of a track")
    array = np.asarray(values, dtype=np.float64)
    if width is not None:
        array = array.reshape((-1, width))
    return array


EXPECTED_UNITS = {"position": "m", "time": "s", "linear_speed": "m/s", "velocity": "m/s", "angle": "rad",
                  "radius": "m"}
ROLES = {"robot", "human"}


def _constant_track_value(rows: list[dict[str, str]], name: str, agent_id: str) -> float | None:
    values = [_optional_float(row, name) for row in rows]
    present = [value for value in values if value is not None]
    if not present:
        return None
    if len(present) != len(values):
        raise InputError(f"{name} must be present for the complete track of agent {agent_id!r}")
    if not all(math.isfinite(value) for value in present):
        raise InputError(f"{name} must be finite (agent {agent_id!r})")
    if any(value != present[0] for value in present):
        raise InputError(f"time-varying {name} is outside the core contract (agent {agent_id!r})")
    return present[0]


def load_episode_csv(input_path: str | Path, metadata_path: str | Path) -> Episode:
    input_path = Path(input_path)
    metadata_path = Path(metadata_path)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputError(f"metadata is not valid JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise InputError("metadata must be a JSON object")
    units = metadata.get("units")
    if not isinstance(units, dict):
        raise InputError(f"metadata must declare 'units' (at least position and time); the core contract uses {EXPECTED_UNITS}")
    for quantity in ("position", "time"):
        if quantity not in units:
            raise InputError(f"metadata units must declare {quantity!r} as {EXPECTED_UNITS[quantity]!r}")
    for quantity, unit in units.items():
        expected = EXPECTED_UNITS.get(quantity)
        if expected is None or unit != expected:
            raise InputError(f"unsupported unit {unit!r} for {quantity!r}; the core contract uses {EXPECTED_UNITS}")
    required = {"episode_id", "agent_id", "role", "timestamp_s", "x_m", "y_m"}
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)

    with input_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise InputError(f"missing required CSV columns: {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise InputError(f"CSV row {line} does not have the header's number of fields")
            key = (row["episode_id"], row["agent_id"], row["role"])
            grouped[key].append(row)

    if not grouped:
        raise InputError("input CSV contains no tracks")
    episode_ids = {key[0] for key in grouped}
    if len(episode_ids) != 1:
        raise InputError(f"expected one episode, found {sorted(episode_ids)}")
    episode_id = next(iter(episode_ids))

    tracks: list[AgentTrack] = []
    for (_, agent_id, role), rows in grouped.items():
        if role not in ROLES:
            raise InputError(f"role must be one of {sorted(ROLES)}, got {role!r} for agent {agent_id!r}")
        timestamps = np.asarray(
            [timestamp_seconds_to_ns(row["timestamp_s"]) for row in rows], dtype=np.int64
        )
        try:
            xy = np.asarray(
                [[float(row["x_m"]), float(row["y_m"])] for row in rows],
                dtype=np.float64,
            )
        except (TypeError, ValueError) as exc:
            raise InputError(f"non-numeric position in agent {agent_id!r}") from exc
        linear_vel = _optional_array(
            [_optional_float(row, "linear_vel_mps") for row in rows]
        )
        yaw = _optional_array([_optional_float(row, "yaw_rad") for row in rows])
        vx = [_optional_float(row, "vx_mps") for row in rows]
        vy = [_optional_float(row, "vy_mps") for row in rows]
        velocity = None
        if not (all(value is None for value in vx) and all(value is None for value in vy)):
            if any(value is None for value in vx + vy):
                raise InputError("vx_mps and vy_mps must be complete and appear together")
            velocity = np.asarray(list(zip(vx, vy, strict=True)), dtype=np.float64)
        radius = _constant_track_value(rows, "radius_m", agent_id)
        goal_x = _constant_track_value(rows, "goal_x_m", agent_id)
        goal_y = _constant_track_value(rows, "goal_y_m", agent_id)
        if (goal_x is None) != (goal_y is None):
            raise InputError(f"goal_x_m and goal_y_m must appear together (agent {agent_id!r})")
        goal_xy = None if goal_x is None else np.asarray([goal_x, goal_y], dtype=np.float64)
        goal_yaw = _constant_track_value(rows, "goal_yaw_rad", agent_id)

        provenance = dict(metadata.get("channel_provenance", {}))
        tracks.append(
            AgentTrack(
                agent_id=agent_id,
                role=role,
                timestamps_ns=timestamps,
                xy_m=xy,
                yaw_rad=yaw,
                linear_vel_mps=linear_vel,
                velocity_xy_mps=velocity,
                radius_m=radius,
                goal_xy_m=goal_xy,
                goal_yaw_rad=goal_yaw,
                channel_provenance=provenance,
            )
        )

    robots = [track for track in tracks if track.role == "robot"]
    if len(robots) != 1:
        raise InputError(f"expected exactly one robot track, found {len(robots)}")
    humans = tuple(track for track in tracks if track.role == "human")
    return Episode(episode_id=episode_id, robot=robots[0], humans=humans, metadata=metadata)


def make_vs1_episode(rate_hz: int) -> Episode:
    if rate_hz not in {5, 10, 20}:
        raise ValueError("VS1 rate must be 5, 10 or 20 Hz")
    step_ns = 1_000_000_000 // rate_hz
    timestamps = np.arange(rate_hz + 1, dtype=np.int64) * np.int64(step_ns)
    seconds = timestamps.astype(np.float64) / 1e9
    speed = 1.0 + seconds
    x = seconds + 0.5 * seconds**2
    xy = np.column_stack((x, np.zeros_like(x)))
    robot = AgentTrack(
        agent_id="robot",
        role="robot",
        timestamps_ns=timestamps,
        xy_m=xy,
        linear_vel_mps=speed,
        channel_provenance={
            "timestamps_ns": "analytic; represents agents.header.stamp",
            "xy_m": "analytic",
            "linear_vel_mps": "analytic supplied scalar channel",
        },
    )
    return Episode(
        episode_id=f"vs1_{rate_hz}hz",
        robot=robot,
        metadata={
            "schema_version": 1,
            "units": {"position": "m", "time": "s", "linear_speed": "m/s"},
            "coordinate_frame": "analytic_cartesian",
            "source": "VS1 analytic fixture s(t)=1+t",
            "timestamp_source": "agents.header.stamp",
            "preprocessing": "none",
        },
    )

