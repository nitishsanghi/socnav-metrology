"""Shared dev-only machinery for executing pinned upstream metric functions.

This module never imports ``socnav_metrology``. It extracts selected function
definitions from a separately supplied, hash-checked upstream file, executes
them with minimal substitutes, and records native outputs or exceptions in a
finite-JSON encoding.
"""

from __future__ import annotations

import ast
import hashlib
import math
import platform
import traceback
import types
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np


HARNESS_VERSION = "e0-harness-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_functions(
    source: Path,
    expected_sha256: str,
    names: list[str],
    namespace: dict[str, Any],
    *,
    class_methods: dict[str, list[str]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Extract and execute named top-level functions (and class methods).

    Annotations are not evaluated (``from __future__ import annotations``), so
    heavy upstream type imports are unnecessary. Decorators are removed.
    Returns the populated namespace and line-range records.
    """

    actual = sha256_file(source)
    if actual != expected_sha256:
        raise RuntimeError(f"source hash mismatch for {source}: expected {expected_sha256}, got {actual}")
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    selected: list[ast.stmt] = []
    records: list[dict[str, Any]] = []
    for name in names:
        matches = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        ]
        if len(matches) != 1:
            raise RuntimeError(f"expected one top-level {name} in {source}, found {len(matches)}")
        node = matches[0]
        node.decorator_list = []
        selected.append(node)
        records.append({"name": name, "lines": [node.lineno, node.end_lineno]})
    for class_name, methods in (class_methods or {}).items():
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
        if len(classes) != 1:
            raise RuntimeError(f"expected one class {class_name} in {source}")
        for method in methods:
            matches = [
                node
                for node in classes[0].body
                if isinstance(node, ast.FunctionDef) and node.name == method
            ]
            if len(matches) != 1:
                raise RuntimeError(f"expected one {class_name}.{method} in {source}")
            node = matches[0]
            node.decorator_list = []
            node.name = f"{class_name}__{method}"
            selected.append(node)
            records.append({"name": f"{class_name}.{method}", "lines": [node.lineno, node.end_lineno]})
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *selected],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace, records


# ---------------------------------------------------------------------------
# ROS 2 Humble substitutes. Behavior follows rclpy humble time.py/duration.py
# (integer-nanosecond arithmetic, divmod-based to_msg, negative/overflow checks)
# and rosidl range assertions for builtin_interfaces int32/uint32 fields.
# ---------------------------------------------------------------------------

S_TO_NS = 1000 * 1000 * 1000


class TimeMsg:
    """builtin_interfaces/Time: int32 sec, uint32 nanosec."""

    def __init__(self, sec: int, nanosec: int):
        assert isinstance(sec, int) and -2147483648 <= sec < 2147483648, (
            "The 'sec' field must be an integer in [-2147483648, 2147483647]"
        )
        assert isinstance(nanosec, int) and 0 <= nanosec < 4294967296, (
            "The 'nanosec' field must be an unsigned integer in [0, 4294967295]"
        )
        self.sec = sec
        self.nanosec = nanosec


class DurationMsg(TimeMsg):
    """builtin_interfaces/Duration: int32 sec, uint32 nanosec."""


class Duration:
    def __init__(self, *, seconds: int = 0, nanoseconds: int = 0):
        total = int(seconds * S_TO_NS) + int(nanoseconds)
        if total >= 2**63 or total < -(2**63):
            raise OverflowError("Total nanoseconds value is too large to store in C duration.")
        self.nanoseconds = total

    def to_msg(self) -> DurationMsg:
        seconds, nanoseconds = divmod(self.nanoseconds, S_TO_NS)
        return DurationMsg(sec=seconds, nanosec=nanoseconds)


class Time:
    def __init__(self, *, seconds: int = 0, nanoseconds: int = 0):
        if seconds < 0:
            raise ValueError("Seconds value must not be negative")
        if nanoseconds < 0:
            raise ValueError("Nanoseconds value must not be negative")
        total = int(seconds * 10**9) + int(nanoseconds)
        if total >= 2**63:
            raise OverflowError("Total nanoseconds value is too large to store in C time point.")
        self.nanoseconds = total

    @classmethod
    def from_msg(cls, msg: TimeMsg) -> "Time":
        if not isinstance(msg, TimeMsg):
            raise TypeError("Must pass a builtin_interfaces.msg.Time object")
        return cls(seconds=msg.sec, nanoseconds=msg.nanosec)

    def __sub__(self, other: "Time") -> Duration:
        return Duration(nanoseconds=self.nanoseconds - other.nanoseconds)


def rclpy_substitute() -> types.SimpleNamespace:
    logger = types.SimpleNamespace(debug=lambda *a, **k: None, info=lambda *a, **k: None)
    return types.SimpleNamespace(
        time=types.SimpleNamespace(Time=Time),
        logging=types.SimpleNamespace(get_logger=lambda *a, **k: logger),
    )


def stamp_from_ns(nanoseconds: int) -> TimeMsg:
    seconds, remainder = divmod(int(nanoseconds), S_TO_NS)
    return TimeMsg(sec=seconds, nanosec=remainder)


ROS_SUBSTITUTE_NOTE = (
    "rclpy.time.Time/Duration replaced by integer-nanosecond substitutes that follow ros2/rclpy "
    "humble time.py and duration.py (negative seconds -> ValueError, int64 overflow -> OverflowError, "
    "Duration.to_msg via divmod); builtin_interfaces int32/uint32 range checks reproduced as assertions; "
    "logging is a no-op; hunav_msgs Agent/Agents are attribute namespaces carrying only the fields the "
    "function reads."
)


# ---------------------------------------------------------------------------
# Finite-JSON encoding of native values.
# ---------------------------------------------------------------------------


def encode_float(value: float) -> Any:
    if math.isnan(value):
        return {"nonfinite": "nan"}
    if math.isinf(value):
        return {"nonfinite": "+infinity" if value > 0 else "-infinity"}
    return float(value)


def encode(value: Any) -> Any:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return encode_float(float(value))
    if isinstance(value, np.ndarray):
        return encode(value.tolist())
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    if value is None:
        return None
    raise TypeError(f"cannot encode {type(value)!r}")


def describe(value: Any) -> dict[str, Any]:
    """Describe the native type, dtype and shape of an upstream return value."""

    if isinstance(value, np.ndarray):
        return {"python_type": "numpy.ndarray", "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, np.generic):
        return {"python_type": f"numpy.{type(value).__name__}", "dtype": str(value.dtype), "shape": []}
    if isinstance(value, bool):
        return {"python_type": "bool"}
    if isinstance(value, int):
        return {"python_type": "int"}
    if isinstance(value, float):
        return {"python_type": "float"}
    if isinstance(value, list):
        return {"python_type": "list", "length": len(value), "elements": [describe(item) for item in value[:3]]
                + ([{"truncated_after": 3}] if len(value) > 3 else [])}
    return {"python_type": type(value).__name__}


def execute(function: Callable[..., Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Run an upstream callable, capturing output, exception and warnings."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="warn"):
            try:
                value = function(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - upstream behavior is the evidence
                frames = traceback.extract_tb(exc.__traceback__)
                return {
                    "kind": "exception",
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "raised_in": frames[-1].name if frames else None,
                    "warnings": [f"{w.category.__name__}: {w.message}" for w in caught],
                }
    return {
        "kind": "value",
        "native": describe(value),
        "value": encode(value),
        "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
    }


def generator_record(path: Path, repo_root: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve().relative_to(repo_root.resolve())),
        "sha256": sha256_file(path),
        "common_module_sha256": sha256_file(Path(__file__)),
        "harness_version": HARNESS_VERSION,
        "imports_release_implementation": False,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
    }


# ---------------------------------------------------------------------------
# Independent analytic motion (dev-only copy; the release has its own).
# Positions in metres, time in seconds, as frozen in v6 section 6.
# ---------------------------------------------------------------------------

DELTA = 0.8 / math.sqrt(2.0)


def robot_p01(t: float) -> tuple[float, float]:
    return (1.2 * t, 2.0)


def person_p01(t: float, separation: float = 0.8) -> tuple[float, float]:
    return (9.6 - 1.2 * t, 2.0 + separation)


def person_p02(t: float) -> tuple[float, float]:
    return (4.8 + DELTA, 2.0 + DELTA + 1.2 * (t - 4.0))


def person_p03(t: float) -> tuple[float, float]:
    return (1.6 + 0.8 * t, 2.8)


def robot_p05(t: float) -> tuple[float, float]:
    theta = math.pi + 0.4 * (t - 4.0)
    return (5.0 + 2.0 * math.cos(theta), 4.0 + 2.0 * math.sin(theta))


def heading_p05(t: float) -> float:
    theta = math.pi + 0.4 * (t - 4.0)
    return math.atan2(0.8 * math.cos(theta), -0.8 * math.sin(theta))


def grid_ns(rate_step_ns: int, phase_ns: int = 0, duration_ns: int = 8_000_000_000) -> list[int]:
    count = duration_ns // rate_step_ns + 1
    return [phase_ns + index * rate_step_ns for index in range(count)]
