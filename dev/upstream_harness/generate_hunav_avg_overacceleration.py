#!/usr/bin/env python3
"""Generate golden fixtures by executing one pinned HuNav source function.

This dev-only harness does not import socnav_metrology. It extracts the
upstream function AST from a separately supplied pinned source file and
provides minimal time/logging substitutes for the exercised behavior.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


UPSTREAM_COMMIT = "35c2d81fc0e8166a3d124558fd718dd03e8a914c"
UPSTREAM_PATH = "hunav_evaluator/hunav_evaluator/hunav_metrics.py"
UPSTREAM_SHA256 = "899896e980afe818b4727ad3bee357b0d4ce489080d7db919882072045b68186"
FUNCTION_NAME = "avg_overacceleration"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FakeDuration:
    def __init__(self, nanoseconds: int):
        self.nanoseconds = int(nanoseconds)

    def to_msg(self) -> types.SimpleNamespace:
        seconds, nanoseconds = divmod(self.nanoseconds, 1_000_000_000)
        return types.SimpleNamespace(sec=seconds, nanosec=nanoseconds)


class FakeTime:
    @staticmethod
    def from_msg(stamp: types.SimpleNamespace) -> "FakeTime":
        return FakeTime(int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec))

    def __init__(self, nanoseconds: int):
        self.nanoseconds = int(nanoseconds)

    def __sub__(self, other: "FakeTime") -> FakeDuration:
        return FakeDuration(self.nanoseconds - other.nanoseconds)


def extract_function(source: Path):
    actual_hash = sha256_file(source)
    if actual_hash != UPSTREAM_SHA256:
        raise RuntimeError(
            f"source hash mismatch: expected {UPSTREAM_SHA256}, got {actual_hash}"
        )
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    matches = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == FUNCTION_NAME
    ]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {FUNCTION_NAME} definition, found {len(matches)}")
    node = matches[0]
    node.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            node,
        ],
        type_ignores=[],
    )
    logger = types.SimpleNamespace(debug=lambda *args, **kwargs: None)
    rclpy = types.SimpleNamespace(
        time=types.SimpleNamespace(Time=FakeTime),
        logging=types.SimpleNamespace(get_logger=lambda *args, **kwargs: logger),
    )
    namespace = {"np": np, "rclpy": rclpy}
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace[FUNCTION_NAME]


def stamp(nanoseconds: int) -> types.SimpleNamespace:
    seconds, remainder = divmod(int(nanoseconds), 1_000_000_000)
    return types.SimpleNamespace(sec=seconds, nanosec=remainder)


def generate_case(function, rate_hz: int) -> dict[str, object]:
    step_ns = 1_000_000_000 // rate_hz
    times_ns = [index * step_ns for index in range(rate_hz + 1)]
    speeds = [1.0 + value / 1e9 for value in times_ns]
    agents = [types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp(t))) for t in times_ns]
    robots = [types.SimpleNamespace(linear_vel=value) for value in speeds]
    native = function(agents, robots)
    return {
        "fixture_id": f"hunav_avg_overacceleration__linear_acceleration_{rate_hz}hz__v1",
        "input": {
            "timestamps_ns": times_ns,
            "linear_vel_mps": speeds,
            "motion": "s(t)=1+t m/s over T=1 s; physical jerk=0",
            "timestamp_channel": "agents.header.stamp",
        },
        "expected": {
            "native_kind": "heterogeneous_list",
            "outer_length": 2,
            "mean": float(native[0]),
            "signed_sequence": [float(value) for value in native[1]],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    function = extract_function(args.source)
    output = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": {
            "path": str(Path(__file__).relative_to(Path(__file__).parents[2])),
            "sha256": sha256_file(Path(__file__)),
            "imports_release_implementation": False,
            "numpy_version": np.__version__,
        },
        "upstream": {
            "repository": "https://github.com/robotics-upo/hunav_sim",
            "commit": UPSTREAM_COMMIT,
            "path": UPSTREAM_PATH,
            "function": FUNCTION_NAME,
            "source_sha256": UPSTREAM_SHA256,
            "execution_scope": "AST-extracted function with ROS time/logging substitutes",
        },
        "cases": [generate_case(function, rate) for rate in (5, 10, 20)],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

