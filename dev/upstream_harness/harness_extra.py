"""Shared dev-only helpers for the HuNavSim/SocNavBench extra-score generators.

Used by generate_hunav_extra_fixtures.py and generate_socnavbench_extra_fixtures.py.
It never imports the release metric implementation. Compared with
harness_common (left unchanged so the existing fixtures keep their recorded
module hash) it adds:

* extraction of pinned top-level *classes* as well as functions (HuNav's
  SpaceType enum), with the same SHA-256 check before execution;
* the analytic input geometry: socnav_metrology.experiments.scenarios is
  imported (it imports only numpy); from experiments/verdicts.py only the E4
  geometry definitions (CENTRE_OFFSET_M, GAPS_M, TYPES, SCENARIO_CODE_BASE,
  scenario_code, verdict_scenario) are AST-extracted and executed against the
  scenarios names, because the rest of that module imports the release engine.
  Both are cross-checked against the independent harness_common dev copies and
  the local encounter() formula against verdict_scenario on the whole E4 grid;
* a guard that no release metric/engine/adapter module was imported;
* compact JSON writing (innermost numeric arrays on one line; values unchanged).
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from harness_common import (  # noqa: E402
    grid_ns,
    heading_p05,
    person_p01,
    person_p02,
    person_p03,
    robot_p01,
    robot_p05,
    sha256_file,
    utc_now,
)

# Geometry only (analytic inputs). No metric implementation is imported.
from socnav_metrology.experiments import scenarios as sc  # noqa: E402

VERDICTS_PATH = ROOT / "src/socnav_metrology/experiments/verdicts.py"
VERDICT_GEOMETRY_ASSIGNMENTS = ("CENTRE_OFFSET_M", "GAPS_M", "TYPES", "SCENARIO_CODE_BASE")
VERDICT_GEOMETRY_FUNCTIONS = ("scenario_code", "verdict_scenario")


def _load_verdict_geometry() -> tuple[types.SimpleNamespace, dict[str, Any]]:
    """AST-extract only the E4 geometry definitions of verdicts.py (its runner part imports the engine)."""

    tree = ast.parse(VERDICTS_PATH.read_text(encoding="utf-8"), filename=str(VERDICTS_PATH))
    selected: list[ast.stmt] = []
    lines: dict[str, list[int]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in VERDICT_GEOMETRY_ASSIGNMENTS:
            name = node.targets[0].id
        elif isinstance(node, ast.FunctionDef) and node.name in VERDICT_GEOMETRY_FUNCTIONS:
            name = node.name
        else:
            continue
        if name in lines:
            raise RuntimeError(f"duplicate definition of {name} in {VERDICTS_PATH}")
        selected.append(node)
        lines[name] = [node.lineno, node.end_lineno]
    missing = set(VERDICT_GEOMETRY_ASSIGNMENTS + VERDICT_GEOMETRY_FUNCTIONS) - set(lines)
    if missing:
        raise RuntimeError(f"verdicts.py geometry definitions missing: {sorted(missing)}")
    namespace: dict[str, Any] = {"math": math, "ARC": sc.ARC, "ROBOT_P01": sc.ROBOT_P01, "SMOOTH_STOP": sc.SMOOTH_STOP,
                                 "Scenario": sc.Scenario, "linear": sc.linear}
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                              *selected], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(VERDICTS_PATH), "exec"), namespace)
    geometry = types.SimpleNamespace(**{name: namespace[name] for name in lines})
    record = {"path": "src/socnav_metrology/experiments/verdicts.py", "sha256_at_generation": sha256_file(VERDICTS_PATH),
              "extracted_definitions": lines, "use": "E4 encounter geometry only (not imported as a module)"}
    return geometry, record


vd, VERDICTS_RECORD = _load_verdict_geometry()

RATES = ((400_000_000, "2p5hz"), (100_000_000, "10hz"), (10_000_000, "100hz"))
FORBIDDEN_RELEASE_PREFIXES = ("socnav_metrology.metrics", "socnav_metrology.engine", "socnav_metrology.adapters",
                              "socnav_metrology.registry", "socnav_metrology.validation")


# ---------------------------------------------------------------------------
# Pinned-source extraction
# ---------------------------------------------------------------------------

def extract_definitions(source: Path, expected_sha256: str, names: list[str], namespace: dict[str, Any],
                        *, class_methods: dict[str, list[str]] | None = None) -> list[dict[str, Any]]:
    """Execute named top-level functions/classes (and selected class methods) of a hash-checked file.

    Decorators are removed; annotations are not evaluated. Methods selected via
    ``class_methods`` are exposed as ``Class__method`` functions.
    """

    actual = sha256_file(source)
    if actual != expected_sha256:
        raise RuntimeError(f"source hash mismatch for {source}: expected {expected_sha256}, got {actual}")
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    selected: list[ast.stmt] = []
    records: list[dict[str, Any]] = []
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    for name in names:
        matches = [node for node in tree.body if isinstance(node, kinds) and node.name == name]
        if len(matches) != 1:
            raise RuntimeError(f"expected one top-level {name} in {source}, found {len(matches)}")
        node = matches[0]
        node.decorator_list = []
        selected.append(node)
        records.append({"name": name, "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                        "lines": [node.lineno, node.end_lineno]})
    for class_name, methods in (class_methods or {}).items():
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
        if len(classes) != 1:
            raise RuntimeError(f"expected one class {class_name} in {source}")
        for method in methods:
            matches = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == method]
            if len(matches) != 1:
                raise RuntimeError(f"expected one {class_name}.{method} in {source}")
            node = matches[0]
            node.decorator_list = []
            node.name = f"{class_name}__{method}"
            selected.append(node)
            records.append({"name": f"{class_name}.{method}", "kind": "method", "lines": [node.lineno, node.end_lineno]})
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *selected],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return records


def pinned_sha(root: Path, relative: str, expected: str) -> str:
    """Hash an inspected (not executed) upstream file and fail unless it equals the pin."""

    actual = sha256_file(root / relative)
    if actual != expected:
        raise RuntimeError(f"source hash mismatch for {root / relative}: expected {expected}, got {actual}")
    return actual


# ---------------------------------------------------------------------------
# Analytic geometry
# ---------------------------------------------------------------------------

def seconds(times_ns: list[int]) -> np.ndarray:
    return sc.seconds(np.asarray(times_ns, dtype=np.int64))


def encounter(kind: str, gap: float) -> tuple[sc.Motion, sc.Motion, float, float]:
    """E4 encounter geometry for any true minimum clearance ``gap`` (verdicts.py formulas).

    Returns (robot, person, centre_offset_c, closest_time). Cross-checked against
    verdicts.verdict_scenario on the declared E4 gap grid by check_geometry().
    """

    c = vd.CENTRE_OFFSET_M + gap
    if kind == "opposing":
        return sc.ROBOT_P01, sc.linear(9.6, 2.0 + c, -1.2, 0.0), c, 4.0
    if kind == "crossing":
        delta = c / math.sqrt(2.0)
        return sc.ROBOT_P01, sc.linear(4.8 + delta, 2.0 + delta, 0.0, 1.2, t0=4.0), c, 4.0
    if kind == "overtaking":
        return sc.ROBOT_P01, sc.linear(1.6, 2.0 + c, 0.8, 0.0), c, 4.0
    if kind == "stop":
        return sc.SMOOTH_STOP, sc.linear(3.6 + c, 2.0, 0.0, 1.2, t0=5.0), c, 5.0
    if kind == "curved":
        return sc.ARC, sc.linear(3.0 - c, 4.0, 0.0, 0.0), c, 4.0
    raise ValueError(kind)


def motion_samples(motion: sc.Motion, times_ns: list[int]) -> dict[str, np.ndarray]:
    """Position, analytic heading (scenarios.heading) and analytic speed |v| at the timestamps."""

    t = seconds(times_ns)
    velocity = motion.velocity(t)
    return {
        "xy": np.asarray(motion.position(t), dtype=np.float64).reshape((-1, 2)),
        "yaw": np.asarray(sc.heading(motion, t), dtype=np.float64),
        "speed": np.hypot(velocity[:, 0], velocity[:, 1]).astype(np.float64),
    }


def check_geometry() -> dict[str, Any]:
    """Cross-check the imported geometry against dev copies and against verdict_scenario."""

    t = seconds(grid_ns(10_000_000))
    pairs = {
        "P01.robot": (sc.POSITION_SCENARIOS["P01"].robot.position(t), [robot_p01(x) for x in t]),
        "P01.person": (sc.POSITION_SCENARIOS["P01"].person.position(t), [person_p01(x) for x in t]),
        "P02.person": (sc.POSITION_SCENARIOS["P02"].person.position(t), [person_p02(x) for x in t]),
        "P03.person": (sc.POSITION_SCENARIOS["P03"].person.position(t), [person_p03(x) for x in t]),
        "P05.robot": (sc.POSITION_SCENARIOS["P05"].robot.position(t), [robot_p05(x) for x in t]),
        "P05.heading": (sc.heading(sc.POSITION_SCENARIOS["P05"].robot, t), [heading_p05(x) for x in t]),
    }
    worst: dict[str, float] = {}
    for name, (release, dev) in pairs.items():
        diff = float(np.max(np.abs(np.asarray(release, dtype=np.float64) - np.asarray(dev, dtype=np.float64))))
        if diff > 1e-12:
            raise RuntimeError(f"scenario {name} disagrees with dev copy by {diff}")
        worst[name] = diff
    checked = 0
    for kind in vd.TYPES:
        for index, gap in enumerate(vd.GAPS_M):
            reference = vd.verdict_scenario(kind, index)
            robot, person, c, closest = encounter(kind, gap)
            if not (np.array_equal(reference.robot.position(t), robot.position(t))
                    and np.array_equal(reference.person.position(t), person.position(t))
                    and reference.analytic_min_centre_distance_m == c and reference.analytic_closest_time_s == closest):
                raise RuntimeError(f"encounter({kind}, {gap}) differs from verdicts.verdict_scenario")
            checked += 1
    return {
        "modules": {
            "socnav_metrology.experiments.scenarios": sha256_file(ROOT / "src/socnav_metrology/experiments/scenarios.py"),
        },
        "verdicts_geometry": VERDICTS_RECORD,
        "use": "analytic P01-P05 and E4 encounter positions, headings (scenarios.heading) and speeds for inputs only",
        "dev_copy_max_abs_diff_10ms_grid": worst,
        "e4_encounter_formula_bitwise_equal_to_verdict_scenario": {"kinds": len(vd.TYPES), "gaps": len(vd.GAPS_M),
                                                                   "checked": checked},
    }


def release_modules_imported() -> list[str]:
    modules = sorted(m for m in sys.modules if m == "socnav_metrology" or m.startswith("socnav_metrology."))
    if any(m.startswith(FORBIDDEN_RELEASE_PREFIXES) for m in modules):
        raise RuntimeError(f"release implementation imported: {modules}")
    return modules


def gap_label(gap: float) -> str:
    cm = int(round(gap * 100))
    return f"g{cm:03d}cm" if cm >= 0 else f"gm{-cm:03d}cm"


# ---------------------------------------------------------------------------
# Fixture documents
# ---------------------------------------------------------------------------

def case(profile: str, case_id: str, purpose: str, domain: str, layer: str, inputs: dict[str, Any],
         result: dict[str, Any]) -> dict[str, Any]:
    if domain not in ("advertised", "outside_release_domain", "semantic_diagnostic"):
        raise ValueError(domain)
    return {
        "fixture_id": f"{profile}__{case_id}__v1",
        "case_id": case_id,
        "purpose": purpose,
        "domain": domain,
        "layer": layer,
        "input": inputs,
        "expected": result,
    }


def compact(text: str) -> str:
    """Put innermost numeric JSON arrays on one line (size/readability only; values unchanged)."""

    inner = re.compile(r"\[\s*((?:-?[0-9][0-9.eE+-]*|true|false|null)(?:,\s*(?:-?[0-9][0-9.eE+-]*|true|false|null))*)"
                       r"\s*\]")
    return inner.sub(lambda m: "[" + ", ".join(part.strip() for part in m.group(1).split(",")) + "]", text)


def write_document(path: Path, generator: dict[str, Any], upstream: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    ids = [c["fixture_id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"duplicate fixture ids in {path}")
    document = {
        "schema_version": 1,
        "generated_at_utc": utc_now(),
        "generator": generator,
        "upstream": upstream,
        "cases": cases,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False)
    path.write_text(compact(text) + "\n", encoding="utf-8")
