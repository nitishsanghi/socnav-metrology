"""E0 extra-score conformance for HuNavSim and SocNavBench: golden parity, documented domains and mutations.

Expected values come only from dev/upstream_harness/generate_{hunav,socnavbench}_extra_fixtures.py
(execution of the pinned upstream functions). Tolerances are read from
evidence/e0-extra-tolerance-predeclaration.json, declared before parity was run.
The profiles are drafts (dev/upstream_harness/extra-profile-drafts/), not
registered, so the ports are called directly.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import math
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from socnav_metrology.metrics import hunav, socnavbench


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
HARNESS = ROOT / "dev" / "upstream_harness"
DRAFTS = HARNESS / "extra-profile-drafts"
PREDECLARATION = ROOT / "evidence" / "e0-extra-tolerance-predeclaration.json"
UPSTREAM_ROOT = ROOT.parent / "upstream"
HUNAV_COMMIT = "35c2d81fc0e8166a3d124558fd718dd03e8a914c"
SNB_COMMIT = "2724ea85ff22ca61a88ee95285dfc3fa056656c6"
UPSTREAM_SHA = {
    "hunav_evaluator/hunav_evaluator/hunav_metrics.py": "899896e980afe818b4727ad3bee357b0d4ce489080d7db919882072045b68186",
    "hunav_evaluator/hunav_evaluator/hunav_evaluator_node.py":
        "58876edecc9e3d6fdc0c4b2ee4be3dc0ad9874d06be3d977593258255e040c45",
    "hunav_msgs/msg/Agent.msg": "ecdaa0f4d4c1ff9411c64322d61cf7ef0796a4e9af520db88d6e1671772a965d",
    "metrics/cost_functions.py": "c6cd33bab0c63f4d1a914585d84f0e25c1547fbc5127608162b9111f25e3fc90",
    "metrics/metrics_sim_utils.py": "d17c83dbaa5f0b3c3a99968b61c6aae5c39985ca121b6e4310a6406aebf26e1e",
    "trajectory/trajectory.py": "b71612f46e7aa61b0f6a9b5a7ad298c6beb4eee7aa6b5e2f7753d45e69052ef1",
    "simulators/simulator_helper.py": "0334a54a836dcdcf036ee37cf488cfd70dba670f44004c97a078f4c5f343b617",
    "simulators/sim_state.py": "29c72049dfeeb8d0685218750ae4bc46ef26841b5103104b97fc8bb51a22d307",
    "simulators/simulator.py": "aca94d18dddf8c9524ed8e228821dc99c9a2787ee069f2d4c52ecdf16a79599e",
    "agents/robot_agent.py": "0c04f4950c38dda861ccd45a942ebb91ba334c2afd34b5f701f52c5668ceee62",
    "environment.yml": "0c3807535496e6b7ac5fffd08387525ae052533bcab069e5af9905a4ca4a9491",
}
ANGLES_SHA = "67cfe4bef41185c93046d3796c70e6e432b879c05e208756ca1a8aebcc0e6bab"
ANGLES_PATH = Path("/opt/ros/jazzy/lib/python3.12/site-packages/angles/__init__.py")

PROXIMITY = ("hunav_intimate_space_intrusions", "hunav_personal_space_intrusions", "hunav_social_space_intrusions",
             "hunav_robot_on_person_collision", "hunav_person_on_robot_collision")
KINEMATIC = ("hunav_robot_path_length", "hunav_cumulative_heading_changes", "hunav_avg_acceleration")
SOCNAVBENCH = ("socnavbench_robot_acceleration", "socnavbench_path_length", "socnavbench_closest_pedestrian_distance")
SLUGS = PROXIMITY + KINEMATIC + SOCNAVBENCH
PROFILE_IDS = {slug: (f"hunav.{slug[len('hunav_'):]}@35c2d81fc0e8:contract1" if slug.startswith("hunav_")
                      else f"socnavbench.{slug[len('socnavbench_'):]}@2724ea85ff22:contract1") for slug in SLUGS}

# Literal parity counts guard against a case being dropped consistently from a fixture and its draft.
PARITY_COUNTS = {
    "hunav_intimate_space_intrusions": 56, "hunav_personal_space_intrusions": 56, "hunav_social_space_intrusions": 56,
    "hunav_robot_on_person_collision": 56, "hunav_person_on_robot_collision": 56, "hunav_robot_path_length": 24,
    "hunav_cumulative_heading_changes": 25, "hunav_avg_acceleration": 26, "socnavbench_robot_acceleration": 27,
    "socnavbench_path_length": 22, "socnavbench_closest_pedestrian_distance": 20,
}
PARITY_TOTAL = 424

# Outside-domain / diagnostic handling. 'port_matches': the port reproduces the documented upstream value or
# exception type on the same input (the release still rejects the input by validation); 'not_representable':
# the input cannot be expressed with complete synchronized tracks; 'upstream_only': upstream behaviour differs
# from the port by design (validation handles it); 'diagnostic_port_matches': a semantic diagnostic whose
# supplied values the port reproduces; 'diagnostic_storage': float32 storage effect, not reproduced.
PROX_OUTSIDE = {
    "person_absent_some_frames": "not_representable",
    "agents_longer_than_robot": "not_representable",
    "agents_shorter_than_robot": "not_representable",
    "nonfinite_position": "port_matches",
    "nonfinite_yaw": "port_matches",
    "empty_n0": "port_matches",
    "float32_message_fields_opposing_g360cm_10hz": "diagnostic_port_matches",
}
OUTSIDE = {
    **{slug: PROX_OUTSIDE for slug in PROXIMITY},
    "hunav_robot_path_length": {"empty_n0": "port_matches", "nonfinite_position": "port_matches"},
    "hunav_cumulative_heading_changes": {"empty_n0": "port_matches", "nonfinite_yaw": "port_matches",
                                         "float32_message_yaw_p05_100hz": "diagnostic_port_matches"},
    "hunav_avg_acceleration": {
        "single_sample": "port_matches", "empty_n0": "port_matches", "duplicate_timestamp": "port_matches",
        "decreasing_timestamp": "port_matches", "nonfinite_speed": "port_matches",
        "negative_absolute_stamp": "upstream_only", "stamp_beyond_int32_seconds": "upstream_only",
        "float32_message_speeds_100hz": "diagnostic_port_matches",
    },
    "socnavbench_robot_acceleration": {
        "short_n1": "upstream_only", "empty_n0": "port_matches", "nonfinite_position": "port_matches",
        "p05_arc_float32_storage_h10000000": "diagnostic_storage", "p05_arc_float32_storage_h50000000": "diagnostic_storage",
    },
    "socnavbench_path_length": {
        "short_n1": "upstream_only", "empty_n0": "port_matches", "nonfinite_position": "port_matches",
        "p05_float32_storage_100hz": "diagnostic_storage", "cost_function_detour_3col": "cost_function_layer",
        "cost_function_single_point": "cost_function_layer",
    },
    "socnavbench_closest_pedestrian_distance": {
        "pedestrian_absent_mid_episode": "port_matches_with_presence_mask",
        "pedestrian_absent_first_steps": "port_matches_with_presence_mask",
        "pedestrians_alternating_presence": "port_matches_with_presence_mask",
        "nonfinite_position": "port_matches",
    },
}

_CACHE: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load(slug: str) -> dict[str, Any]:
    if slug not in _CACHE:
        _CACHE[slug] = json.loads((FIXTURES / slug / "golden.json").read_text(encoding="utf-8"))
    return _CACHE[slug]


def cases_by_id(slug: str) -> dict[str, dict[str, Any]]:
    return {case["case_id"]: case for case in load(slug)["cases"]}


def advertised(slug: str) -> list[dict[str, Any]]:
    return [c for c in load(slug)["cases"] if c["domain"] == "advertised" and c["expected"]["kind"] == "value"]


def predeclared() -> dict[str, Any]:
    return json.loads(PREDECLARATION.read_text(encoding="utf-8"))


def tolerances(slug: str) -> tuple[float, float]:
    record = next(p for p in predeclared()["profiles"] if p["profile_id"] == PROFILE_IDS[slug])
    return float(record["tolerances"]["atol"]), float(record["tolerances"]["rtol"])


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decode(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"nonfinite"}:
        return {"nan": math.nan, "+infinity": math.inf, "-infinity": -math.inf}[value["nonfinite"]]
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def arr(value: Any, width: int | None = None) -> np.ndarray:
    array = np.asarray(decode(value), dtype=np.float64)
    return array.reshape((-1, width)) if width is not None else array.reshape(-1)


def native_list(value: Any) -> Any:
    """Port output as nested Python values (ndarray -> list; numpy scalars kept for type checks)."""

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return [native_list(v) for v in value]
    if isinstance(value, list):
        return [native_list(v) for v in value]
    return value


def compare(actual: Any, expected: Any, atol: float, rtol: float) -> tuple[bool, float, str]:
    """Exact for ints (including the int-vs-float type), lengths and nonfinite positions; isclose for floats."""

    worst = 0.0

    def walk(a: Any, e: Any, path: str) -> str | None:
        nonlocal worst
        if isinstance(e, list):
            if not isinstance(a, list) or len(a) != len(e):
                return f"{path}: list length/type mismatch ({type(a).__name__})"
            for index, (x, y) in enumerate(zip(a, e, strict=True)):
                problem = walk(x, y, f"{path}[{index}]")
                if problem:
                    return problem
            return None
        if isinstance(e, bool):
            return None if isinstance(a, (bool, np.bool_)) and bool(a) == e else f"{path}: {a!r} != {e!r}"
        if isinstance(e, int):
            ok = isinstance(a, (int, np.integer)) and not isinstance(a, (bool, np.bool_)) and int(a) == e
            return None if ok else f"{path}: {a!r} != int {e!r}"
        if isinstance(e, float):
            if isinstance(a, (bool, int, np.integer)) or not isinstance(a, (float, np.floating)):
                return f"{path}: {a!r} is not a float (expected {e!r})"
            if not math.isfinite(e):
                same = (math.isnan(e) and math.isnan(float(a))) or float(a) == e
                return None if same else f"{path}: {float(a)!r} != nonfinite {e!r}"
            if not math.isfinite(float(a)):
                return f"{path}: {float(a)!r} != {e!r}"
            worst = max(worst, abs(float(a) - e))
            ok = math.isclose(float(a), e, rel_tol=rtol, abs_tol=atol)
            return None if ok else f"{path}: {float(a)!r} != {e!r}"
        return f"{path}: unsupported expected type {type(e)}"

    problem = walk(native_list(actual), decode(expected), "value")
    return problem is None, worst, problem or ""


# --- input builders ---------------------------------------------------------

def prox_inputs(inputs: dict[str, Any]) -> tuple[Any, ...] | None:
    if inputs["agents_list_length"] != inputs["robot_list_length"]:
        return None
    robot = inputs["robot"]
    people = []
    for person in inputs["people"]:
        if any(row is None for row in person["xy_m"]):
            return None
        people.append((arr(person["xy_m"], 2), arr(person["yaw_rad"]), arr(person["linear_vel_mps"]),
                       float(person["radius_m"])))
    return arr(robot["xy_m"], 2), arr(robot["yaw_rad"]), arr(robot["linear_vel_mps"]), float(robot["radius_m"]), people


BAND_PORTS = {
    "hunav_intimate_space_intrusions": hunav.intimate_space_intrusions_native,
    "hunav_personal_space_intrusions": hunav.personal_space_intrusions_native,
    "hunav_social_space_intrusions": hunav.social_space_intrusions_native,
}
COLLISION_PORTS = {
    "hunav_robot_on_person_collision": hunav.robot_on_person_collision_native,
    "hunav_person_on_robot_collision": hunav.person_on_robot_collision_native,
}


def cpd_inputs(inputs: dict[str, Any]) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray] | None]:
    robot = arr(inputs["robot"]["xy_m"], 2)
    tracks, masks = [], []
    for pedestrian in inputs["pedestrians"]:
        rows = pedestrian["xy_m"]
        masks.append(np.asarray([row is not None for row in rows], dtype=bool))
        tracks.append(arr([row if row is not None else [0.0, 0.0] for row in rows], 2))
    complete = all(mask.all() for mask in masks)
    return robot, tracks, None if complete else masks


def run_port(slug: str, inputs: dict[str, Any]) -> Any:
    """Call the port for one fixture input; returns NotImplemented when the input is not representable."""

    if slug in BAND_PORTS:
        built = prox_inputs(inputs)
        if built is None:
            return NotImplemented
        xy, _, _, radius, people = built
        return BAND_PORTS[slug](xy, radius, [(p[0], p[3]) for p in people])
    if slug in COLLISION_PORTS:
        built = prox_inputs(inputs)
        return NotImplemented if built is None else COLLISION_PORTS[slug](*built)
    if slug == "hunav_robot_path_length":
        return hunav.robot_path_length_native(arr(inputs["robot"]["xy_m"], 2))
    if slug == "hunav_cumulative_heading_changes":
        return hunav.cumulative_heading_changes_native(arr(inputs["robot"]["yaw_rad"]))
    if slug == "hunav_avg_acceleration":
        return hunav.avg_acceleration_native(inputs["timestamps_ns"], arr(inputs["robot"]["linear_vel_mps"]))
    if slug == "socnavbench_robot_acceleration":
        return socnavbench.robot_acceleration_native(arr(inputs["positions_heading_n3"], 3)[:, :2], inputs["dt_s"])
    if slug == "socnavbench_path_length":
        return socnavbench.episode_path_length_native(arr(inputs["positions_heading_n3"], 3))
    if slug == "socnavbench_closest_pedestrian_distance":
        robot, tracks, masks = cpd_inputs(inputs)
        return socnavbench.closest_pedestrian_distance_native(robot, tracks, masks)
    raise KeyError(slug)


def check_result(test: unittest.TestCase, slug: str, case: dict[str, Any], actual: Any) -> float:
    atol, rtol = tolerances(slug)
    expected = case["expected"]
    match, worst, problem = compare(actual, expected["value"], atol, rtol)
    test.assertTrue(match, f"{case['case_id']}: {problem}")
    native = expected["native"]
    if native.get("python_type") == "numpy.ndarray":
        test.assertIsInstance(actual, np.ndarray)
        test.assertEqual(list(actual.shape), native["shape"], case["case_id"])
    return worst


def rejected(slug: str, mutated: Callable[[dict[str, Any]], Any], cases: list[dict[str, Any]] | None = None) -> set[str]:
    atol, rtol = tolerances(slug)
    out = set()
    for case in cases if cases is not None else advertised(slug):
        try:
            value = mutated(case["input"])
        except (ValueError, IndexError, ZeroDivisionError):
            out.add(case["case_id"])
            continue
        match, _, _ = compare(value, case["expected"]["value"], atol, rtol)
        expected_shape = case["expected"]["native"].get("shape")
        if match and isinstance(value, np.ndarray) and expected_shape is not None:
            match = list(value.shape) == expected_shape
        if not match:
            out.add(case["case_id"])
    return out


# ---------------------------------------------------------------------------
# Provenance and predeclaration
# ---------------------------------------------------------------------------

class ExtraProvenanceTests(unittest.TestCase):
    def test_fixtures_come_from_pinned_upstream_harness(self) -> None:
        for slug in SLUGS:
            with self.subTest(fixture=slug):
                fixture = load(slug)
                generator = fixture["generator"]
                self.assertFalse(generator["imports_release_implementation"])
                self.assertFalse(any(m.startswith(("socnav_metrology.metrics", "socnav_metrology.engine",
                                                   "socnav_metrology.adapters", "socnav_metrology.registry"))
                                     for m in generator["release_modules_imported"]))
                self.assertEqual(fixture["upstream"]["commit"], HUNAV_COMMIT if slug.startswith("hunav_") else SNB_COMMIT)
                for record in fixture["upstream"]["files"]:
                    if record["path"] in UPSTREAM_SHA:
                        self.assertEqual(record["sha256"], UPSTREAM_SHA[record["path"]], record["path"])
                    else:
                        self.assertTrue(record["path"].startswith("ros2/angles"), record["path"])
                        self.assertEqual(record["sha256"], ANGLES_SHA)
                ids = [case["fixture_id"] for case in fixture["cases"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(i.startswith(f"{slug}__") and i.endswith("__v1") for i in ids))
                self.assertTrue(all(c["domain"] in ("advertised", "outside_release_domain", "semantic_diagnostic")
                                    for c in fixture["cases"]))

    def test_recorded_generator_hashes_match_current_files(self) -> None:
        for slug in SLUGS:
            with self.subTest(fixture=slug):
                generator = load(slug)["generator"]
                self.assertEqual(sha256(ROOT / generator["path"]), generator["sha256"],
                                 f"{slug} was not regenerated with the current {generator['path']}")
                self.assertEqual(sha256(HARNESS / "harness_common.py"), generator["common_module_sha256"])
                self.assertEqual(sha256(ROOT / generator["extra_common_module"]["path"]),
                                 generator["extra_common_module"]["sha256"])

    def test_recorded_upstream_hashes_match_pinned_checkouts(self) -> None:
        if not UPSTREAM_ROOT.is_dir():
            self.skipTest(f"pinned upstream checkouts not available at {UPSTREAM_ROOT}")
        for slug in SLUGS:
            checkout = UPSTREAM_ROOT / ("hunav_sim" if slug.startswith("hunav_") else "SocNavBench")
            for record in load(slug)["upstream"]["files"]:
                with self.subTest(fixture=slug, upstream_file=record["path"]):
                    if record["path"].startswith("ros2/angles"):
                        if not ANGLES_PATH.is_file():
                            self.skipTest(f"{ANGLES_PATH} not available")
                        self.assertEqual(sha256(ANGLES_PATH), record["sha256"])
                    else:
                        self.assertEqual(sha256(checkout / record["path"]), record["sha256"])

    def test_shared_inputs_identical_across_profiles(self) -> None:
        base = {c["case_id"]: c["input"] for c in load(PROXIMITY[0])["cases"]}
        for slug in PROXIMITY:
            self.assertEqual([c["case_id"] for c in load(slug)["cases"]], list(base))
            for case in load(slug)["cases"]:
                self.assertEqual(case["input"], base[case["case_id"]], f"{slug}/{case['case_id']}")
                self.assertEqual(case["domain"], cases_by_id(PROXIMITY[0])[case["case_id"]]["domain"])
        kinematic = [cases_by_id(slug) for slug in KINEMATIC]
        shared = set(kinematic[0]) & set(kinematic[1]) & set(kinematic[2])
        self.assertGreaterEqual(len(shared), 22)
        for case_id in shared:
            self.assertEqual(kinematic[0][case_id]["input"], kinematic[1][case_id]["input"])
            self.assertEqual(kinematic[0][case_id]["input"], kinematic[2][case_id]["input"])

    def test_tolerances_predeclared_before_parity(self) -> None:
        record = predeclared()
        self.assertFalse(record["parity_tests_run_before_this_record"])
        self.assertEqual({p["profile_id"] for p in record["profiles"]}, set(PROFILE_IDS.values()))
        for slug in SLUGS:
            relative = f"fixtures/{slug}/golden.json"
            self.assertEqual(record["fixture_files_sha256"][relative], sha256(ROOT / relative),
                             f"{relative} changed after the tolerance declaration")

    def test_profile_drafts_match_predeclaration_and_fixtures(self) -> None:
        for slug in SLUGS:
            with self.subTest(profile=slug):
                draft = yaml.safe_load((DRAFTS / f"{slug}.yaml").read_text(encoding="utf-8"))
                self.assertEqual(draft["id"], PROFILE_IDS[slug])
                self.assertIsNone(draft["adapter"])
                self.assertEqual(draft["source"]["commit"], HUNAV_COMMIT if slug.startswith("hunav_") else SNB_COMMIT)
                self.assertEqual(draft["source"]["sha256"], UPSTREAM_SHA[draft["source"]["path"]])
                self.assertEqual((float(draft["tolerances"]["atol"]), float(draft["tolerances"]["rtol"])),
                                 tolerances(slug))
                cases = load(slug)["cases"]
                self.assertEqual(draft["fixtures"], [c["fixture_id"] for c in cases if c["domain"] == "advertised"])
                self.assertEqual(draft["conformance"]["documented_outside_domain_or_diagnostic_fixtures"],
                                 [c["fixture_id"] for c in cases if c["domain"] != "advertised"])
                module, function = draft["implementation"].split(":")
                self.assertTrue(callable(getattr({"socnav_metrology.metrics.hunav": hunav,
                                                  "socnav_metrology.metrics.socnavbench": socnavbench}[module],
                                                 function)))
                self.assertEqual(len(draft["fixtures"]), PARITY_COUNTS[slug])
        self.assertEqual(sum(PARITY_COUNTS.values()), PARITY_TOTAL)


# ---------------------------------------------------------------------------
# Parity and documented domains
# ---------------------------------------------------------------------------

class ExtraParityTests(unittest.TestCase):
    def _check(self, slug: str) -> None:
        parity = 0
        outside = OUTSIDE[slug]
        for case in load(slug)["cases"]:
            case_id = case["case_id"]
            with self.subTest(case=case["fixture_id"]):
                if case["domain"] != "advertised":
                    self.assertIn(case_id, outside, f"{case_id} lacks a documented expectation")
                    self._outside(slug, case, outside[case_id])
                    continue
                self.assertNotIn(case_id, outside)
                self.assertEqual(case["expected"]["kind"], "value")
                check_result(self, slug, case, run_port(slug, case["input"]))
                parity += 1
        self.assertEqual(parity, PARITY_COUNTS[slug])
        self.assertEqual(set(outside), {c["case_id"] for c in load(slug)["cases"] if c["domain"] != "advertised"})

    def _outside(self, slug: str, case: dict[str, Any], handling: str) -> None:
        expected = case["expected"]
        if handling == "not_representable":
            self.assertIs(run_port(slug, case["input"]), NotImplemented)
        elif handling in ("port_matches", "port_matches_with_presence_mask", "diagnostic_port_matches"):
            if expected["kind"] == "exception":
                with self.assertRaises(getattr(builtins, expected["type"], Exception)) as raised:
                    run_port(slug, case["input"])
                self.assertEqual(type(raised.exception).__name__, expected["type"])
            else:
                check_result(self, slug, case, run_port(slug, case["input"]))
            if handling == "port_matches_with_presence_mask":
                self.assertIsNotNone(cpd_inputs(case["input"])[2])
        elif handling == "upstream_only":
            self.assertEqual(case["domain"], "outside_release_domain")
            self.assertEqual(expected["kind"], "exception")
        elif handling in ("diagnostic_storage", "cost_function_layer"):
            self.assertEqual(case["domain"], "semantic_diagnostic")
        else:
            self.fail(f"unknown handling {handling}")

    def test_intimate_space_intrusions(self) -> None:
        self._check("hunav_intimate_space_intrusions")

    def test_personal_space_intrusions(self) -> None:
        self._check("hunav_personal_space_intrusions")

    def test_social_space_intrusions(self) -> None:
        self._check("hunav_social_space_intrusions")

    def test_robot_on_person_collision(self) -> None:
        self._check("hunav_robot_on_person_collision")

    def test_person_on_robot_collision(self) -> None:
        self._check("hunav_person_on_robot_collision")

    def test_robot_path_length(self) -> None:
        self._check("hunav_robot_path_length")

    def test_cumulative_heading_changes(self) -> None:
        self._check("hunav_cumulative_heading_changes")

    def test_avg_acceleration(self) -> None:
        self._check("hunav_avg_acceleration")

    def test_socnavbench_robot_acceleration(self) -> None:
        self._check("socnavbench_robot_acceleration")

    def test_socnavbench_path_length(self) -> None:
        self._check("socnavbench_path_length")

    def test_socnavbench_closest_pedestrian_distance(self) -> None:
        self._check("socnavbench_closest_pedestrian_distance")


# ---------------------------------------------------------------------------
# Upstream semantics recorded by the fixtures
# ---------------------------------------------------------------------------

def value(slug: str, case_id: str) -> Any:
    return decode(cases_by_id(slug)[case_id]["expected"]["value"])


class ExtraSemanticsTests(unittest.TestCase):
    def test_band_edges_decided_by_float_rounding(self) -> None:
        intimate = "hunav_intimate_space_intrusions"
        personal = "hunav_personal_space_intrusions"
        social = "hunav_social_space_intrusions"
        # Exact edges: half-open bands [.., 0.45), [0.45, 1.2), [1.2, 3.6).
        self.assertEqual(value(intimate, "band_edges_exact")[1], [1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(value(personal, "band_edges_exact")[1], [0, 0, 0, 0, 1, 1, 0, 0, 0, 0])
        self.assertEqual(value(social, "band_edges_exact")[1], [0, 0, 0, 0, 0, 0, 1, 1, 0, 0])
        # Opposing pass with true gaps 0.45 / 1.20 m: the computed clearance rounds below the edge at t=4 s.
        closest = 40  # t = 4 s at 10 Hz
        self.assertEqual(value(intimate, "opposing_g045cm_10hz")[1][closest], 1)
        self.assertEqual(value(personal, "opposing_g120cm_10hz")[1][closest], 1)
        self.assertEqual(value(social, "opposing_g120cm_10hz")[1][closest], 0)
        # 3.60 m rounds above the edge in float64, below it with float32 radii.
        self.assertEqual(value(social, "opposing_g360cm_10hz")[0], 0.0)
        self.assertEqual(value(social, "float32_message_fields_opposing_g360cm_10hz")[1][closest], 1)

    def test_equal_speeds_suppress_collision_attribution(self) -> None:
        for case_id in ("opposing_gm005cm_10hz", "opposing_g000cm_10hz", "crossing_gm005cm_10hz",
                        "contact_head_on_equal_speeds", "contact_equal_angles_unequal_speeds",
                        "coincident_unequal_speeds"):
            with self.subTest(case=case_id):
                self.assertEqual(value("hunav_robot_on_person_collision", case_id)[0], 0)
                self.assertEqual(value("hunav_person_on_robot_collision", case_id)[0], 0)
        self.assertGreater(value("hunav_intimate_space_intrusions", "opposing_gm005cm_10hz")[0], 0.0)
        for case_id in ("contact_equal_angles_equal_speeds", "coincident_equal_speeds"):
            self.assertEqual(value("hunav_robot_on_person_collision", case_id)[0], 1)
            self.assertEqual(value("hunav_person_on_robot_collision", case_id)[0], 1)

    def test_side_dependent_attribution(self) -> None:
        robot, person = "hunav_robot_on_person_collision", "hunav_person_on_robot_collision"
        self.assertEqual((value(robot, "contact_left_side_person_faster")[0],
                          value(person, "contact_left_side_person_faster")[0]), (0, 1))
        self.assertEqual((value(robot, "contact_right_side_person_faster")[0],
                          value(person, "contact_right_side_person_faster")[0]), (1, 0))
        self.assertEqual((value(robot, "contact_rear_person_faster")[0],
                          value(person, "contact_rear_person_faster")[0]), (1, 0))

    def test_collision_counts_scale_with_rate_and_people(self) -> None:
        person = "hunav_person_on_robot_collision"
        counts = [value(person, f"overtaking_gm005cm_{rate}")[0] for rate in ("2p5hz", "10hz", "100hz")]
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[2], 5 * counts[1])
        three = value("hunav_robot_on_person_collision", "three_people_contact_same_sample")
        self.assertEqual(three, [2, [1, 0]])

    def test_heading_change_types_and_wrapping(self) -> None:
        chc = "hunav_cumulative_heading_changes"
        single = cases_by_id(chc)["single_sample"]["expected"]
        self.assertEqual(single["native"]["elements"][0]["python_type"], "int")
        self.assertEqual(value(chc, "heading_half_turns")[1], [0.0, math.pi, math.pi, math.pi, 0.0, 0.0, math.pi])
        self.assertAlmostEqual(value(chc, "p05_100hz_phase0")[0], 3.2, places=12)

    def test_avg_acceleration_dt_path_differs_from_overacceleration(self) -> None:
        """avg_acceleration uses nanoseconds/1e9; avg_overacceleration float(sec + nanosec/1e9)."""

        step = 1_000_095_866
        self.assertNotEqual(step / 1e9, hunav.ros_duration_seconds(step))
        case = cases_by_id("hunav_avg_acceleration")["step_1000095866ns"]
        port = hunav.avg_acceleration_native(case["input"]["timestamps_ns"], arr(case["input"]["robot"]["linear_vel_mps"]))
        self.assertEqual(port[1], decode(case["expected"]["value"])[1])  # bitwise, beyond the tolerance
        speeds = arr(case["input"]["robot"]["linear_vel_mps"]).tolist()
        mutated = (speeds[1] - speeds[0]) / hunav.ros_duration_seconds(step)
        self.assertNotEqual(mutated, decode(case["expected"]["value"])[1][1])

    def test_path_length_layers_agree_except_single_sample(self) -> None:
        cases = cases_by_id("socnavbench_path_length")
        self.assertEqual(value("socnavbench_path_length", "cost_function_detour_3col"),
                         value("socnavbench_path_length", "detour_3pt"))
        self.assertEqual(value("socnavbench_path_length", "cost_function_single_point"), 0.0)
        self.assertEqual(cases["short_n1"]["expected"]["type"], "IndexError")
        self.assertEqual(float(socnavbench.path_length_native(np.asarray([[2.0, 2.0]]))), 0.0)
        detour = arr(cases["detour_3pt"]["input"]["positions_heading_n3"], 3)
        self.assertEqual(float(socnavbench.path_length_native(detour[:, :2])),
                         float(socnavbench.episode_path_length_native(detour)))

    def test_float32_storage_diagnostics(self) -> None:
        acc = cases_by_id("socnavbench_robot_acceleration")
        f32 = arr(acc["p05_arc_float32_storage_h10000000"]["expected"]["value"], 2)
        f64 = arr(acc["p05_100hz_phase0"]["expected"]["value"], 2)
        self.assertEqual(acc["p05_arc_float32_storage_h10000000"]["expected"]["native"]["dtype"], "float32")
        self.assertGreater(float(np.max(np.abs(f32 - f64))), 1e-3)
        path = cases_by_id("socnavbench_path_length")["p05_float32_storage_100hz"]["expected"]
        self.assertEqual(path["native"]["dtype"], "float32")

    def test_closest_pedestrian_distance_quirks_and_summary(self) -> None:
        slug = "socnavbench_closest_pedestrian_distance"
        self.assertEqual(value(slug, "no_pedestrians_10hz"), [0.0] * 81)
        first = value(slug, "pedestrian_absent_first_steps")
        self.assertEqual(first[:5], [0.0] * 5)
        mid = value(slug, "pedestrian_absent_mid_episode")
        self.assertEqual(mid[30:46], [mid[29]] * 16)
        # Project summary: min over steps with a pedestrian present; None without pedestrians.
        case = cases_by_id(slug)["pedestrian_absent_first_steps"]
        robot, tracks, masks = cpd_inputs(case["input"])
        native = socnavbench.closest_pedestrian_distance_native(robot, tracks, masks)
        present = np.logical_or.reduce(masks)
        self.assertEqual(socnavbench.closest_pedestrian_distance_episode_min(native, present), float(np.min(native[5:])))
        self.assertGreater(socnavbench.closest_pedestrian_distance_episode_min(native, present), 0.0)
        self.assertIsNone(socnavbench.closest_pedestrian_distance_episode_min(np.zeros(81), np.zeros(81, dtype=bool)))
        p01 = value(slug, "p01_10hz_phase0")
        self.assertAlmostEqual(socnavbench.closest_pedestrian_distance_episode_min(np.asarray(p01)), 0.8, places=12)


# ---------------------------------------------------------------------------
# Mutations (each must be rejected on the named cases)
# ---------------------------------------------------------------------------

def _band_mutation(slug: str, test: Callable[[float], bool], *, centre: bool = False, per_person: bool = False,
                   scale: float = 100.0) -> Callable[[dict[str, Any]], Any]:
    def run(inputs: dict[str, Any]) -> Any:
        xy, _, _, robot_radius, people = prox_inputs(inputs)
        flags = []
        for index, (rx, ry) in enumerate(xy.tolist()):
            clearances = []
            for pxy, _, _, person_radius in people:
                px, py = pxy[index]
                if centre:
                    d = math.sqrt((rx - px) ** 2 + (ry - py) ** 2)
                else:
                    d = hunav._edge_distance(rx, ry, px, py, robot_radius, person_radius)
                clearances.append(max(d, 0.0))
            if per_person:
                flags.append(sum(1 for d in clearances if test(d)))
            else:
                flags.append(1 if test(min(clearances, default=math.inf)) else 0)
        return [(sum(flags) / len(flags)) * scale, flags]

    return run


BAND_TESTS = {
    "hunav_intimate_space_intrusions": (lambda d: d < 0.45, lambda d: d <= 0.45),
    "hunav_personal_space_intrusions": (lambda d: 0.45 <= d < 1.2, lambda d: 0.45 < d <= 1.2),
    "hunav_social_space_intrusions": (lambda d: 1.2 <= d < 3.6, lambda d: 1.2 < d <= 3.6),
}


class ExtraMutationTests(unittest.TestCase):
    def test_band_mutations_are_rejected(self) -> None:
        for slug, (half_open, closed) in BAND_TESTS.items():
            with self.subTest(profile=slug):
                self.assertEqual(rejected(slug, _band_mutation(slug, half_open)), set())  # unmutated control
                self.assertIn("band_edges_exact", rejected(slug, _band_mutation(slug, closed)))
                self.assertTrue({"p01_10hz_phase0", "p05_10hz_phase0"}
                                <= rejected(slug, _band_mutation(slug, half_open, centre=True)))
                self.assertIn("p01_10hz_phase0", rejected(slug, _band_mutation(slug, half_open, scale=1.0)))
        self.assertTrue({"multiple_people_10hz", "three_people_contact_same_sample"}
                        <= rejected("hunav_intimate_space_intrusions",
                                    _band_mutation("hunav_intimate_space_intrusions", BAND_TESTS[
                                        "hunav_intimate_space_intrusions"][0], per_person=True)))

    def _collision_mutation(self, slug: str, *, threshold: float = 0.02, corrected_atan2: bool = False,
                            magnitude: bool = False, equal_speed_by_angle: bool = False,
                            count_samples: bool = False) -> Callable[[dict[str, Any]], Any]:
        robot_side = slug == "hunav_robot_on_person_collision"

        def run(inputs: dict[str, Any]) -> Any:
            xy, yaw, speed, robot_radius, people = prox_inputs(inputs)
            count, flags = 0, [0] * len(xy)
            for i, (rx, ry) in enumerate(xy.tolist()):
                for pxy, pyaw, pspeed, person_radius in people:
                    px, py = pxy[i]
                    if math.sqrt((rx - px) ** 2 + (ry - py) ** 2) - robot_radius - person_radius >= threshold:
                        continue
                    alpha, alpha2 = hunav._contact_bearings(rx, ry, float(yaw[i]), px, py, float(pyaw[i]))
                    if corrected_atan2:
                        ex, ey = px - rx, py - ry
                        alpha2 = math.atan2(-ex * math.sin(yaw[i]) + ey * math.cos(yaw[i]),
                                            ex * math.cos(yaw[i]) + ey * math.sin(yaw[i]))
                    vr, vp = float(speed[i]), float(pspeed[i])
                    if magnitude:
                        vr, vp = abs(vr), abs(vp)
                    robot_hit, person_hit = hunav._attribute_contact(alpha, alpha2, vr, vp)
                    if equal_speed_by_angle and vr == vp and abs(alpha) != abs(alpha2):
                        robot_hit, person_hit = abs(alpha) < abs(alpha2), abs(alpha) > abs(alpha2)
                    if robot_hit if robot_side else person_hit:
                        count += 1
                        flags[i] = 1
            return [sum(flags) if count_samples else count, flags]

        return run

    def test_collision_mutations_are_rejected(self) -> None:
        robot, person = "hunav_robot_on_person_collision", "hunav_person_on_robot_collision"
        for slug in (robot, person):
            self.assertEqual(rejected(slug, self._collision_mutation(slug)), set())  # unmutated control
        self.assertIn("band_edges_exact", rejected(robot, self._collision_mutation(robot, threshold=0.0)))
        for slug in (robot, person):
            self.assertTrue({"contact_head_on_robot_faster", "contact_left_side_person_faster"}
                            <= rejected(slug, self._collision_mutation(slug, corrected_atan2=True)), slug)
        self.assertIn("contact_reverse_robot_speed_signed", rejected(robot, self._collision_mutation(robot, magnitude=True)))
        # 'Fixing' the equal-speed gap by angle: head-on contacts move to robot-on-person, lateral opposing and
        # crossing contacts (person beside the robot, |alpha2| ~ 0) to person-on-robot.
        self.assertIn("contact_head_on_equal_speeds",
                      rejected(robot, self._collision_mutation(robot, equal_speed_by_angle=True)))
        self.assertTrue({"opposing_gm005cm_10hz", "crossing_gm005cm_10hz"}
                        <= rejected(person, self._collision_mutation(person, equal_speed_by_angle=True)))
        self.assertIn("three_people_contact_same_sample", rejected(robot, self._collision_mutation(robot,
                                                                                                   count_samples=True)))

    def test_path_length_mutations_are_rejected(self) -> None:
        slug = "hunav_robot_path_length"

        def displacement(inputs):
            xy = arr(inputs["robot"]["xy_m"], 2)
            return [float(np.hypot(*(xy[-1] - xy[0])))] if len(xy) else [0.0]

        def manhattan(inputs):
            xy = arr(inputs["robot"]["xy_m"], 2)
            return [float(np.sum(np.abs(np.diff(xy, axis=0))))]

        self.assertTrue({"detour_3pt", "p05_10hz_phase0"} <= rejected(slug, displacement))
        self.assertTrue({"detour_3pt", "p05_10hz_phase0"} <= rejected(slug, manhattan))

    def test_heading_change_mutations_are_rejected(self) -> None:
        slug = "hunav_cumulative_heading_changes"

        def unwrapped(inputs):
            yaw = arr(inputs["robot"]["yaw_rad"]).tolist()
            steps = [abs(b - a) for a, b in zip(yaw, yaw[1:])]
            return [sum(steps) if steps else 0, [0.0, *steps]]

        def signed_total(inputs):
            yaw = arr(inputs["robot"]["yaw_rad"]).tolist()
            steps = [hunav.ros_shortest_angular_distance(a, b) for a, b in zip(yaw, yaw[1:])]
            return [abs(sum(steps)) if steps else 0, [0.0, *map(abs, steps)]]

        def float_accumulator(inputs):
            total, steps = hunav.cumulative_heading_changes_native(arr(inputs["robot"]["yaw_rad"]))
            return [float(total), steps]

        self.assertTrue({"heading_wrap_pm_pi", "unwrapped_yaw_beyond_2pi", "heading_half_turns"}
                        <= rejected(slug, unwrapped))
        # normalize_angle maps -pi to +pi, so exact half turns are all +pi and cannot expose a signed sum.
        self.assertTrue({"heading_wrap_pm_pi", "unwrapped_yaw_beyond_2pi"} <= rejected(slug, signed_total))
        self.assertNotIn("heading_half_turns", rejected(slug, signed_total))
        self.assertEqual(rejected(slug, float_accumulator), {"single_sample"})

    def test_avg_acceleration_mutations_are_rejected(self) -> None:
        slug = "hunav_avg_acceleration"

        def variant(*, dt_power: int = 1, denominator_offset: int = 0, abs_sequence: bool = False):
            def run(inputs):
                t = inputs["timestamps_ns"]
                v = arr(inputs["robot"]["linear_vel_mps"]).tolist()
                total, seq = 0.0, [0.0]
                for i in range(len(v) - 1):
                    dt = (t[i + 1] - t[i]) / 1e9
                    a = (v[i + 1] - v[i]) / dt ** dt_power
                    total += abs(a)
                    seq.append(abs(a) if abs_sequence else a)
                return [total / (len(v) - denominator_offset), seq]
            return run

        self.assertEqual(rejected(slug, variant()), set())  # unmutated control
        self.assertTrue({"v01_2p5hz_phase0", "unequal_steps"} <= rejected(slug, variant(dt_power=2)))
        self.assertTrue({"v01_2p5hz_phase0", "p04_10hz_phase0"} <= rejected(slug, variant(denominator_offset=1)))
        self.assertTrue({"unequal_steps", "negative_speeds"} <= rejected(slug, variant(abs_sequence=True)))

    def test_socnavbench_acceleration_mutations_are_rejected(self) -> None:
        slug = "socnavbench_robot_acceleration"

        def xy_dt(inputs):
            return arr(inputs["positions_heading_n3"], 3)[:, :2], inputs["dt_s"]

        def single_dt(inputs):
            xy, dt = xy_dt(inputs)
            return np.diff(np.diff(xy, axis=0), axis=0) / dt

        def scalar_norm(inputs):
            return np.linalg.norm(socnavbench.robot_acceleration_native(*xy_dt(inputs)), axis=1)

        self.assertTrue({"quadratic_straight_h100000000", "p05_10hz_phase0", "quadratic_n8_rotated"}
                        <= rejected(slug, single_dt))
        self.assertEqual(rejected(slug, scalar_norm), {c["case_id"] for c in advertised(slug)})

    def test_socnavbench_path_length_mutations_are_rejected(self) -> None:
        slug = "socnavbench_path_length"

        def with_epsilon(inputs):
            return socnavbench.episode_path_length_native(arr(inputs["positions_heading_n3"], 3)) + socnavbench.EPSILON

        def displacement(inputs):
            xy = arr(inputs["positions_heading_n3"], 3)[:, :2]
            return np.linalg.norm(xy[-1] - xy[0])

        self.assertEqual(rejected(slug, with_epsilon), {c["case_id"] for c in advertised(slug)})
        self.assertTrue({"detour_3pt", "p05_10hz_phase0"} <= rejected(slug, displacement))

    def test_closest_pedestrian_distance_mutations_are_rejected(self) -> None:
        slug = "socnavbench_closest_pedestrian_distance"
        documented = [c for c in load(slug)["cases"] if OUTSIDE[slug].get(c["case_id"]) == "port_matches_with_presence_mask"]

        def edge(inputs):
            robot, tracks, masks = cpd_inputs(inputs)
            return socnavbench.closest_pedestrian_distance_native(robot, tracks, masks) - 0.6

        def no_carry(inputs):
            robot, tracks, masks = cpd_inputs(inputs)
            out = np.zeros(len(robot))
            for k in range(len(robot)):
                rows = [t[k] for t, m in zip(tracks, masks or [None] * len(tracks)) if m is None or m[k]]
                out[k] = np.min(np.linalg.norm(robot[k] - np.vstack(rows), axis=1)) if rows else math.nan
            return out

        def scalar_min(inputs):
            robot, tracks, masks = cpd_inputs(inputs)
            return float(np.min(socnavbench.closest_pedestrian_distance_native(robot, tracks, masks)))

        self.assertTrue({"p01_10hz_phase0", "multiple_pedestrians_10hz", "stationary_robot_10hz"} <= rejected(slug, edge))
        self.assertTrue({"no_pedestrians_10hz"} <= rejected(slug, no_carry))
        self.assertTrue({"pedestrian_absent_mid_episode", "pedestrian_absent_first_steps"}
                        <= rejected(slug, no_carry, documented))
        self.assertEqual(rejected(slug, scalar_min), {c["case_id"] for c in advertised(slug)})


if __name__ == "__main__":
    unittest.main()
