"""SRPB upstream conformance: golden parity, documented outcomes and named-case mutations.

Expected values come only from the dev harness that compiles and executes the
pinned, unmodified SRPB / social_nav_utils / people_msgs_utils C++ sources
(dev/upstream_harness/srpb). These tests read the recorded fixtures; they do not
compile C++. Tolerances are read from evidence/srpb-tolerance-predeclaration.json,
which was written before the port existed.
"""

from __future__ import annotations

import hashlib
import json
import math
import unittest
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from socnav_metrology.experiments import scenarios
from socnav_metrology.metrics import srpb


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
PREDECLARATION = ROOT / "evidence" / "srpb-tolerance-predeclaration.json"
PROFILE_DRAFTS = ROOT / "dev" / "upstream_harness" / "srpb" / "profile-drafts"
SRPB_COMMIT = "92db40f9a069d8f4427a09548a32505b2ecf951d"

SLUGS = {
    "srpb_personal_space_intrusion": "srpb.personal_space_intrusion@92db40f9a069:contract1",
    "srpb_velocity_smoothness": "srpb.velocity_smoothness@92db40f9a069:contract1",
    "srpb_heading_change_smoothness": "srpb.heading_change_smoothness@92db40f9a069:contract1",
    "srpb_cumulative_heading_change": "srpb.cumulative_heading_change@92db40f9a069:contract1",
    "srpb_path_linear_length": "srpb.path_linear_length@92db40f9a069:contract1",
    "srpb_motion_efficiency": "srpb.motion_efficiency@92db40f9a069:contract1",
    "srpb_goal_reached": "srpb.goal_reached@92db40f9a069:contract1",
}

# Parity outcomes collected by the parity tests (max abs diff per case), for reporting.
REPORT: dict[str, dict[str, Any]] = {}


def load(slug: str) -> dict[str, Any]:
    return json.loads((FIXTURES / slug / "golden.json").read_text(encoding="utf-8"))


def decode(value: Any) -> Any:
    if isinstance(value, dict) and set(value) == {"nonfinite"}:
        return {"nan": math.nan, "+infinity": math.inf, "-infinity": -math.inf}[value["nonfinite"]]
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def tolerance(slug: str) -> tuple[float, float]:
    record = json.loads(PREDECLARATION.read_text(encoding="utf-8"))
    entry = next(p for p in record["profiles"] if p["profile_id"] == SLUGS[slug])
    return float(entry["tolerances"]["atol"]), float(entry["tolerances"]["rtol"])


def compare(actual: Any, expected: Any, atol: float, rtol: float) -> tuple[bool, float]:
    """Structure and nonfinite positions must match exactly; finite elements within tolerance."""

    worst = 0.0

    def walk(a: Any, e: Any) -> bool:
        nonlocal worst
        if isinstance(e, list):
            return isinstance(a, list) and len(a) == len(e) and all(walk(x, y) for x, y in zip(a, e))
        if isinstance(a, list):
            return False
        a, e = float(a), float(e)
        if math.isnan(e) or math.isnan(a):
            return math.isnan(e) and math.isnan(a)
        if math.isinf(e) or math.isinf(a):
            return a == e
        worst = max(worst, abs(a - e))
        return math.isclose(a, e, rel_tol=rtol, abs_tol=atol)

    return walk(actual, decode(expected)), worst


def channel(robot: dict[str, Any], name: str) -> list[float]:
    value = robot[name]
    n = len(robot["t_s"])
    return [float(v) for v in decode(value)] if isinstance(value, list) else [float(value)] * n


def people_rows(inputs: dict[str, Any]) -> list[srpb.PersonRow]:
    rows = inputs["people"]["rows"]
    assert inputs["people"]["columns"] == ["t_s", "name", "x", "y", "yaw", "vx", "vy", "cov_xx", "cov_xy",
                                           "cov_yx", "cov_yy"]
    return [srpb.PersonRow(r[0], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]) for r in rows]


def robot_xy(robot: dict[str, Any]) -> np.ndarray:
    return np.column_stack((channel(robot, "x"), channel(robot, "y"))) if robot["t_s"] else np.zeros((0, 2))


# Native port evaluation of one fixture input, per metric.
def run_vsm(inputs: dict[str, Any]) -> Any:
    r = inputs["robot"]
    return srpb.velocity_smoothness_native(r["t_s"], channel(r, "vx"), channel(r, "vy"))


def run_hsm(inputs: dict[str, Any]) -> Any:
    r = inputs["robot"]
    return srpb.heading_change_smoothness_native(r["t_s"], channel(r, "vth"))


def run_chc(inputs: dict[str, Any]) -> Any:
    r = inputs["robot"]
    return srpb.cumulative_heading_change_native(r["t_s"], channel(r, "yaw"))


def run_plen(inputs: dict[str, Any]) -> Any:
    r = inputs["robot"]
    return srpb.path_linear_length_native(r["t_s"], robot_xy(r))


def run_mef(inputs: dict[str, Any]) -> Any:
    return srpb.motion_efficiency_native(inputs["robot"]["t_s"])


def run_goal(inputs: dict[str, Any]) -> Any:
    r = inputs["robot"]
    params = inputs["parameters"]
    goal_xy = np.column_stack((channel(r, "goal_x"), channel(r, "goal_y"))) if r["t_s"] else np.zeros((0, 2))
    return srpb.goal_reached_native(r["t_s"], robot_xy(r), channel(r, "yaw"), goal_xy, channel(r, "goal_yaw"),
                                    params["goal_tolerance_xy"], params["goal_tolerance_yaw"])


def run_psi(inputs: dict[str, Any]) -> Any:
    if "components" in inputs:
        values = []
        for row in inputs["components"]["rows"]:
            *reals, unify = row
            values.append([srpb.personal_space_intrusion_scale(*reals, bool(unify), normalize=False),
                           srpb.personal_space_intrusion_scale(*reals, bool(unify), normalize=True)])
        return values
    r = inputs["robot"]
    return srpb.personal_space_intrusion_native(r["t_s"], robot_xy(r), people_rows(inputs),
                                                inputs["parameters"]["personal_space_threshold"])


RUNNERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "srpb_velocity_smoothness": run_vsm,
    "srpb_heading_change_smoothness": run_hsm,
    "srpb_cumulative_heading_change": run_chc,
    "srpb_path_linear_length": run_plen,
    "srpb_motion_efficiency": run_mef,
    "srpb_goal_reached": run_goal,
    "srpb_personal_space_intrusion": run_psi,
}


def cases(slug: str, *, domain: str | None = None) -> dict[str, dict[str, Any]]:
    return {c["case_id"]: c for c in load(slug)["cases"] if domain is None or c["domain"] == domain}


class ProvenanceTests(unittest.TestCase):
    def test_fixtures_come_from_pinned_upstream_harness(self) -> None:
        for slug in SLUGS:
            with self.subTest(fixture=slug):
                fixture = load(slug)
                self.assertFalse(fixture["generator"]["imports_release_implementation"])
                self.assertEqual(fixture["upstream"]["commit"], SRPB_COMMIT)
                self.assertEqual(fixture["upstream"]["dependencies"]["social_nav_utils"]["commit"],
                                 "2da250222b9640ee99eb04b067d56d2f397f9487")
                self.assertEqual(fixture["upstream"]["dependencies"]["people_msgs_utils"]["commit"],
                                 "754340d96f532d00a626dfbc575786c6dae88302")
                paths = {f["path"] for f in fixture["upstream"]["files"]}
                self.assertIn("srpb_evaluation/src/rewinder.cpp", paths)
                self.assertIn("src/gaussians.cpp", paths)
                self.assertTrue(all(len(f["sha256"]) == 64 for f in fixture["upstream"]["files"]))
                ids = [c["fixture_id"] for c in fixture["cases"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(i.startswith(f"{slug}__") and i.endswith("__v1") for i in ids))

    def test_fixtures_unchanged_since_tolerance_predeclaration(self) -> None:
        record = json.loads(PREDECLARATION.read_text(encoding="utf-8"))
        self.assertFalse(record["parity_tests_run_before_this_record"])
        self.assertFalse(record["port_existed_before_this_record"])
        for path, digest in record["fixture_files_sha256"].items():
            with self.subTest(fixture=path):
                self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest)
        self.assertEqual({p["profile_id"] for p in record["profiles"]}, set(SLUGS.values()))

    def test_profile_draft_tolerances_equal_predeclaration(self) -> None:
        record = json.loads(PREDECLARATION.read_text(encoding="utf-8"))
        for entry in record["profiles"]:
            with self.subTest(profile=entry["profile_id"]):
                draft = yaml.safe_load((ROOT / entry["file"]).read_text(encoding="utf-8"))
                self.assertEqual(draft["id"], entry["profile_id"])
                self.assertEqual(draft["tolerances"]["atol"], entry["tolerances"]["atol"])
                self.assertEqual(draft["tolerances"]["rtol"], entry["tolerances"]["rtol"])
                advertised = {c["fixture_id"] for c in load(Path(entry["fixture_file"]).parent.name)["cases"]
                              if c["domain"] == "advertised"}
                self.assertEqual(set(draft["fixtures"]), advertised)

    def test_psi_expected_values_come_from_the_gcc12_O0_build(self) -> None:
        fixture = load("srpb_personal_space_intrusion")
        upstream = fixture["upstream"]
        self.assertEqual(upstream["primary_build"], "gcc12")
        epilogue = upstream["builds"]["gcc12"]["return_less_overload_epilogue"]
        self.assertEqual(epilogue[-3:], ["movq   %rax,%xmm0", "leave", "ret"])
        self.assertIn("movq   %xmm0,%rax", upstream["builds"]["gcc12"]["inner_template_epilogue"])
        outcomes = {row["config"]: row for row in upstream["toolchain_matrix"]}
        self.assertEqual(outcomes["host-gcc13"]["component_outcome"]["signal"], "SIGILL")
        self.assertTrue(all(math.isnan(decode(v)) for pair in
                            outcomes["host-gcc13-noreach-traps"]["component_outcome"]["value"] for v in pair))
        self.assertEqual(outcomes["host-gcc13-snu-O3"]["component_outcome"]["kind"], "abnormal_termination")
        self.assertEqual(outcomes["gcc12-snu-O3"]["component_outcome"]["kind"], "abnormal_termination")
        self.assertIn("without returning a value", " ".join(outcomes["host-gcc13-ubsan"]["stderr_head"]))
        # The gcc12 values reproduce the upstream unit-test expectations (1e-5 in the upstream test).
        unit = cases("srpb_personal_space_intrusion")["component_upstream_unit_test_vectors"]["expected"]["value"]
        for (raw, _), reference in zip(unit, (0.122746777488856, 0.0106003940784025, 0.0956295)):
            self.assertAlmostEqual(raw, reference, delta=1e-5)


class AnalyticInputTests(unittest.TestCase):
    """Fixture inputs for P01-P05 are the project's analytic encounters (dev copy checked bitwise)."""

    def _grid(self, fixture_case: dict[str, Any]) -> np.ndarray:
        return scenarios.seconds(np.asarray(fixture_case["input"]["robot"]["timestamps_ns"], dtype=np.int64))

    def test_psi_positions_headings_and_person_velocity(self) -> None:
        for case_id, item in cases("srpb_personal_space_intrusion").items():
            if not case_id.startswith("p0") or "_phase0" not in case_id:
                continue
            scenario = scenarios.POSITION_SCENARIOS[case_id[:3].upper()]
            with self.subTest(case=case_id):
                t = self._grid(item)
                np.testing.assert_array_equal(item["input"]["robot"]["t_s"], t)
                robot = scenario.robot.position(t)
                np.testing.assert_array_equal(channel(item["input"]["robot"], "x"), robot[:, 0])
                np.testing.assert_array_equal(channel(item["input"]["robot"], "y"), robot[:, 1])
                rows = np.asarray([r[2:7] for r in item["input"]["people"]["rows"]], dtype=np.float64)
                person = scenario.person
                np.testing.assert_array_equal(rows[:, 0:2], person.position(t))
                np.testing.assert_array_equal(rows[:, 2], scenarios.heading(person, t))
                np.testing.assert_array_equal(rows[:, 3:5], person.velocity(t))

    def test_robot_heading_and_body_speed(self) -> None:
        for slug, name in (("srpb_cumulative_heading_change", "yaw"), ("srpb_velocity_smoothness", "vx")):
            for case_id, item in cases(slug).items():
                if not case_id.startswith("p0") or "_phase0" not in case_id:
                    continue
                scenario = scenarios.POSITION_SCENARIOS[case_id[:3].upper()]
                with self.subTest(fixture=slug, case=case_id):
                    t = self._grid(item)
                    if name == "yaw":
                        expected = scenarios.heading(scenario.robot, t)
                    else:
                        v = scenario.robot.velocity(t)
                        expected = np.hypot(v[:, 0], v[:, 1])
                    np.testing.assert_array_equal(channel(item["input"]["robot"], name), expected)


class ParityTests(unittest.TestCase):
    """Every recorded upstream outcome, in every domain, is reproduced by the port."""

    def _parity(self, slug: str) -> dict[str, Any]:
        atol, rtol = tolerance(slug)
        report = REPORT.setdefault(slug, {})
        for item in load(slug)["cases"]:
            expected = item["expected"]
            with self.subTest(case=item["fixture_id"]):
                if expected["kind"] == "value":
                    match, worst = compare(RUNNERS[slug](item["input"]), expected["value"], atol, rtol)
                    self.assertTrue(match, f"{item['case_id']}: max abs diff {worst}")
                    report[item["case_id"]] = {"outcome": "parity", "domain": item["domain"], "max_abs_diff": worst}
                elif expected["kind"] == "exception":
                    with self.assertRaises(RuntimeError) as raised:
                        RUNNERS[slug](item["input"])
                    self.assertEqual(expected["type"], "St13runtime_error")
                    self.assertEqual(str(raised.exception).strip(), expected["message"].strip())
                    report[item["case_id"]] = {"outcome": "exception_reproduced", "domain": item["domain"]}
                elif expected["kind"] == "indeterminate":
                    with self.assertRaises(srpb.UpstreamIndeterminate):
                        RUNNERS[slug](item["input"])
                    observed = list(expected["observations"].values())
                    self.assertNotEqual(observed[0], observed[1])
                    report[item["case_id"]] = {"outcome": "indeterminate_refused", "domain": item["domain"]}
                else:
                    self.fail(f"{item['case_id']}: unhandled expected kind {expected['kind']}")
        return report

    def test_velocity_smoothness(self) -> None:
        self.assertEqual(len(self._parity("srpb_velocity_smoothness")), 28)

    def test_heading_change_smoothness(self) -> None:
        self.assertEqual(len(self._parity("srpb_heading_change_smoothness")), 28)

    def test_cumulative_heading_change(self) -> None:
        self.assertEqual(len(self._parity("srpb_cumulative_heading_change")), 29)

    def test_path_linear_length(self) -> None:
        self.assertEqual(len(self._parity("srpb_path_linear_length")), 29)

    def test_motion_efficiency(self) -> None:
        self.assertEqual(len(self._parity("srpb_motion_efficiency")), 27)

    def test_goal_reached(self) -> None:
        self.assertEqual(len(self._parity("srpb_goal_reached")), 36)

    def test_personal_space_intrusion(self) -> None:
        self.assertEqual(len(self._parity("srpb_personal_space_intrusion")), 51)


def rejected(slug: str, mutant: Callable[[dict[str, Any]], Any], case_ids: set[str] | None = None) -> set[str]:
    """Case ids whose recorded value the mutant fails to reproduce (value cases only)."""

    atol, rtol = tolerance(slug)
    out = set()
    for case_id, item in cases(slug).items():
        if item["expected"]["kind"] != "value" or (case_ids is not None and case_id not in case_ids):
            continue
        with np.errstate(all="ignore"):
            match, _ = compare(mutant(item["input"]), item["expected"]["value"], atol, rtol)
        if not match:
            out.add(case_id)
    return out


class RobotMetricMutationTests(unittest.TestCase):
    def test_velocity_smoothness_mean_over_n(self) -> None:
        def mutant(inputs):
            n = len(inputs["robot"]["t_s"])
            return run_vsm(inputs) * (n - 1) / n if n >= 2 else run_vsm(inputs)

        self.assertTrue({"p04_10hz_phase0", "v01_10hz_phase0", "n2", "irregular_timestamps"}
                        <= rejected("srpb_velocity_smoothness", mutant))

    def test_velocity_smoothness_world_frame_velocity(self) -> None:
        """Rotating the logged body-frame velocity into the world frame (a tempting adapter error)."""

        def mutant(inputs):
            r = inputs["robot"]
            yaw = scenarios.heading(scenarios.ARC, np.asarray(r["t_s"], dtype=np.float64))
            vx, vy = np.asarray(channel(r, "vx")), np.asarray(channel(r, "vy"))
            return srpb.velocity_smoothness_native(r["t_s"], vx * np.cos(yaw) - vy * np.sin(yaw),
                                                   vx * np.sin(yaw) + vy * np.cos(yaw))

        arc_cases = {"p05_10hz_phase0", "p05_100hz_phase0", "v03_10hz_phase0"}  # robot on the ARC motion
        self.assertEqual(rejected("srpb_velocity_smoothness", mutant, arc_cases), arc_cases)

    def test_heading_change_smoothness_without_quaternion_round_trip(self) -> None:
        def mutant(inputs):
            r = inputs["robot"]
            t, w = r["t_s"], channel(r, "vth")
            total = sum(abs(w[k + 1] - w[k]) / (t[k + 1] - t[k]) for k in range(len(t) - 1))
            return total / (len(t) - 1)

        self.assertIn("yaw_rate_beyond_pi_wrap",
                      rejected("srpb_heading_change_smoothness", mutant, {"yaw_rate_beyond_pi_wrap", "n2"}))

    def test_heading_change_smoothness_dt_squared(self) -> None:
        def mutant(inputs):
            r = inputs["robot"]
            t = r["t_s"]
            return srpb.heading_change_smoothness_native(t, channel(r, "vth")) / (t[1] - t[0])

        self.assertTrue({"n2", "varying_yaw_rate_10hz"} <= rejected("srpb_heading_change_smoothness", mutant,
                                                                    {"n2", "varying_yaw_rate_10hz"}))

    def test_cumulative_heading_change_angle_unwrapping_repair(self) -> None:
        """A silent 'repair' using shortest angular distances removes the 2*pi wrap artefact."""

        def mutant(inputs):
            yaw = [srpb.quaternion_yaw(v) for v in channel(inputs["robot"], "yaw")]
            return sum(abs(srpb.shortest_angular_distance(a, b)) for a, b in zip(yaw, yaw[1:]))

        self.assertTrue({"p05_2p5hz_phase0", "p05_10hz_phase0", "p05_100hz_phase0", "v03_100hz_phase0",
                         "unwrapped_yaw_input_crossing_pi", "wrapped_yaw_input_crossing_pi"}
                        <= rejected("srpb_cumulative_heading_change", mutant))

    def test_cumulative_heading_change_raw_yaw(self) -> None:
        def mutant(inputs):
            yaw = channel(inputs["robot"], "yaw")
            return sum(abs(b - a) for a, b in zip(yaw, yaw[1:]))

        self.assertIn("unwrapped_yaw_input_crossing_pi", rejected("srpb_cumulative_heading_change", mutant))

    def test_path_linear_length_displacement(self) -> None:
        def mutant(inputs):
            xy = robot_xy(inputs["robot"])
            return float(np.hypot(*(xy[-1] - xy[0]))) if len(xy) else 0.0

        self.assertTrue({"p05_10hz_phase0", "zigzag_path", "irregular_timestamps"}
                        <= rejected("srpb_path_linear_length", mutant))

    def test_motion_efficiency_sample_count_times_step(self) -> None:
        def mutant(inputs):
            t = inputs["robot"]["t_s"]
            return len(t) * (t[1] - t[0]) if len(t) > 1 else 0.0

        self.assertTrue({"p01_10hz_phase0", "v01_100hz_phase0", "irregular_timestamps", "n2"}
                        <= rejected("srpb_motion_efficiency", mutant))

    def test_goal_reached_raw_yaw_difference(self) -> None:
        def mutant(inputs):
            r = inputs["robot"]
            if len(r["t_s"]) < 2:
                return run_goal(inputs)
            value, xy_violated, _ = run_goal(inputs)
            yaw_violated = abs(channel(r, "goal_yaw")[-1] - channel(r, "yaw")[-1]) > inputs["parameters"][
                "goal_tolerance_yaw"]
            return [float(not xy_violated and not yaw_violated), xy_violated, float(yaw_violated)]

        self.assertIn("yaw_across_pi", rejected("srpb_goal_reached", mutant))

    def test_goal_reached_first_goal(self) -> None:
        """Reading the goal of the first sample instead of the last (the goal field is logged per sample)."""

        def mutant(inputs):
            r = inputs["robot"]
            if len(r["t_s"]) < 2:
                return run_goal(inputs)
            n = len(r["t_s"])
            goal_xy = np.tile([channel(r, "goal_x")[0], channel(r, "goal_y")[0]], (n, 1))
            return srpb.goal_reached_native(r["t_s"], robot_xy(r), channel(r, "yaw"), goal_xy,
                                            [channel(r, "goal_yaw")[0]] * n, inputs["parameters"]["goal_tolerance_xy"],
                                            inputs["parameters"]["goal_tolerance_yaw"])

        self.assertIn("goal_changes_over_time", rejected("srpb_goal_reached", mutant))

    def test_goal_reached_class_default_tolerance(self) -> None:
        def mutant(inputs):
            r = inputs["robot"]
            goal_xy = np.column_stack((channel(r, "goal_x"), channel(r, "goal_y")))
            return srpb.goal_reached_native(r["t_s"], robot_xy(r), channel(r, "yaw"), goal_xy, channel(r, "goal_yaw"),
                                            0.1, inputs["parameters"]["goal_tolerance_yaw"])

        self.assertTrue({"goal_offset_xy_0p19", "goal_offset_xy_exactly_0p2"} <= rejected("srpb_goal_reached", mutant))

    def test_goal_reached_evaluated_for_short_logs(self) -> None:
        """Evaluating the tolerance even when Rewinder refuses fewer than two samples."""

        def mutant(inputs):
            r = inputs["robot"]
            if len(r["t_s"]) != 1:
                return run_goal(inputs)
            distance = float(np.hypot(channel(r, "x")[0] - channel(r, "goal_x")[0],
                                      channel(r, "y")[0] - channel(r, "goal_y")[0]))
            return [float(distance <= 0.2), float(distance > 0.2), 0.0]

        self.assertIn("n1", rejected("srpb_goal_reached", mutant))


def psi_with(inputs: dict[str, Any], *, value: Callable[[float, float, srpb.PersonRow], float] | None = None,
             carry_over: bool = True, max_init: float | None = None, episode_duration: bool = False) -> list[float]:
    """PSI re-assembled from port primitives with one named semantic change.

    carry_over=False resets the per-step container at the last robot sample
    (with a backward dt); episode_duration normalises by t[N-1]-t[0]; max_init
    replaces the numeric_limits<double>::min() initialiser of the maximum.
    """

    value = value or srpb.person_intrusion
    r = inputs["robot"]
    t = [float(v) for v in r["t_s"]]
    xy = robot_xy(r)
    people = people_rows(inputs)
    n, m = len(t), len(people)
    timed: list[tuple[float, list[float]]] = []
    current_dt, current, cursor = 0.0, [], 0
    for k in range(n if n >= 2 else 0):
        if k < n - 1:
            current_dt = t[k + 1] - t[k]
            current = []
        elif not carry_over:
            current_dt = t[k] - t[k - 1]
            current = []
        if cursor < m and people[cursor].t == t[k]:
            while cursor < m and people[cursor].t == t[k]:
                current.append(value(float(xy[k, 0]), float(xy[k, 1]), people[cursor]))
                cursor += 1
            if current:
                timed.append((current_dt, list(current)))
    stats = srpb.gaussian_statistics(timed, inputs["parameters"]["personal_space_threshold"])
    maximum = stats.maximum
    total = stats.total
    if episode_duration and timed:
        total = sum(max(values) * (dt / (t[-1] - t[0])) for dt, values in timed)
    if max_init is not None:
        maximum = max([max_init] + [v for _, values in timed for v in values])
    return [total * 100.0, stats.minimum * 100.0, maximum * 100.0, stats.violations * 100.0]


def symmetric_front_value(robot_x: float, robot_y: float, person: srpb.PersonRow) -> float:
    """Repair of RelativeLocation::isFront to |angle| <= pi/2 (Kirby's intended front half-plane)."""

    var_front, var_rear, var_side = srpb.srpb_personal_space_variances(person.vx, person.vy)
    yaw = srpb.quaternion_yaw(person.yaw)
    front = abs(srpb.relative_location_angle(person.x, person.y, yaw, robot_x, robot_y)) <= srpb.M_PI_2
    variance = var_front if front else var_rear
    rot = (math.cos(yaw), -math.sin(yaw), math.sin(yaw), math.cos(yaw))
    cov = srpb._mat_add((person.cov_xx, person.cov_xy, person.cov_yx, person.cov_yy),
                        srpb._mat_mul(srpb._mat_mul(rot, (variance, 0.0, 0.0, var_side)), srpb._transpose(rot)))
    return srpb.gaussian_2d((robot_x, robot_y), (person.x, person.y), cov) / srpb.gaussian_2d(
        (person.x, person.y), (person.x, person.y), cov)


class PersonalSpaceMutationTests(unittest.TestCase):
    SLUG = "srpb_personal_space_intrusion"

    def _episode_rejections(self, mutant: Callable[[dict[str, Any]], Any]) -> set[str]:
        episode_ids = {cid for cid, c in cases(self.SLUG).items() if "components" not in c["input"]}
        return rejected(self.SLUG, lambda inputs: run_psi(inputs) if "components" in inputs else mutant(inputs),
                        episode_ids)

    def test_port_primitives_reassemble_the_recorded_values(self) -> None:
        """Guard for the mutation harness itself: the unmutated re-assembly matches every value case."""

        episode = {cid for cid, c in cases(self.SLUG).items()
                   if "components" not in c["input"] and c["expected"]["kind"] == "value"}
        self.assertEqual(self._episode_rejections(lambda inputs: psi_with(inputs)) & episode, set())

    def test_symmetric_front_repair_is_rejected(self) -> None:
        self.assertTrue({"p01_mirrored_10hz", "p01_mirrored_100hz"}
                        <= self._episode_rejections(lambda inputs: psi_with(inputs, value=symmetric_front_value)))

    def test_mirrored_encounter_differs_from_p01(self) -> None:
        values = {cid: decode(c["expected"]["value"]) for cid, c in cases(self.SLUG).items()
                  if cid in ("p01_10hz_phase0", "p01_mirrored_10hz")}
        self.assertEqual(values["p01_10hz_phase0"][2], values["p01_mirrored_10hz"][2])  # same closest approach
        self.assertGreater(values["p01_mirrored_10hz"][0] - values["p01_10hz_phase0"][0], 2.0)

    def test_last_sample_carry_over_is_required(self) -> None:
        self.assertTrue({"p01_10hz_phase0", "p03_100hz_phase0", "two_people_p01_p03_10hz"}
                        <= self._episode_rejections(lambda inputs: psi_with(inputs, carry_over=False)))

    def test_episode_duration_normalisation_is_rejected(self) -> None:
        """Weighting by dt / (t_last - t_first) instead of dt / (sum of dt over steps with detections).

        (Forward versus backward dt cannot be distinguished: every PSI fixture uses a regular grid.)
        """

        self.assertTrue({"person_absent_3s_to_5s_10hz", "p01_10hz_phase0", "p05_2p5hz_phase0"}
                        <= self._episode_rejections(lambda inputs: psi_with(inputs, episode_duration=True)))

    def test_velocity_independent_variance_is_rejected(self) -> None:
        def fixed(robot_x, robot_y, person):
            return srpb.person_intrusion(robot_x, robot_y, person._replace(vx=0.0, vy=0.0))

        self.assertTrue({"p01_10hz_phase0", "p02_100hz_phase0", "p03_2p5hz_phase0"}
                        <= self._episode_rejections(lambda inputs: psi_with(inputs, value=fixed)))

    def test_ignoring_pose_covariance_is_rejected(self) -> None:
        def no_cov(robot_x, robot_y, person):
            return srpb.person_intrusion(robot_x, robot_y, person._replace(cov_xx=0.0, cov_xy=0.0, cov_yx=0.0,
                                                                           cov_yy=0.0))

        self.assertIn("p01_person_covariance_10hz",
                      self._episode_rejections(lambda inputs: psi_with(inputs, value=no_cov)))

    def test_unnormalised_gaussian_is_rejected(self) -> None:
        def raw(robot_x, robot_y, person):
            var_front, var_rear, var_side = srpb.srpb_personal_space_variances(person.vx, person.vy)
            return srpb.personal_space_intrusion_scale(person.x, person.y, srpb.quaternion_yaw(person.yaw),
                                                       person.cov_xx, person.cov_xy, person.cov_yx, person.cov_yy,
                                                       var_front, var_rear, var_side, robot_x, robot_y, True,
                                                       normalize=False)

        self.assertTrue({"p01_10hz_phase0", "p05_100hz_phase0"}
                        <= self._episode_rejections(lambda inputs: psi_with(inputs, value=raw)))

    def test_zero_initialised_maximum_is_rejected(self) -> None:
        """Initialising max_elem with 0.0 (or lowest()) instead of numeric_limits<double>::min()."""

        self.assertIn("far_stationary_person_underflow",
                      self._episode_rejections(lambda inputs: psi_with(inputs, max_init=0.0)))

    def test_component_without_scale_unification_is_rejected(self) -> None:
        def mutant(inputs):
            return [[srpb.personal_space_intrusion_scale(*row[:-1], False, normalize=False),
                     srpb.personal_space_intrusion_scale(*row[:-1], False, normalize=True)]
                    for row in inputs["components"]["rows"]]

        component_ids = {cid for cid, c in cases(self.SLUG).items() if "components" in c["input"]}
        self.assertEqual(rejected(self.SLUG, mutant, component_ids), component_ids)


if __name__ == "__main__":
    unittest.main()
