"""CrowdNav++ upstream conformance: golden parity, documented domains and named mutations.

Expected values come only from the dev harness that executes pinned upstream
code (dev/upstream_harness/crowdnav_pp). Tolerances are read from the draft
profiles and must equal evidence/crowdnav_pp-tolerance-predeclaration.json.
"""

from __future__ import annotations

import functools
import json
import math
import unittest
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from socnav_metrology.metrics import crowdnav_pp as cpp

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
DRAFTS = ROOT / "dev" / "upstream_harness" / "crowdnav_pp" / "profile-drafts"
PREDECLARATION = ROOT / "evidence" / "crowdnav_pp-tolerance-predeclaration.json"
METRICS = ("episode_outcome", "navigation_time", "intrusion_ratio", "social_distance_during_intrusions",
           "path_length")
COMMIT = "390773137be04ed14e27620dc5fd7c5e1a5b1f62"
PINNED = {
    "crowd_sim/envs/crowd_sim_var_num.py": "6ce1e2545f287e0a81b3fce91c05e1e16eeefe2441da9f3497ac5520611a737a",
    "crowd_sim/envs/crowd_sim.py": "096f694ca8f92b98eb715af9314fa86f96b1fbf825d5a01ed52b036e91d0973d",
    "rl/evaluation.py": "1d939d54ee6348069a2b00ceb48e3e9e6cefece70f4787cc2063cacee5b9ce35",
    "rl/networks/dummy_vec_env.py": "c93133484f022a1ce8cd496248e6c00abca7bafbc31fd48ca50705c212328f45",
}
ADVERTISED_COUNT = 45
# Outside-domain cases: release strict-mode error code and the upstream behaviour recorded by the harness.
OUTSIDE = {
    "p01_2p5hz_default_pred_timestep": ("pred_interval_zero", "ValueError"),
    "no_terminal_event_in_recording": ("no_terminal_event", "RecordingExhausted"),
    "future_window_short_nonterminal": ("future_window_exhausted", "value"),
    "same_span_recording": ("future_window_exhausted", "value"),
    "invisible_sentinel_phantom": ("invisible_sentinel_within_threshold", "value"),
    "nonfinite_person_position": ("nonfinite_input", "value"),
}
PARITY: dict[str, dict[str, float]] = {metric: {} for metric in METRICS}


# ---------------------------------------------------------------------------
# Fixture access and comparison
# ---------------------------------------------------------------------------


@functools.cache
def fixture(metric: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"crowdnav_pp_{metric}" / "golden.json").read_text(encoding="utf-8"))


@functools.cache
def draft(metric: str) -> dict[str, Any]:
    return yaml.safe_load((DRAFTS / f"crowdnav_pp_{metric}.yaml").read_text(encoding="utf-8"))


def tolerances(metric: str) -> tuple[float, float]:
    record = draft(metric)["tolerances"]
    return float(record["atol"]), float(record["rtol"])


def cases_by_id(metric: str) -> dict[str, dict[str, Any]]:
    return {case["case_id"]: case for case in fixture(metric)["cases"]}


def decode(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"nonfinite"}:
            return {"nan": math.nan, "+infinity": math.inf, "-infinity": -math.inf}[value["nonfinite"]]
        return {key: decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def compare(actual: Any, expected: Any, atol: float, rtol: float) -> tuple[bool, float, str]:
    """Recursive comparison: discrete leaves exact, numeric leaves by math.isclose. Returns (match, max|diff|, where)."""

    worst = 0.0

    def walk(a: Any, e: Any, where: str) -> str | None:
        nonlocal worst
        if isinstance(e, dict):
            if not isinstance(a, dict) or set(a) != set(e):
                return f"{where}: keys {sorted(a) if isinstance(a, dict) else type(a)} != {sorted(e)}"
            for key in e:
                problem = walk(a[key], e[key], f"{where}.{key}")
                if problem:
                    return problem
            return None
        if isinstance(e, list):
            if not isinstance(a, (list, tuple)) or len(a) != len(e):
                return f"{where}: length {len(a) if isinstance(a, (list, tuple)) else type(a)} != {len(e)}"
            for index, (x, y) in enumerate(zip(a, e)):
                problem = walk(x, y, f"{where}[{index}]")
                if problem:
                    return problem
            return None
        if e is None:
            return None if a is None else f"{where}: {a!r} != None"
        if isinstance(e, bool):
            same = isinstance(a, (bool, np.bool_)) and bool(a) == e
            return None if same else f"{where}: {a!r} != {e!r}"
        if isinstance(e, str):
            return None if a == e else f"{where}: {a!r} != {e!r}"
        if isinstance(a, (bool, np.bool_, str)) or a is None:
            return f"{where}: {a!r} != {e!r}"
        a, e = float(a), float(e)
        if math.isnan(e) or math.isnan(a):
            return None if math.isnan(e) and math.isnan(a) else f"{where}: {a!r} != {e!r}"
        if math.isinf(e) or math.isinf(a):
            return None if a == e else f"{where}: {a!r} != {e!r}"
        worst = max(worst, abs(a - e))
        return None if math.isclose(a, e, rel_tol=rtol, abs_tol=atol) else f"{where}: {a!r} != {e!r}"

    problem = walk(actual, decode(expected), "value")
    return problem is None, worst, problem or ""


# ---------------------------------------------------------------------------
# Fixture inputs -> port calls
# ---------------------------------------------------------------------------


def params_of(inputs: dict[str, Any]) -> cpp.CrowdNavPPParams:
    p = inputs["params"]
    return cpp.CrowdNavPPParams(
        time_step=inputs["time_step_s"], time_limit=p["time_limit_s"], robot_radius=p["robot_radius_m"],
        humans_config_radius=p["humans_config_radius_m"], predict_steps=p["predict_steps"],
        pred_timestep=p["pred_timestep_s"], sensor_range=p["sensor_range_m"], robot_fov_factor=p["robot_fov_factor"],
        kinematics=p["kinematics"])


def arrays_of(ep: dict[str, Any]) -> tuple[np.ndarray, tuple[float, float], np.ndarray, list[float], Any]:
    robot = np.asarray(decode(ep["robot"]["xy_m"]), dtype=np.float64).reshape((-1, 2))
    goal = tuple(ep["robot"]["goal_xy_m"])
    people = ep["humans"]
    if people:
        xy = np.stack([np.asarray(decode(h["xy_m"]), dtype=np.float64).reshape((-1, 2)) for h in people])
    else:
        xy = np.zeros((0, 0, 2))
    return robot, goal, xy, [h["radius_m"] for h in people], ep["phantom_reset_robot_xy_m"]


def metric_values(inputs: dict[str, Any], traces: list[cpp.EpisodeTrace],
                  path_fn: Callable[..., Any] | None = None,
                  pooled_fn: Callable[[list[list[Any]]], Any] | None = None) -> dict[str, Any]:
    """Port outputs arranged like the fixture 'value' records."""

    path_fn = path_fn or cpp.evaluation_path_length
    episodes = inputs["episodes"]
    robots = [arrays_of(ep)[0] for ep in episodes]
    resets = [ep["phantom_reset_robot_xy_m"] for ep in episodes]
    outcome = [cpp.episode_outcome(t) for t in traces]
    nav = [cpp.navigation_time(t) for t in traces]
    ratio = [cpp.intrusion_ratio(t) for t in traces]
    social = [cpp.social_distance_during_intrusions(t) for t in traces]
    paths = [{"path_length_m": path_fn(robot, t, reset), "phantom_reset_robot_xy_m": reset}
             for robot, t, reset in zip(robots, traces, resets)]
    if len(traces) == 1:
        return {"episode_outcome": outcome[0], "navigation_time": nav[0], "intrusion_ratio": ratio[0],
                "social_distance_during_intrusions": social[0], "path_length": paths[0]}
    scores = [cpp.EpisodeScores(t.outcome, n["recorded_time_s"], p["path_length_m"], r["intrusion_ratio_percent"],
                                tuple(s["per_intrusion_min_centre_distance_m"]))
              for t, n, p, r, s in zip(traces, nav, paths, ratio, social)]
    agg = cpp.aggregate_native(scores, traces[0].params.time_limit)
    pooled_mean = agg["social_distance"] if pooled_fn is None else pooled_fn([list(s.min_dists) for s in scores])
    return {
        "episode_outcome": {"per_episode": outcome, "success_rate": agg["success_rate"],
                            "collision_rate": agg["collision_rate"], "timeout_rate": agg["timeout_rate"],
                            "collision_cases": agg["collision_cases"], "timeout_cases": agg["timeout_cases"]},
        "navigation_time": {"per_episode": nav, "avg_nav_time_s": agg["nav_time"]},
        "intrusion_ratio": {"per_episode": ratio, "mean_intrusion_ratio_percent": agg["intrusion_ratio"]},
        "social_distance_during_intrusions": {"per_episode": social, "pooled_min_dist": agg["pooled_min_dist"],
                                              "pooled_mean_m": pooled_mean},
        "path_length": {"per_episode": paths, "mean_path_length_m": agg["path_length"]},
        "_aggregate": agg,
    }


@functools.cache
def port_run(case_id: str, strict: bool) -> tuple[list[cpp.EpisodeTrace], dict[str, Any]]:
    inputs = cases_by_id("episode_outcome")[case_id]["input"]
    params = params_of(inputs)
    traces = []
    for ep in inputs["episodes"]:
        robot, goal, people, radii, _ = arrays_of(ep)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # coincident/NaN visibility divisions, as upstream
            traces.append(cpp.simulate_episode(robot, goal, people, radii, params, strict=strict))
    return traces, metric_values(inputs, traces)


# ---------------------------------------------------------------------------
# Provenance and predeclaration
# ---------------------------------------------------------------------------


class ProvenanceTests(unittest.TestCase):
    def test_fixtures_come_from_pinned_upstream_harness(self) -> None:
        for metric in METRICS:
            with self.subTest(metric=metric):
                doc = fixture(metric)
                self.assertFalse(doc["generator"]["imports_release_implementation"])
                self.assertEqual(doc["upstream"]["commit"], COMMIT)
                self.assertEqual(doc["profile_id"], draft(metric)["id"])
                hashes = {item["path"]: item["sha256"] for item in doc["upstream"]["files"]}
                for path, sha in PINNED.items():
                    self.assertEqual(hashes[path], sha)
                self.assertEqual(draft(metric)["source"]["sha256"], hashes[draft(metric)["source"]["path"]])
                ids = [case["fixture_id"] for case in doc["cases"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(i.endswith("__v1") for i in ids))
                advertised = [c["fixture_id"] for c in doc["cases"] if c["domain"] == "advertised"]
                outside = [c["fixture_id"] for c in doc["cases"] if c["domain"] != "advertised"]
                self.assertEqual(advertised, draft(metric)["fixtures"])
                self.assertEqual(outside, draft(metric)["documented_outside_domain_fixtures"])

    def test_metric_files_share_identical_inputs(self) -> None:
        reference = {c["case_id"]: c["input"] for c in fixture("episode_outcome")["cases"]}
        for metric in METRICS[1:]:
            with self.subTest(metric=metric):
                self.assertEqual({c["case_id"]: c["input"] for c in fixture(metric)["cases"]}, reference)

    def test_tolerances_match_predeclaration(self) -> None:
        record = json.loads(PREDECLARATION.read_text(encoding="utf-8"))
        self.assertFalse(record["parity_tests_run_before_this_record"])
        declared = {p["profile_id"]: p["tolerances"] for p in record["profiles"]}
        for metric in METRICS:
            with self.subTest(metric=metric):
                tol = draft(metric)["tolerances"]
                self.assertEqual((tol["atol"], tol["rtol"]), (declared[draft(metric)["id"]]["atol"],
                                                              declared[draft(metric)["id"]]["rtol"]))

    def test_fixture_files_unchanged_since_predeclaration(self) -> None:
        import hashlib

        record = json.loads(PREDECLARATION.read_text(encoding="utf-8"))
        for relative, sha in record["fixture_files_sha256"].items():
            with self.subTest(fixture=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), sha)

    def test_time_step_equals_integer_grid(self) -> None:
        for case in fixture("episode_outcome")["cases"]:
            inputs = case["input"]
            self.assertEqual(inputs["sample_step_ns"] / 1e9, inputs["time_step_s"], case["case_id"])

    def test_encounter_inputs_match_release_scenarios(self) -> None:
        """Dev-only analytic copies used by the harness agree with socnav_metrology.experiments.scenarios."""

        from socnav_metrology.experiments import scenarios

        for case in fixture("episode_outcome")["cases"]:
            scenario = case["input"]["scenario"].get("scenario")
            if scenario not in scenarios.POSITION_SCENARIOS:
                continue
            with self.subTest(case=case["case_id"]):
                spec = scenarios.POSITION_SCENARIOS[scenario]
                ep = case["input"]["episodes"][0]
                robot, _, people, _, _ = arrays_of(ep)
                step = case["input"]["sample_step_ns"]
                t_robot = np.arange(len(robot), dtype=np.int64) * step / 1e9
                t_person = np.arange(people.shape[1], dtype=np.int64) * step / 1e9
                np.testing.assert_allclose(robot, spec.robot.position(t_robot), rtol=0, atol=1e-12)
                np.testing.assert_allclose(people[0], spec.person.position(t_person), rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Golden parity and documented domains
# ---------------------------------------------------------------------------


class GoldenParityTests(unittest.TestCase):
    def _check_metric(self, metric: str) -> None:
        atol, rtol = tolerances(metric)
        parity = 0
        for case in fixture(metric)["cases"]:
            case_id, expected = case["case_id"], case["expected"]
            with self.subTest(case=case["fixture_id"]):
                if case["domain"] == "advertised":
                    self.assertNotIn(case_id, OUTSIDE)
                    self.assertEqual(expected["kind"], "value")
                    _, values = port_run(case_id, True)
                    match, worst, problem = compare(values[metric], expected["value"], atol, rtol)
                    self.assertTrue(match, f"{case_id}: {problem}")
                    PARITY[metric][case_id] = worst
                    parity += 1
                    continue
                code, upstream = OUTSIDE[case_id]
                with self.assertRaises(cpp.CrowdNavPPDomainError) as raised:
                    port_run(case_id, True)
                self.assertEqual(raised.exception.code, code)
                if upstream == "value":
                    self.assertEqual(expected["kind"], "value")
                    _, values = port_run(case_id, False)
                    match, worst, problem = compare(values[metric], expected["value"], atol, rtol)
                    self.assertTrue(match, f"{case_id} (strict=False): {problem}")
                    PARITY[metric][f"{case_id}[strict=False]"] = worst
                else:
                    self.assertEqual((expected["kind"], expected["type"]), ("exception", upstream))
                    with self.assertRaises(cpp.CrowdNavPPDomainError):
                        port_run(case_id, False)
        self.assertEqual(parity, ADVERTISED_COUNT)

    def test_episode_outcome(self) -> None:
        self._check_metric("episode_outcome")

    def test_navigation_time(self) -> None:
        self._check_metric("navigation_time")

    def test_intrusion_ratio(self) -> None:
        self._check_metric("intrusion_ratio")

    def test_social_distance_during_intrusions(self) -> None:
        self._check_metric("social_distance_during_intrusions")

    def test_path_length(self) -> None:
        self._check_metric("path_length")

    def test_native_types(self) -> None:
        for case in fixture("path_length")["cases"]:
            if case["expected"]["kind"] != "value" or case["domain"] != "advertised":
                continue
            _, values = port_run(case["case_id"], True)
            record = values["path_length"]
            first = record["per_episode"][0] if "per_episode" in record else record
            self.assertEqual(f"numpy.{type(first['path_length_m']).__name__}",
                             case["expected"]["native"]["path_length"])
        for case in fixture("social_distance_during_intrusions")["cases"]:
            if case["domain"] != "advertised" or "per_episode" in case["expected"]["value"]:
                continue
            _, values = port_run(case["case_id"], True)
            kinds = {f"numpy.{type(v).__name__}"
                     for v in values["social_distance_during_intrusions"]["per_intrusion_min_centre_distance_m"]}
            self.assertEqual(sorted(kinds), case["expected"]["native"]["elements"])

    def test_visibility_and_window_notes(self) -> None:
        """Per-step visibility and future-window exhaustion agree with the executed replay."""

        for case in fixture("episode_outcome")["cases"]:
            expected = case["expected"]
            if expected["kind"] != "value":
                continue
            strict = case["domain"] == "advertised"
            traces, _ = port_run(case["case_id"], strict)
            with self.subTest(case=case["case_id"]):
                notes = expected["notes"]
                self.assertEqual([[s.sample_index for s in t.steps if not all(s.visible)] for t in traces],
                                 notes["steps_with_invisible_humans"])
                self.assertEqual([[s.sample_index for s in t.steps[:-1] if not s.future_window_complete]
                                  for t in traces], notes["future_window_exhausted_nonterminal_steps"])
                self.assertEqual([not t.steps[-1].future_window_complete for t in traces],
                                 notes["future_window_exhausted_at_terminal_step"])

    def test_pred_interval_mapping(self) -> None:
        for case in fixture("episode_outcome")["cases"]:
            with self.subTest(case=case["case_id"]):
                params = params_of(case["input"])
                configured = case["expected"]["configured"]
                self.assertEqual(params.pred_interval, configured["pred_interval"])
                self.assertEqual(params.buffer_len, configured["buffer_len"])
        self.assertEqual(cpp.native_pred_interval(0.25, 0.01), 24)
        self.assertEqual(cpp.native_pred_interval(0.25, 0.1), 2)

    def test_reporting_layer_line(self) -> None:
        """The evaluate() summary line equals the upstream format applied to the port's aggregates."""

        template = ("Testing success rate: {:.2f}, collision rate: {:.2f}, timeout rate: {:.2f}, "
                    "nav time: {:.2f}, path length: {:.2f}, average intrusion ratio: {:.2f}%, "
                    "average minimal distance during intrusions: {:.2f}")
        for case in fixture("episode_outcome")["cases"]:
            if case["domain"] != "advertised":
                continue
            traces, _ = port_run(case["case_id"], True)
            inputs = case["input"]
            nav = [cpp.navigation_time(t) for t in traces]
            scores = [cpp.EpisodeScores(t.outcome, n["recorded_time_s"],
                                        cpp.evaluation_path_length(arrays_of(ep)[0], t, ep["phantom_reset_robot_xy_m"]),
                                        cpp.intrusion_ratio(t)["intrusion_ratio_percent"],
                                        tuple(cpp.social_distance_during_intrusions(t)
                                              ["per_intrusion_min_centre_distance_m"]))
                      for t, n, ep in zip(traces, nav, inputs["episodes"])]
            agg = cpp.aggregate_native(scores, traces[0].params.time_limit)
            line = template.format(agg["success_rate"], agg["collision_rate"], agg["timeout_rate"], agg["nav_time"],
                                   agg["path_length"], agg["intrusion_ratio"], agg["social_distance"])
            self.assertEqual(line, case["expected"]["reporting_layer"]["log_messages"][0], case["case_id"])

    def test_evaluation_seed_sequence_diagnostic(self) -> None:
        seeds = fixture("episode_outcome")["evaluation_layer_diagnostics"]["seed_sequence"]
        self.assertEqual((seeds["evaluated_episodes"], seeds["evaluated_unique_seeds"]), (500, 250))
        self.assertEqual(seeds["first_evaluated_episode_repeating_an_earlier_seed"], 250)


# ---------------------------------------------------------------------------
# Named mutations
# ---------------------------------------------------------------------------


def mutated_trace(robot: np.ndarray, goal: tuple[float, float], people: np.ndarray, radii: list[float],
                  params: cpp.CrowdNavPPParams, **m: Any) -> tuple[cpp.EpisodeTrace, bool]:
    """Re-composition of the port's per-step scoring from its primitives, with one semantic switched.

    Returns the trace and whether the intrusion condition also held on the terminal step.
    """

    dt = params.time_step
    threshold = params.intrusion_threshold
    stride = round(params.pred_timestep / dt) if m.get("rounded_stride") else params.pred_interval
    horizon = [(row + 1) * stride for row in range(params.predict_steps)]
    rows = robot.tolist()
    count = len(radii)
    global_time: float | int = 0
    steps: list[cpp.StepRecord] = []
    first = 1 if m.get("post_action_state") else 0
    for step_number, j in enumerate(range(first, len(rows))):
        if m.get("multiplied_time"):
            global_time = step_number * dt
        rx, ry = rows[j]
        velocity = (0, 0) if j == 0 else ((rx - rows[j - 1][0]) / dt, (ry - rows[j - 1][1]) / dt)
        current = [tuple(people[h, j].tolist()) for h in range(count)]
        visible = tuple(cpp.person_visible((rx, ry), velocity, current[h], params.robot_radius, radii[h],
                                           params.sensor_range, np.pi * params.robot_fov_factor)
                        for h in range(count))
        window = np.full((params.predict_steps, count, 2), np.nan)
        for row, offset in enumerate(horizon):
            if j + offset < people.shape[1]:
                window[row] = people[:, j + offset, :]
        if not m.get("no_visibility_mask"):
            window[:, np.logical_not(np.asarray(visible, dtype=bool)), :] = cpp.INVISIBLE_POSITION_M
        collision = cpp.any_collision((rx, ry), current, radii, params.robot_radius)
        reached = cpp.goal_reached((rx, ry), goal, params.goal_radius)
        if m.get("current_positions"):
            danger, closest = cpp.future_intrusion((rx, ry), np.asarray([current]).reshape((1, count, 2)), threshold)
        elif m.get("edge_gap_zone"):
            gaps = [((px - rx) ** 2 + (py - ry) ** 2) ** 0.5 - r - params.robot_radius
                    for (px, py), r in zip(current, radii)]
            danger, closest = (bool(gaps) and min(gaps) < 0.25), 0
        else:
            distances = np.linalg.norm(window - np.array([rx, ry]), axis=-1)
            limit = (params.robot_radius + np.asarray(radii)) if m.get("per_person_radius") else threshold
            flagged = distances <= limit if m.get("inclusive_threshold") else distances < limit
            danger = bool(np.any(flagged))
            closest = np.amin(distances[flagged]) if danger else None
            if danger and m.get("edge_gap_distance"):
                closest = closest - threshold
        limit_time = params.time_limit if m.get("timeout_at_time_limit") else params.time_limit - 1
        checks = [("Timeout", global_time >= limit_time), ("Collision", collision), ("ReachGoal", reached)]
        if m.get("goal_before_collision"):
            checks = [checks[0], checks[2], checks[1]]
        info = next((name for name, hit in checks if hit), "Danger" if danger else "Nothing")
        terminal = info in cpp.TERMINAL_INFOS
        steps.append(cpp.StepRecord(j, global_time, info, closest if info == "Danger" else None, visible, True))
        if terminal:
            return cpp.EpisodeTrace(tuple(steps), params), danger
        if not m.get("multiplied_time"):
            global_time = global_time + dt
    raise cpp.CrowdNavPPDomainError("no_terminal_event", "mutation ran past the recording")


class MutationTests(unittest.TestCase):
    """Each plausible re-implementation mistake must be rejected by named fixtures."""

    def _rejections(self, metric: str, **mutation: Any) -> set[str]:
        atol, rtol = tolerances(metric)
        rejected = set()
        for case in fixture(metric)["cases"]:
            if case["domain"] != "advertised" or len(case["input"]["episodes"]) != 1:
                continue
            inputs = case["input"]
            params = params_of(inputs)
            robot, goal, people, radii, _ = arrays_of(inputs["episodes"][0])
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    trace, terminal_danger = mutated_trace(robot, goal, people, radii, params, **mutation)
            except cpp.CrowdNavPPDomainError:
                rejected.add(case["case_id"])
                continue
            value = metric_values(inputs, [trace])[metric]
            if mutation.get("ratio_excludes_terminal"):
                value["intrusion_ratio_percent"] = value["intrusion_steps"] / max(trace.step_count - 1, 1) * 100
            if mutation.get("count_terminal_danger") and terminal_danger:
                value["per_step_intrusion"][-1] = True
                value["intrusion_steps"] = value["intrusion_steps"] + 1
                value["intrusion_ratio_percent"] = value["intrusion_steps"] / trace.step_count * 100
            match, _, _ = compare(value, case["expected"]["value"], atol, rtol)
            if not match:
                rejected.add(case["case_id"])
        return rejected

    def _path_rejections(self, path_fn: Callable[..., Any]) -> set[str]:
        atol, rtol = tolerances("path_length")
        rejected = set()
        for case in fixture("path_length")["cases"]:
            if case["domain"] != "advertised" or len(case["input"]["episodes"]) != 1:
                continue
            traces, _ = port_run(case["case_id"], True)
            value = metric_values(case["input"], traces, path_fn=path_fn)["path_length"]
            if not compare(value, case["expected"]["value"], atol, rtol)[0]:
                rejected.add(case["case_id"])
        return rejected

    def test_unmutated_recomposition_reproduces_every_advertised_case(self) -> None:
        for metric in METRICS:
            with self.subTest(metric=metric):
                self.assertEqual(self._rejections(metric), set())

    def test_current_positions_instead_of_future(self) -> None:
        self.assertTrue({"approach_intrusions_then_timeout", "multi_person_crossing_behind",
                         "p01geom_sep040cm_4hz", "p01geom_sep040cm_100hz"}
                        <= self._rejections("intrusion_ratio", current_positions=True))

    def test_training_phase_edge_gap_zone(self) -> None:
        """danger_zone='circle' / train phase: edge gap < discomfort_dist 0.25 at the current state."""

        self.assertTrue({"approach_intrusions_then_timeout", "multi_person_crossing_behind",
                         "fast_person_outside_sensor_range"} <= self._rejections("intrusion_ratio", edge_gap_zone=True))
        self.assertIn("config_radius_vs_person_radius",
                      self._rejections("social_distance_during_intrusions", edge_gap_zone=True))

    def test_per_person_radius_threshold(self) -> None:
        self.assertIn("config_radius_vs_person_radius", self._rejections("intrusion_ratio", per_person_radius=True))

    def test_inclusive_threshold(self) -> None:
        # stop_straddle_at puts future centres at exactly 0.6 m (== 0.3 + 0.3 in float64); the crossing case's
        # boundary distance evaluates to 0.6000000000000001 and does not discriminate.
        self.assertIn("stop_straddle_at", self._rejections("intrusion_ratio", inclusive_threshold=True))

    def test_edge_gap_reported_as_social_distance(self) -> None:
        self.assertTrue({"approach_intrusions_then_timeout", "p01geom_sep040cm_4hz", "stop_straddle_below_1e9"}
                        <= self._rejections("social_distance_during_intrusions", edge_gap_distance=True))

    def test_danger_counted_on_terminal_step(self) -> None:
        self.assertIn("approach_intrusions_then_timeout",
                      self._rejections("intrusion_ratio", count_terminal_danger=True))

    def test_ratio_denominator_excludes_terminal_step(self) -> None:
        self.assertTrue({"approach_intrusions_then_timeout", "p01geom_sep040cm_4hz", "config_radius_vs_person_radius"}
                        <= self._rejections("intrusion_ratio", ratio_excludes_terminal=True))

    def test_multiplied_instead_of_accumulated_time(self) -> None:
        self.assertIn("accumulated_time_timeout_10hz", self._rejections("episode_outcome", multiplied_time=True))
        self.assertTrue({"p01_10hz", "p01_100hz", "p05_100hz", "p01_2p5hz"}
                        <= self._rejections("navigation_time", multiplied_time=True))

    def test_timeout_at_time_limit(self) -> None:
        self.assertTrue({"precedence_timeout_over_collision", "approach_intrusions_then_timeout", "p04_4hz"}
                        <= self._rejections("episode_outcome", timeout_at_time_limit=True))

    def test_goal_checked_before_collision(self) -> None:
        self.assertIn("precedence_collision_over_goal", self._rejections("episode_outcome", goal_before_collision=True))

    def test_scoring_the_post_action_state(self) -> None:
        self.assertTrue({"start_within_goal", "randomized_radius_collision", "p01_4hz"}
                        <= self._rejections("episode_outcome", post_action_state=True))

    def test_visibility_mask_ignored(self) -> None:
        self.assertIn("fast_person_outside_sensor_range",
                      self._rejections("intrusion_ratio", no_visibility_mask=True))

    def test_rounded_instead_of_floored_stride(self) -> None:
        self.assertIn("p01geom_sep040cm_100hz", self._rejections("intrusion_ratio", rounded_stride=True))

    def test_float64_path_without_observation_transport(self) -> None:
        def float64_path(robot: np.ndarray, trace: cpp.EpisodeTrace, reset: Any) -> float:
            xy = robot[: trace.step_count]
            end = xy[-1] if reset is None else np.asarray(reset, dtype=np.float64)
            return float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)) + np.linalg.norm(end - xy[-1]))

        self.assertTrue({"p01_4hz", "p05_100hz", "multi_person_crossing_behind"} <= self._path_rejections(float64_path))

    def test_final_displacement_instead_of_reset_jump(self) -> None:
        def final_move(robot: np.ndarray, trace: cpp.EpisodeTrace, reset: Any) -> Any:
            index = trace.terminal_index
            nxt = robot[index + 1] if index + 1 < len(robot) else robot[index]
            return cpp.evaluation_path_length(robot, trace, nxt)

        self.assertTrue({"p01_4hz", "p05_10hz", "phantom_reset_increment"} <= self._path_rejections(final_move))

    def test_float64_accumulator_differs_from_executed_float32(self) -> None:
        def float64_acc(robot: np.ndarray, trace: cpp.EpisodeTrace, reset: Any) -> Any:
            return cpp.evaluation_path_length(robot, trace, reset, accumulator="float64")

        # Straight monotone paths (P01, P04) telescope exactly in float32, so only curved paths discriminate.
        rejected = self._path_rejections(float64_acc)
        self.assertTrue({"p05_4hz", "p05_10hz", "p05_100hz"} <= rejected)
        self.assertFalse({"p01_4hz", "p01_100hz", "p04_100hz"} & rejected)

    def test_mean_of_episode_means_instead_of_pooled(self) -> None:
        case = cases_by_id("social_distance_during_intrusions")["aggregate_five_episodes"]
        traces, _ = port_run("aggregate_five_episodes", True)

        def mean_of_means(lists: list[list[Any]]) -> Any:
            return np.mean([np.mean(values) for values in lists if values])

        mutated = metric_values(case["input"], traces, pooled_fn=mean_of_means)["social_distance_during_intrusions"]
        atol, rtol = tolerances("social_distance_during_intrusions")
        self.assertFalse(compare(mutated, case["expected"]["value"], atol, rtol)[0])


if __name__ == "__main__":
    unittest.main()


def _replay_with_recording_limit(robot_xy, goal, people, radii, h, span, pred_timestep=0.25):
    """Independent restatement of the 'recording' time-limit rule (R5): floor(span) + 1, else floor(span)."""
    import math

    from socnav_metrology.metrics import crowdnav_pp

    for limit in (int(math.floor(span)) + 1, int(math.floor(span))):
        params = crowdnav_pp.CrowdNavPPParams(time_step=h, time_limit=limit, pred_timestep=pred_timestep, robot_radius=0.3,
                                              humans_config_radius=0.3)
        try:
            return crowdnav_pp.simulate_episode(robot_xy, goal, people, radii, params, strict=True)
        except crowdnav_pp.CrowdNavPPDomainError as exc:
            if exc.code not in {"future_window_exhausted", "no_terminal_event"}:
                raise
    raise AssertionError("no limit fits")


class PredTimestepParameterTests(unittest.TestCase):
    """pred_timestep_s: default 0.25 keeps the release behaviour; 0.4 makes 2.5 Hz logs scorable."""

    @staticmethod
    def _episode(rate_hz: float):
        from socnav_metrology.experiments import noise, verdicts
        from socnav_metrology.experiments.runner import build_episode, clean_channels

        scenario = verdicts.verdict_scenario("opposing", 20)
        step = int(round(1e9 / rate_hz))
        t_ns = noise.time_grid_ns(0, step)
        clean = clean_channels(scenario, t_ns)
        return build_episode(f"pp-{rate_hz}", clean, clean.robot_xy, clean.person_xy, None)

    def test_default_keeps_2_5_hz_unsupported(self) -> None:
        from socnav_metrology.engine import compute

        result = compute(self._episode(2.5), "crowdnav_pp.path_length@390773137be0:contract1",
                         params={"goal_policy": "unreachable"})
        self.assertEqual(result.status, "unsupported")

    def test_raised_pred_timestep_scores_2_5_hz_like_the_port(self) -> None:
        import math

        import numpy as np

        from socnav_metrology import adapters_ext
        from socnav_metrology.engine import compute
        from socnav_metrology.metrics import crowdnav_pp

        episode = self._episode(2.5)
        result = compute(episode, "crowdnav_pp.path_length@390773137be0:contract1",
                         params={"goal_policy": "unreachable", "pred_timestep_s": 0.4})
        self.assertEqual(result.status, "ok")
        h = 0.4
        base = crowdnav_pp.CrowdNavPPParams(time_step=h, pred_timestep=0.4)
        robot_xy = np.asarray(episode.robot.xy_m, dtype=np.float64)
        people = np.stack([np.asarray(episode.humans[0].xy_m, dtype=np.float64)])
        trace = _replay_with_recording_limit(robot_xy, adapters_ext._goal(episode, "unreachable"), people, [0.3], h,
                                             8.0 - base.buffer_len * h, pred_timestep=0.4)
        expected = crowdnav_pp.evaluation_path_length(robot_xy, trace, None, "float32")
        self.assertEqual(result.named_summaries["path_length_m"], expected)

    def test_invalid_pred_timestep_is_rejected(self) -> None:
        from socnav_metrology.engine import compute

        result = compute(self._episode(10.0), "crowdnav_pp.path_length@390773137be0:contract1",
                         params={"goal_policy": "unreachable", "pred_timestep_s": -1.0})
        self.assertNotEqual(result.status, "ok")


class NoPeopleAdapterTests(unittest.TestCase):
    """An episode without people is scored like upstream's no_humans case, not an internal error."""

    def test_no_people_is_scored_and_matches_the_port(self) -> None:
        import math

        import numpy as np

        from socnav_metrology import adapters_ext
        from socnav_metrology.engine import compute
        from socnav_metrology.metrics import crowdnav_pp
        from socnav_metrology.models import AgentTrack, Episode

        t_ns = np.arange(0, 8_000_000_001, 100_000_000, dtype=np.int64)
        xy = np.column_stack([1.2 * t_ns / 1e9, np.full(len(t_ns), 2.0)])
        episode = Episode("no-people", AgentTrack("robot", "robot", t_ns, xy, yaw_rad=np.zeros(len(t_ns)), radius_m=0.3), ())
        params = {"goal_policy": "unreachable"}
        for profile in ("crowdnav_pp.path_length@390773137be0:contract1", "crowdnav_pp.intrusion_ratio@390773137be0:contract1",
                        "crowdnav_pp.episode_outcome@390773137be0:contract1"):
            with self.subTest(profile=profile):
                self.assertEqual(compute(episode, profile, params=params).status, "ok")
        result = compute(episode, "crowdnav_pp.path_length@390773137be0:contract1", params=params)
        h = 0.1
        base = crowdnav_pp.CrowdNavPPParams(time_step=h)
        trace = _replay_with_recording_limit(xy, adapters_ext._goal(episode, "unreachable"), np.zeros((0, len(xy), 2)), [], h,
                                             8.0 - base.buffer_len * h)
        self.assertEqual(result.named_summaries["path_length_m"], crowdnav_pp.evaluation_path_length(xy, trace, None, "float32"))
