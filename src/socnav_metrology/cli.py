from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import HUNAV_OVERACCELERATION_PROFILE, __version__
from .data import InputError, load_episode_csv, make_vs1_episode
from .engine import ObservationLabels, audit, compute
from .models import AgentTrack, Episode, MetricResult
from .registry import list_profiles
from .report import write_json, write_result_bundle

SNB_IRREGULARITY_PROFILE = "socnavbench.path_irregularity@2724ea85ff22:contract1"
HUNAV_CLEARANCE_PROFILE = "hunav.minimum_distance_to_people@35c2d81fc0e8:contract1"


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _exit_for_results(results: Sequence[MetricResult]) -> int:
    statuses = {result.status for result in results}
    if statuses == {"ok"}:
        return 0
    if "internal_error" in statuses:
        return 1
    if "invalid_input" in statuses:
        return 2
    return 3


def _manifest(command: str, **extra: object) -> dict[str, object]:
    return {
        "schema_version": 1,
        "command": command,
        "package": "socnav-metrology",
        "package_version": __version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **extra,
    }


def _profile_ids(raw: str) -> list[str]:
    values = [value.strip() for value in raw.split(",") if value.strip()]
    if not values:
        raise InputError("--profiles must contain at least one profile id")
    return values


def _load_params(path: str | None, profile_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    try:
        params = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"cannot read --params {path!r}: {exc}") from exc
    if not isinstance(params, dict) or not all(isinstance(v, dict) for v in params.values()):
        raise InputError("--params must be a JSON object mapping profile ids to parameter objects")
    unknown = sorted(set(params) - set(profile_ids))
    if unknown:
        raise InputError(f"--params names profiles not requested: {unknown}")
    return params


def _print_result(result: MetricResult) -> None:
    print(f"{result.profile_id}: {result.status}")
    for name, value in result.named_summaries.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.6f}")
    for diagnostic in result.diagnostics:
        print(f"  {diagnostic.code}: {diagnostic.message}", file=sys.stderr)


def _run_compute(args: argparse.Namespace, *, command: str) -> int:
    episode = load_episode_csv(args.input, args.meta)
    profile_ids = _profile_ids(args.profiles)
    params = _load_params(args.params, profile_ids)
    report = None
    if command == "audit":
        report = audit(episode, profile_ids, params)
        results = report.results
    else:
        results = tuple(compute(episode, profile_id, params=params.get(profile_id)) for profile_id in profile_ids)
    manifest = _manifest(
        command,
        episode_id=episode.episode_id,
        input_sha256=_sha256_file(args.input),
        metadata_sha256=_sha256_file(args.meta),
        params_sha256=_sha256_file(args.params) if args.params else None,
        profiles=profile_ids,
        params=params,
        result_statuses=[result.status for result in results],
    )
    results_path, manifest_path = write_result_bundle(args.output, results, manifest)
    for result in results:
        _print_result(result)
    if report is not None:
        audit_path = Path(args.output) / "audit.json"
        write_json(audit_path, {"schema_version": 1, "compatibility": list(report.compatibility),
                                "comparisons": list(report.comparisons)})
        for comparison in report.comparisons:
            verdict = "interchangeable" if comparison["interchangeable"] else "not interchangeable"
            differing = ", ".join(comparison["differing_fields"]) or "none"
            print(f"{' vs '.join(comparison['profiles'])}: {verdict} (differs in: {differing})")
        print(f"audit: {audit_path}")
    print(f"results: {results_path}")
    print(f"manifest: {manifest_path}")
    return _exit_for_results(results)


def _straight_irregularity_episode(offset_y: float) -> Episode:
    t_ns = np.arange(11, dtype=np.int64) * np.int64(100_000_000)
    xy = np.column_stack((np.linspace(0.0, 2.0, 11), np.full(11, offset_y)))
    robot = AgentTrack("robot", "robot", t_ns, xy, yaw_rad=np.zeros(11))
    return Episode(f"straight_11pt_y{offset_y:g}", robot)


def _p01_clearance_episode(step_ns: int, sigma: float) -> tuple[Episode, ObservationLabels]:
    """Protocol core-v1 P01 opposing pass, main trial 0, i.i.d. position error."""

    from .experiments import noise, scenarios

    scenario = scenarios.POSITION_SCENARIOS["P01"]
    phase = noise.phase_ns(scenario.scenario_code, 0)
    t_ns = noise.time_grid_ns(phase, step_ns)
    t = scenarios.seconds(t_ns)
    robot_xy = scenario.robot.position(t)
    person_xy = scenario.person.position(t)
    labels = ObservationLabels(sigma="0", tau="none", agent_cov="none")
    if sigma > 0:
        idx = noise.base_indices(step_ns)
        robot_xy = robot_xy + sigma * noise.unit_process(1, 1, 0, "iid", 0, 2)[idx]
        person_xy = person_xy + sigma * noise.unit_process(1, 1, 0, "iid", 1, 2)[idx]
        labels = ObservationLabels(sigma=f"{sigma:g}m_per_axis", tau="iid", agent_cov="independent_agents_axes")
    robot = AgentTrack("robot", "robot", t_ns, robot_xy, radius_m=scenarios.RADIUS_M)
    person = AgentTrack("person", "human", t_ns, person_xy, radius_m=scenarios.RADIUS_M)
    return Episode(f"p01_trial0_{1e9 / step_ns:g}hz_sigma{sigma:g}", robot, (person,)), labels


def _run_demo(args: argparse.Namespace) -> int:
    results: list[MetricResult] = []
    cases: list[dict[str, Any]] = []

    print(HUNAV_OVERACCELERATION_PROFILE)
    for rate in (5, 10, 20):
        episode = make_vs1_episode(rate)
        result = compute(episode, HUNAV_OVERACCELERATION_PROFILE)
        results.append(result)
        cases.append({"part": "hunav_rate", "rate_hz": rate, "episode_id": episode.episode_id,
                      "sample_count": len(episode.robot.timestamps_ns), "result_status": result.status})
        if result.status == "ok":
            print(f"{rate} Hz: {result.named_summaries['native_mean']:.6f}")
        else:
            print(f"{rate} Hz: {result.status}")
    print("  (supplied speed s(t)=1+t over 1 s: physical jerk is 0; this is HuNav's legacy quantity)")

    print(f"\n{SNB_IRREGULARITY_PROFILE}")
    for offset, label in ((0.0, "path (0,0)->(2,0), 11 samples"), (10.0, "same path shifted +10 m in y")):
        episode = _straight_irregularity_episode(offset)
        result = compute(episode, SNB_IRREGULARITY_PROFILE)
        results.append(result)
        cases.append({"part": "irregularity_frame", "offset_y_m": offset, "episode_id": episode.episode_id,
                      "result_status": result.status})
        value = result.named_summaries.get("native_value")
        print(f"{label}: {value:.6f} rad" if isinstance(value, float) else f"{label}: {result.status}")

    print(f"\n{HUNAV_CLEARANCE_PROFILE}")
    print("  P01 opposing pass (core-v1 trial 0), analytic minimum clearance 0.200 m")
    for step_ns in (400_000_000, 10_000_000):
        values = []
        for sigma in (0.0, 0.05):
            episode, labels = _p01_clearance_episode(step_ns, sigma)
            result = compute(episode, HUNAV_CLEARANCE_PROFILE, observation=labels)
            results.append(result)
            cases.append({"part": "clearance_sensitivity", "rate_hz": 1e9 / step_ns, "sigma_m": sigma,
                          "episode_id": episode.episode_id, "result_status": result.status})
            values.append(result.named_summaries.get("native_min_clearance"))
        rate = 1e9 / step_ns
        print(f"{rate:g} Hz: clean {values[0]:.4f} m; with 0.05 m i.i.d. position error {values[1]:.4f} m")

    manifest = _manifest(
        "demo",
        fixture="shipped analytic inputs only (VS1, straight path, core-v1 P01 trial 0)",
        physical_jerk_m_s3=0.0,
        profiles=[HUNAV_OVERACCELERATION_PROFILE, SNB_IRREGULARITY_PROFILE, HUNAV_CLEARANCE_PROFILE],
        cases=cases,
        external_dependencies={"ros": False, "network": False, "dataset": False, "upstream_repositories": False},
    )
    results_path, manifest_path = write_result_bundle(args.output, results, manifest)
    print(f"\nresults: {results_path}")
    print(f"manifest: {manifest_path}")
    return _exit_for_results(results)


def _run_profiles(args: argparse.Namespace) -> int:
    for profile in list_profiles():
        channels = ", ".join(profile.required_channels) or "-"
        print(f"{profile.profile_id}\t{profile.conformance_status}\t{profile.family}\t{profile.units}\t{channels}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="snm", description="Audit versioned social-navigation metric implementations.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name in ("compute", "audit"):
        command = subparsers.add_parser(name)
        command.add_argument("--input", required=True, help="tracks CSV")
        command.add_argument("--meta", required=True, help="episode metadata JSON")
        command.add_argument("--profiles", required=True, help="comma-separated profile ids")
        command.add_argument("--params", default=None, help="optional JSON {profile_id: {parameter: value}}")
        command.add_argument("--output", required=True)

    demo = subparsers.add_parser("demo")
    demo.add_argument("--output", required=True)
    subparsers.add_parser("profiles", help="list bundled profile records")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            return _run_demo(args)
        if args.command == "profiles":
            return _run_profiles(args)
        if args.command in {"compute", "audit"}:
            return _run_compute(args, command=args.command)
        parser.error(f"unknown command: {args.command}")
    except InputError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 1
