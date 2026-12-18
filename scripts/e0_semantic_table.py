#!/usr/bin/env python3
"""E0 outputs for Table 1 and Figure 1, generated from shipped fixtures and profile records.

Writes <output>/e0/:
  table1_profiles.csv       registry rows for the five required profiles
  semantic_diagnostics.csv  the declared E0 counterexample set: release value on the fixture
                            input, upstream-harness value, parity flag and difference class
  e0-conformance-report.json (via scripts/e0_conformance_report.py)
  manifest.json

The counterexample set is declared in DIAGNOSTICS below and covers every
closure-set family; it is not filtered by outcome.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from e0_support import (  # noqa: E402
    HUNAV_MIN_DIST, HUNAV_OVERACC, SNB_IRREG, SNB_JERK, SNB_RATIO, decode, episode_hunav_distance,
    episode_hunav_overacc, episode_snb_jerk, episode_snb_path, load_fixture,
)
from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.engine import compute  # noqa: E402
from socnav_metrology.registry import get_profile  # noqa: E402

# (diagnostic group, profile, fixture file, case_id, summary kind, difference class, description)
DIAGNOSTICS = [
    ("hunav_rate", HUNAV_OVERACC, "hunav_avg_overacceleration/golden.json", "linear_acceleration_5hz", "mean", "normalization", "s(t)=1+t, T=1 s, 5 Hz; physical jerk 0"),
    ("hunav_rate", HUNAV_OVERACC, "hunav_avg_overacceleration/golden.json", "linear_acceleration_10hz", "mean", "normalization", "s(t)=1+t, T=1 s, 10 Hz; physical jerk 0"),
    ("hunav_rate", HUNAV_OVERACC, "hunav_avg_overacceleration/golden.json", "linear_acceleration_20hz", "mean", "normalization", "s(t)=1+t, T=1 s, 20 Hz; physical jerk 0"),
    ("hunav_rate", HUNAV_OVERACC, "hunav_avg_overacceleration/edge_domain.json", "v01_h400000000_phase0", "mean", "normalization", "V01 s(t)=0.8+0.1t, T=8 s, 2.5 Hz; physical jerk 0"),
    ("hunav_rate", HUNAV_OVERACC, "hunav_avg_overacceleration/edge_domain.json", "v01_h10000000_phase0", "mean", "normalization", "V01 s(t)=0.8+0.1t, T=8 s, 100 Hz; physical jerk 0"),
    ("hunav_transport", HUNAV_OVERACC, "hunav_avg_overacceleration/edge_domain.json", "float64_speeds_100hz", "mean", "storage_transport", "float64 supplied speeds, 100 Hz"),
    ("hunav_transport", HUNAV_OVERACC, "hunav_avg_overacceleration/edge_domain.json", "float32_message_speeds_100hz", "mean", "storage_transport", "same speeds after float32 message transport"),
    ("irregularity_samples", SNB_IRREG, "socnavbench_path_irregularity/golden.json", "straight_3pt", "scalar", "definition", "straight (0,0)->(2,0), 3 samples"),
    ("irregularity_samples", SNB_IRREG, "socnavbench_path_irregularity/golden.json", "straight_11pt", "scalar", "definition", "same path, 11 samples"),
    ("irregularity_samples", SNB_IRREG, "socnavbench_path_irregularity/golden.json", "straight_101pt", "scalar", "definition", "same path, 101 samples"),
    ("irregularity_frame", SNB_IRREG, "socnavbench_path_irregularity/golden.json", "straight_11pt_translated_x5", "scalar", "definition", "11 samples, path and goal translated +5 m in x"),
    ("irregularity_frame", SNB_IRREG, "socnavbench_path_irregularity/golden.json", "straight_11pt_translated_y10", "scalar", "definition", "11 samples, path and goal translated +10 m in y"),
    ("irregularity_frame", SNB_IRREG, "socnavbench_path_irregularity/golden.json", "straight_11pt_rotated", "scalar", "definition", "11 samples, rotated 1.1 rad about the origin"),
    ("irregularity_frame", SNB_IRREG, "socnavbench_path_irregularity/golden.json", "straight_11pt_heading_changed", "scalar", "channel", "11 samples, heading column changed (unused channel)"),
    ("ratio_documentation", SNB_RATIO, "socnavbench_path_length_ratio/golden.json", "detour_2col", "scalar", "implementation_documentation_mismatch", "detour (1,1)->(2,2)->(3,1); code returns (L+1e-5)/D"),
    ("ratio_goal", SNB_RATIO, "socnavbench_path_length_ratio/golden.json", "wrapper_goal_beyond_endpoint", "scalar", "reporting_transformation", "episode-score wrapper passes configured goal (4,1)"),
    ("ratio_zero", SNB_RATIO, "socnavbench_path_length_ratio/golden.json", "zero_displacement_loop", "scalar", "definition", "closed loop, zero displacement"),
    ("jerk_storage", SNB_JERK, "socnavbench_robot_jerk/golden.json", "p05_arc_float64_storage_h50000000", "rms", "storage_transport", "P05 arc, 20 Hz, float64 storage"),
    ("jerk_storage", SNB_JERK, "socnavbench_robot_jerk/golden.json", "p05_arc_float32_storage_h50000000", "rms", "storage_transport", "P05 arc, 20 Hz, float32 Trajectory storage"),
    ("jerk_storage", SNB_JERK, "socnavbench_robot_jerk/golden.json", "p05_arc_float64_storage_h10000000", "rms", "storage_transport", "P05 arc, 100 Hz, float64 storage"),
    ("jerk_storage", SNB_JERK, "socnavbench_robot_jerk/golden.json", "p05_arc_float32_storage_h10000000", "rms", "storage_transport", "P05 arc, 100 Hz, float32 Trajectory storage"),
    ("clearance_transport", HUNAV_MIN_DIST, "hunav_minimum_distance_to_people/golden.json", "float64_radii_same_geometry", "first", "storage_transport", "0.8 m centre distance, radii 0.30 m (float64)"),
    ("clearance_transport", HUNAV_MIN_DIST, "hunav_minimum_distance_to_people/golden.json", "float32_message_radii", "first", "storage_transport", "same geometry, radii after float32 transport"),
    ("clearance_clip", HUNAV_MIN_DIST, "hunav_minimum_distance_to_people/golden.json", "overlap_clipped", "first", "definition", "overlapping footprints: negative clearance clipped to 0"),
    ("clearance_empty", HUNAV_MIN_DIST, "hunav_minimum_distance_to_people/golden.json", "no_people", "first", "reporting_transformation", "no person present"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(value, kind: str):
    if value is None:
        return None
    if kind == "mean":
        return value[0]
    if kind == "first":
        return value[0]
    if kind == "rms":
        array = np.asarray(value, dtype=float)
        return float(np.sqrt(np.mean(np.sum(array**2, axis=1)))) if len(array) else None
    return value


def release_result(profile: str, case: dict):
    inputs, fixture_id = case["input"], case["fixture_id"]
    if case["domain"] == "semantic_diagnostic":
        return None, "not_applicable: upstream-only storage/transport diagnostic"
    if profile == HUNAV_OVERACC:
        episode, params = episode_hunav_overacc(inputs, fixture_id), {}
    elif profile == HUNAV_MIN_DIST:
        episode, params = episode_hunav_distance(inputs, fixture_id), {}
    elif profile == SNB_JERK:
        episode, params = episode_snb_jerk(inputs, fixture_id), {}
    else:
        wrapper = "ratio" if case.get("layer", "").startswith("episode_score_wrapper") and profile == SNB_RATIO else None
        episode, params = episode_snb_path(inputs, fixture_id, wrapper=wrapper)
    result = compute(episode, profile, params=params)
    return result, result.status


def upstream_value(case: dict):
    expected = case["expected"]
    if "kind" not in expected:  # VS1 golden format
        return [expected["mean"], expected["signed_sequence"]], "value"
    if expected["kind"] == "exception":
        return None, f"exception:{expected['type']}"
    return decode(expected["value"]), "value"


def vs1_parity() -> dict:
    """Compare the release port with the three VS1 golden cases (upstream-generated) exactly."""

    from socnav_metrology.metrics.hunav import avg_overacceleration_native
    from socnav_metrology.models import AgentTrack, Episode

    golden = json.loads((ROOT / "fixtures" / "hunav_avg_overacceleration" / "golden.json").read_text())
    matched, diffs, ids = 0, [], set()
    for case in golden["cases"]:
        expected = case["expected"]
        if "kind" in expected:  # not a VS1-format case
            continue
        ids.add(case["fixture_id"].split("__")[1])
        t_ns = np.asarray(case["input"]["timestamps_ns"], dtype=np.int64)
        speed = np.asarray(case["input"]["linear_vel_mps"], dtype=np.float64)
        track = AgentTrack("robot", "robot", t_ns, np.zeros((len(t_ns), 2)), linear_vel_mps=speed)
        mean, sequence = avg_overacceleration_native(Episode(case["fixture_id"], track))
        diff = max([abs(mean - expected["mean"])] + [abs(a - b) for a, b in
                                                     zip(sequence, expected["signed_sequence"], strict=True)])
        diffs.append(diff)
        matched += int(diff == 0.0)
    if matched != len(diffs):
        raise SystemExit(f"VS1 golden cases do not match the release port exactly: {diffs}")
    return {"cases": len(diffs), "matched": matched, "max_abs_diff": max(diffs, default=None), "fixture_ids": ids}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "core-v1")
    args = parser.parse_args()
    out = args.output / "e0"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "e0_conformance_report.py"), "--output",
                    str(out / "e0-conformance-report.json")], check=True, stdout=subprocess.DEVNULL)
    report = json.loads((out / "e0-conformance-report.json").read_text())

    records = []
    for group, profile, fixture_file, case_id, kind, klass, description in DIAGNOSTICS:
        fixture = load_fixture(fixture_file)
        case = next(c for c in fixture["cases"] if c.get("case_id", c["fixture_id"].split("__")[1]) == case_id)
        case.setdefault("domain", "advertised")
        up_value, up_kind = upstream_value(case)
        result, status = release_result(profile, case)
        release_native = None if result is None else result.native_value
        up_summary = summarize(up_value, kind) if up_kind == "value" else None
        if up_summary is not None and isinstance(up_summary, float) and not math.isfinite(up_summary):
            up_label = "+infinity" if up_summary > 0 else ("nan" if math.isnan(up_summary) else "-infinity")
            up_summary = None
        else:
            up_label = up_kind if up_kind != "value" else None
        rel_summary = summarize(release_native, kind) if release_native is not None else None
        parity = None
        if result is not None:
            if up_summary is not None and rel_summary is not None:
                parity = rel_summary == up_summary
            else:
                parity = (rel_summary is None and up_summary is None)
        records.append({
            "group": group, "profile_id": profile, "fixture_id": case["fixture_id"], "case_id": case_id,
            "description": description, "difference_class": klass, "summary": kind,
            "upstream_value": up_summary, "upstream_nonvalue": up_label,
            "release_status": status, "release_value": rel_summary, "release_matches_upstream": parity,
        })
    diagnostics = pd.DataFrame.from_records(records)
    diagnostics.to_csv(out / "semantic_diagnostics.csv", index=False, float_format="%.17g")

    vs1 = vs1_parity()
    rows = []
    for profile_id in (HUNAV_OVERACC, SNB_JERK, SNB_RATIO, SNB_IRREG, HUNAV_MIN_DIST):
        profile = get_profile(profile_id)
        raw = profile.raw
        counts = report["profiles"][profile_id]["counts"]
        reported_ids = set(report["profiles"][profile_id]["cases"])
        # VS1 golden cases are counted here unless the conformance report already includes them.
        extra_vs1 = 0
        if profile_id == HUNAV_OVERACC and not (vs1["fixture_ids"] & reported_ids):
            extra_vs1 = vs1["matched"]
        rows.append({
            "profile_id": profile_id, "family": profile.family,
            "upstream": f"{raw['source']['repository'].rsplit('/', 1)[-1]}@{raw['source']['commit'][:12]}",
            "function": f"{raw['source']['path']}:{raw['source']['function']} {raw['source']['lines']}",
            "native_channels": ", ".join(raw.get("required_channels", [])),
            "time_source": raw["semantics"]["time_source"], "units": profile.units,
            "native_output": f"{raw['native_output']['kind']} {raw['native_output'].get('shape')}",
            "aggregation": raw["semantics"]["aggregation"],
            "reporting_layer": json.dumps(raw.get("caller_and_reporting_layer", {}), sort_keys=True),
            "conformance_status": profile.conformance_status, "evidence_level": raw.get("evidence_level"),
            "parity_fixtures": counts["parity"] + extra_vs1,
            "documented_outside_domain_fixtures": counts["documented_status"] + counts["not_representable"],
            "semantic_diagnostic_fixtures": counts["diagnostic_only"],
            "max_abs_diff": max(value for value in (report["profiles"][profile_id]["max_abs_diff_over_parity_cases"],
                                                     vs1["max_abs_diff"] if extra_vs1 else None) if value is not None),
            "tolerances": f"atol={raw['tolerances']['atol']}, rtol={raw['tolerances']['rtol']}",
        })
    pd.DataFrame(rows).to_csv(out / "table1_profiles.csv", index=False)
    manifest = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": " ".join(sys.argv), "package_version": __version__,
        "script_sha256": sha256(Path(__file__)),
        "fixtures_sha256": report["fixture_files_sha256"],
        "outputs_sha256": {name: sha256(out / name) for name in
                           ("semantic_diagnostics.csv", "table1_profiles.csv", "e0-conformance-report.json")},
        "conformance_passed": report["passed"],
        "diagnostic_parity": {"release_rows": int(diagnostics["release_matches_upstream"].notna().sum()),
                              "all_match": bool(diagnostics["release_matches_upstream"].dropna().all())},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest["diagnostic_parity"]), manifest["conformance_passed"])
    return 0 if manifest["conformance_passed"] and manifest["diagnostic_parity"]["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
