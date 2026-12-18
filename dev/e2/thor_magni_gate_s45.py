#!/usr/bin/env python3
"""Gate for the E2/E4-R extension to THOR-MAGNI Scenarios 4 and 5 (protocol experiments/e2-v2-s45.yaml).

Dev-only evidence script. It applies the Scenario 3 gate (dev/e2/thor_magni_gate.py, rules e2-gate-rules-v1)
to the 8 Scenario 4 and 4 Scenario 5 CSVs of the same v1.1 archive, with the adaptations S45-1..S45-7 declared
in the protocol:

* file set and FILE_ID patterns of Scenarios 4 and 5 (S45-1);
* robot = the single DARKO_Robot body whose role matches ^Differential-Autonomous HRI (Verbal\\*|Multimodal)$
  (S45-2); its 7-marker rigid-body centroid is the robot point, re-verified on these files (S45-3);
* humans unchanged: Visitors-*/Carrier-* roles on Helmet_ bodies, every person eligible (S45-4);
* at most 3 windows per recording, applied in the selection (S45-5); condition 3 on the capped set (S45-6).

Candidate detection, the quality rules Q0-Q4, body statistics, the derivative-guard check and the decimation
table are the Scenario 3 functions, imported unchanged. Like the Scenario 3 gate, it computes no registered
metric and no observation-error effect: only the raw robot-person centre distance (for candidate detection)
and intersample centroid rates (jump flag).

Usage:
  python dev/e2/thor_magni_gate_s45.py --data-dir ../data/thor-magni --output evidence
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import platform
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load_s3_gate():
    spec = importlib.util.spec_from_file_location("thor_magni_gate", HERE / "thor_magni_gate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("thor_magni_gate", module)
    spec.loader.exec_module(module)
    return module


G = _load_s3_gate()

PROTOCOL = ROOT / "experiments" / "e2-v2-s45.yaml"
SCENARIOS = {
    "Scenario_4": {"prefix": "THOR_MAGNI/CSVs_Scenarios/Scenario_4/", "n_files": 8,
                   "file_id_re": re.compile(r"^(\d{6})_SC4([AB])_R(\d)$")},
    "Scenario_5": {"prefix": "THOR_MAGNI/CSVs_Scenarios/Scenario_5/", "n_files": 4,
                   "file_id_re": re.compile(r"^(\d{6})_SC5_R(\d)$")},
}
ROBOT_NAME = "DARKO_Robot"
ROBOT_ROLE_RE = re.compile(r"^Differential-Autonomous HRI (Verbal\*|Multimodal)$")
CONDITION_ROLE = {"A": "Differential-Autonomous HRI Verbal*", "B": "Differential-Autonomous HRI Multimodal"}
CAP = 3
CAP_FLAG = "S2_recording_cap_3_reached"
MIN_WINDOWS = 20
MIN_RECORDINGS = 5

RULES_S45 = {
    "rules_version": "e2-gate-rules-v1 + e2-v2-s45 adaptations S45-1..S45-7",
    "protocol": "experiments/e2-v2-s45.yaml",
    "declared_before_selection_run": True,
    "unchanged_from_scenario_3": {k: G.RULES[k] for k in (
        "position_representation", "human_identification", "centre_distance", "minimum_detection", "window",
        "quality_rules", "jump_speed_threshold_mps", "marker_consistency_threshold_m", "study_rates_hz")},
    "robot_identification": (
        "exactly one body whose header BODY_ROLES entry matches ^Differential-Autonomous HRI (Verbal\\*|Multimodal)$ and "
        "whose BODY_NAMES entry is DARKO_Robot (adaptation S45-2). Cross-check only: SC4A -> 'Verbal*', SC4B -> "
        "'Multimodal'; Scenario 5 role recorded."),
    "robot_point": (
        "DARKO_Robot 7-marker rigid-body centroid (adaptation S45-3); the ARMoD (NAO) has no rigid body or markers in the "
        "Scenario 4/5 headers and is not used."),
    "selection": {
        "order": G.RULES["selection"]["order"],
        "eligibility": G.RULES["selection"]["eligibility"],
        "non_overlap": G.RULES["selection"]["non_overlap"],
        "cap": "at most 3 selected windows per recording; the first 3 eligible, non-overlapping candidates in time order "
               "(adaptation S45-5; equals the Scenario 3 gate cap of 4 followed by the e2-v1 first-three rule).",
        "metric_blind": G.RULES["selection"]["metric_blind"],
    },
    "condition_3": "at least 20 selected windows from at least 5 recordings, Scenarios 4 and 5 together, after the cap of 3 (S45-6)",
    "window_id_format": "E2W-<FILE_ID>-<k> with k = 1..3 in chronological order",
}


def extract_members(archive: str, out_dir: str, data_dir: str) -> list[dict]:
    """Extract the Scenario 4/5 CSVs (same logic as the Scenario 3 gate: CRC-32 checked on read, SHA-256 recorded)."""
    out = []
    prefixes = tuple(s["prefix"] for s in SCENARIOS.values())
    with zipfile.ZipFile(archive) as zf:
        members = [i for i in zf.infolist() if i.filename.startswith(prefixes) and i.filename.endswith(".csv")]
        for info in sorted(members, key=lambda i: i.filename):
            target = os.path.join(out_dir, info.filename)
            member_digest = hashlib.sha256()
            with zf.open(info) as fh:
                while block := fh.read(1 << 22):
                    member_digest.update(block)
            if not (os.path.exists(target) and G.file_digest(target, "sha256") == member_digest.hexdigest()):
                zf.extract(info, out_dir)
                if G.file_digest(target, "sha256") != member_digest.hexdigest():
                    raise RuntimeError(f"extracted file does not match the archive member: {info.filename}")
            out.append({
                "member": info.filename,
                "extracted_path_relative_to_data_dir": os.path.relpath(target, data_dir),
                "uncompressed_bytes": info.file_size,
                "compressed_bytes": info.compress_size,
                "zip_crc32": f"{info.CRC:08x}",
                "crc32_verified": True,
                "sha256": G.file_digest(target, "sha256"),
            })
    return out


def classify_bodies(hdr: dict) -> tuple[list, list[str]]:
    """Scenario 3 classification with the Scenario 4/5 robot role (S45-2); humans and objects unchanged."""
    problems = []
    names, roles, nmk = hdr["BODY_NAMES"], hdr["BODY_ROLES"], hdr["BODY_NR_MARKERS"]
    if not (len(names) == len(roles) == len(nmk) == int(hdr["N_BODIES"][0])):
        problems.append("BODY_NAMES/BODY_ROLES/BODY_NR_MARKERS/N_BODIES length mismatch")
    bodies = []
    for n, r, k in zip(names, roles, nmk):
        if ROBOT_ROLE_RE.match(r):
            kind = "robot"
            if n != ROBOT_NAME:
                problems.append(f"robot role on unexpected body name {n}")
        elif G.HUMAN_ROLE_RE.match(r):
            kind = "human"
            if not n.startswith("Helmet_"):
                problems.append(f"human role on non-helmet body {n}")
        elif r in G.OBJECT_ROLES:
            kind = "object"
        else:
            kind = "other"
            problems.append(f"unrecognised role {r!r} for {n}")
        bodies.append(G.Body(n, r, int(k), kind))
    markers = hdr["MARKER_NAMES"]
    if len(markers) != int(hdr["N_MARKERS"][0]):
        problems.append("MARKER_NAMES count != N_MARKERS")
    for b in bodies:
        b.marker_ids = [m.split(" - ")[1] for m in markers if m.split(" - ")[0] == b.name]
        if len(b.marker_ids) != b.n_markers:
            problems.append(f"{b.name}: BODY_NR_MARKERS={b.n_markers} but {len(b.marker_ids)} MARKER_NAMES")
    if sum(b.kind == "robot" for b in bodies) != 1:
        problems.append("not exactly one robot body")
    marker_bodies = sorted({m.split(" - ")[0] for m in markers})
    return bodies, problems, marker_bodies


def robot_point_deviation_mm(df: pd.DataFrame, b) -> np.ndarray:
    """|centroid - marker mean| (x, y, mm) in frames where every marker of the body is visible; NaN elsewhere.

    Informational only (not a selection rule): in Scenario 3 the DARKO_Robot centroid equalled its marker mean to
    within 0.5 um in every such frame.
    """
    c = G.xyz(df, b.name)
    M = G.markers_xyz(df, b)
    allvis = np.isfinite(M).all(axis=(1, 2)) & np.isfinite(c).all(axis=1)
    dev = np.full(len(df), np.nan)
    dev[allvis] = np.hypot(*(c[allvis, :2] - M[allvis].mean(axis=1)[:, :2]).T)
    return dev


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="directory holding THOR_MAGNI_v1.1.zip")
    ap.add_argument("--output", required=True, help="output directory for the -s45 assessment JSON and selection log")
    args = ap.parse_args(argv)

    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.output)
    os.makedirs(out_dir, exist_ok=True)
    archive = os.path.join(data_dir, G.ARCHIVE_NAME)
    extract_dir = os.path.join(data_dir, "extracted_v1.1")

    # ---- Condition 1: archive identity + extraction ----------------------------------------
    size = os.path.getsize(archive)
    md5 = G.file_digest(archive, "md5")
    sha256 = G.file_digest(archive, "sha256")
    with zipfile.ZipFile(archive) as zf:
        bad_member = zf.testzip()
        n_members = len(zf.infolist())
    archive_info = dict(G.ZENODO)
    archive_info.update({
        "local_file": G.ARCHIVE_NAME, "local_size_bytes": size, "local_md5": md5, "local_sha256": sha256,
        "md5_matches_zenodo": "md5:" + md5 == G.ZENODO["published_checksum"],
        "size_matches_zenodo": size == G.ZENODO["published_size_bytes"],
        "zip_members": n_members, "zip_testzip_first_bad_member": bad_member,
    })
    extracted = extract_members(archive, extract_dir, data_dir)

    per_file, log_rows, selected = {}, [], []
    half = G.RULES["window"]["half_width_frames"]
    files_by_scenario = {}
    for scen, spec in SCENARIOS.items():
        sdir = os.path.join(extract_dir, spec["prefix"])
        files_by_scenario[scen] = sorted(f for f in os.listdir(sdir) if f.endswith(".csv"))
        for fname in files_by_scenario[scen]:
            path = os.path.join(sdir, fname)
            rec = {"file": fname, "scenario": scen}
            hdr, columns = G.parse_header(path)
            file_id = hdr["FILE_ID"][0]
            m = spec["file_id_re"].match(file_id)
            rec["FILE_ID"] = file_id
            rec["file_id_matches_filename"] = f"THOR-Magni_{file_id}.csv" == fname and m is not None
            if scen == "Scenario_4":
                rec["day"], rec["condition"], rec["run"] = (m.group(1), m.group(2), int(m.group(3))) if m else (None, None, None)
            else:
                rec["day"], rec["condition"], rec["run"] = (m.group(1), "S5", int(m.group(2))) if m else (None, None, None)
            rec["header_units"] = dict(zip(hdr["MODALITIES_WITH_UNITS"], hdr["MODALITIES_UNITS_SPECIFIED"]))
            rec["N_FRAMES_QTM"] = int(hdr["N_FRAMES_QTM"][0])
            rec["N_BODIES"] = int(hdr["N_BODIES"][0])
            rec["N_MARKERS"] = int(hdr["N_MARKERS"][0])
            rec["n_columns"] = len(columns)
            bodies, problems, marker_bodies = classify_bodies(hdr)
            rec["bodies"] = [{"name": b.name, "role": b.role, "n_markers": b.n_markers, "kind": b.kind} for b in bodies]
            rec["bodies_with_markers"] = marker_bodies
            rec["separate_armod_or_nao_body"] = any(re.search(r"nao|armod", b.name, re.I) for b in bodies) or any(
                re.search(r"nao|armod", mb, re.I) for mb in marker_bodies)
            robots = [b for b in bodies if b.kind == "robot"]
            if len(robots) != 1:
                rec["loader_problems"] = problems
                per_file[file_id] = rec
                continue
            robot = robots[0]
            humans = sorted([b for b in bodies if b.kind == "human"], key=lambda b: G.helmet_num(b.name))
            rec["robot_body"] = robot.name
            rec["robot_role"] = robot.role
            if scen == "Scenario_4":
                rec["robot_role_consistent_with_filename_condition"] = robot.role == CONDITION_ROLE.get(rec["condition"])
            else:
                rec["robot_role_consistent_with_filename_condition"] = None  # recorded only (S45-2)
            rec["human_bodies"] = [h.name for h in humans]
            rec["human_roles"] = {h.name: h.role for h in humans}

            df, lp = G.load_raw(path, columns, bodies)
            problems += lp
            frames = df["Frame"].to_numpy()
            t = df["Time"].to_numpy()
            dt = np.diff(t)
            rec["rows"] = len(df)
            rec["rows_equal_N_FRAMES_QTM"] = len(df) == rec["N_FRAMES_QTM"]
            rec["first_last_frame"] = [int(frames[0]), int(frames[-1])]
            rec["first_last_time_s"] = [float(t[0]), float(t[-1])]
            rec["duration_s"] = round(float(t[-1] - t[0]), 2)
            rec["duplicate_frames"] = int(pd.Series(frames).duplicated().sum())
            rec["frame_steps"] = {str(k): int(v) for k, v in pd.Series(np.diff(frames)).value_counts().items()}
            rec["time_step_values_s"] = {f"{k:.6f}": int(v) for k, v in pd.Series(np.round(dt, 6)).value_counts().items()}
            rec["time_step_max_abs_dev_from_0.01_s"] = float(np.max(np.abs(dt - G.NATIVE_STEP_S)))
            rec["time_equals_frame_times_0.01_max_abs_dev_s"] = float(np.max(np.abs(t - frames * G.NATIVE_STEP_S)))
            rec["regular_100hz_grid"] = bool(rec["duplicate_frames"] == 0 and np.all(np.diff(frames) == 1)
                                             and rec["time_step_max_abs_dev_from_0.01_s"] <= G.GRID_TOL_S)
            rec["duplicate_frame_rows"] = G.inspect_duplicate_frames(path) if rec["duplicate_frames"] else []
            steps_ok = set(np.unique(np.diff(frames)).tolist()) <= {0, 1}
            rec["grid_100hz_except_documented_duplicates"] = bool(
                steps_ok and rec["time_equals_frame_times_0.01_max_abs_dev_s"] <= G.GRID_TOL_S
                and int(frames[-1]) == rec["N_FRAMES_QTM"] and int(frames[0]) == 1
                and len(df) == rec["N_FRAMES_QTM"] + rec["duplicate_frames"]
                and all(not d["mocap_columns_differing"] for d in rec["duplicate_frame_rows"]))
            rec["body_stats"] = {b.name: G.body_stats(df, b) for b in [robot] + humans}
            rec["loader_problems"] = problems

            cR = G.xyz(df, robot.name)
            MR = G.markers_xyz(df, robot)
            rdev = robot_point_deviation_mm(df, robot)
            rec["robot_centroid_vs_marker_mean"] = {
                "all_markers_visible_frames": int(np.isfinite(rdev).sum()),
                "frames_dev_gt_1mm": int(np.sum(rdev > 1.0)),
                "frames_dev_gt_5mm": int(np.sum(rdev > 5.0)),
                "max_dev_mm": round(float(np.nanmax(rdev)), 4) if np.isfinite(rdev).any() else None,
            }
            cands = []
            for h in humans:
                cH = G.xyz(df, h.name)
                d_mm = np.hypot(cR[:, 0] - cH[:, 0], cR[:, 1] - cH[:, 1])
                for i in G.find_candidates(d_mm):
                    cands.append((int(frames[i]), G.helmet_num(h.name), int(i), h, float(d_mm[i])))
            cands.sort(key=lambda x: (x[0], x[1]))
            acc, hum_cache = [], {}
            for rank, (fr, _, i, h, dmm) in enumerate(cands, start=1):
                if h.name not in hum_cache:
                    hum_cache[h.name] = (G.xyz(df, h.name), G.markers_xyz(df, h))
                cH, MH = hum_cache[h.name]
                chk = G.window_checks(df, t, frames, robot, h, cR, cH, MR, MH, i, half)
                flags = list(chk["flags"])
                if not flags:
                    ov = [a for a in acc if abs(a["frame_min"] - fr) <= 2 * half]
                    if ov:
                        flags.append("S1_overlaps_selected_window:" + "|".join(a["window_id"] for a in ov))
                    if len(acc) >= CAP:
                        flags.append(CAP_FLAG)
                status = "selected" if not flags else "excluded"
                wid = ""
                if status == "selected":
                    wid = f"E2W-{file_id}-{len(acc) + 1}"
                    w = {
                        "window_id": wid, "scenario": scen, "recording": file_id, "day": rec["day"],
                        "condition": rec["condition"], "run": rec["run"], "robot_body": robot.name,
                        "robot_role": robot.role, "focal_human": h.name, "focal_role": h.role, "frame_min": fr,
                        "t_min_s": round(float(t[i]), 2), "centre_distance_at_min_m": round(dmm / 1000, 4),
                        "window_start_s": round(float(t[i - half]), 2), "window_end_s": round(float(t[i + half]), 2),
                        "window_frames": [int(frames[i - half]), int(frames[i + half])], "n_samples": 2 * half + 1,
                        "derivative_guard_2s_complete": G.guard_ok(t, frames, cR, cH, i, half + 200),
                        "robot_all_markers_visible_samples": int(np.isfinite(rdev[i - half:i + half + 1]).sum()),
                        "robot_centroid_vs_marker_mean_gt_1mm_samples": int(np.sum(rdev[i - half:i + half + 1] > 1.0)),
                        "robot_centroid_vs_marker_mean_max_mm": round(float(np.nanmax(rdev[i - half:i + half + 1])), 4)
                        if np.isfinite(rdev[i - half:i + half + 1]).any() else None,
                    }
                    acc.append(w)
                    selected.append(w)
                log_rows.append({
                    "recording": file_id, "scenario": scen, "day": rec["day"], "condition": rec["condition"],
                    "run": rec["run"], "candidate_rank_in_recording": rank, "focal_human_id": h.name,
                    "focal_human_role": h.role, "robot_body_id": robot.name, "frame_of_min": fr,
                    "time_of_min_s": f"{t[i]:.2f}", "centre_distance_at_min_m": f"{dmm / 1000:.4f}",
                    "window_start_s": f"{t[i] - 4.0:.2f}", "window_end_s": f"{t[i] + 4.0:.2f}",
                    "status": status, "primary_reason": flags[0] if flags else "selected",
                    "all_reasons": ";".join(flags),
                    "detail": json.dumps(chk["detail"], sort_keys=True) if chk["detail"] else "",
                    "window_id": wid,
                })
            rec["n_candidates"] = len(cands)
            rec["n_selected"] = len(acc)
            rec["selected_window_ids"] = [a["window_id"] for a in acc]
            # informational: a cap of 4 (Scenario 3 gate) would have added the first cap-only exclusion
            rec["cap4_would_add"] = int(any(r["recording"] == file_id and r["all_reasons"] == CAP_FLAG for r in log_rows))
            per_file[file_id] = rec

    # ---- Aggregate + conditions ------------------------------------------------------------
    log_df = pd.DataFrame(log_rows)
    reasons = log_df["primary_reason"].str.replace(r":.*$", "", regex=True).value_counts().to_dict() if len(log_df) else {}
    all_flags = {}
    for s in log_df.get("all_reasons", []):
        for f in filter(None, s.split(";")):
            k = f.split(":")[0]
            all_flags[k] = all_flags.get(k, 0) + 1
    recs_with = sorted({w["recording"] for w in selected})
    per_rec_counts = {k: v.get("n_selected", 0) for k, v in per_file.items()}
    days = sorted({w["day"] for w in selected})
    overlap_pairs = []
    for k in per_file:
        ws = [w for w in selected if w["recording"] == k]
        for a in range(len(ws)):
            for b in range(a + 1, len(ws)):
                if abs(ws[a]["frame_min"] - ws[b]["frame_min"]) <= 2 * half:
                    overlap_pairs.append([ws[a]["window_id"], ws[b]["window_id"]])

    stats_ok = all("body_stats" in v for v in per_file.values())
    loader_ok = stats_ok and all(not v["loader_problems"] for v in per_file.values())
    grid_ok = stats_ok and all(v["grid_100hz_except_documented_duplicates"] for v in per_file.values())
    windows_regular = all(r["status"] != "selected" or "Q1_time_grid" not in r["all_reasons"] for r in log_rows)
    units_ok = all(v["header_units"].get("Time") == "s" and v["header_units"].get("QTM_CENTROID") == "mm"
                   and v["header_units"].get("QTM_MARKER") == "mm" for v in per_file.values())
    zup_ok = stats_ok and all(
        v["body_stats"][v["robot_body"]]["centroid_z_median_m"] is not None
        and (0.2 <= v["body_stats"][v["robot_body"]]["centroid_z_median_m"] <= 1.5)
        and all(v["body_stats"][h]["centroid_z_median_m"] is not None
                and 1.2 <= v["body_stats"][h]["centroid_z_median_m"] <= 2.2 for h in v["human_bodies"])
        for v in per_file.values())
    ref_ok = stats_ok and all(
        s["centroid_minus_marker_mean_xy_mm_median_p99_max"] is not None
        and s["centroid_minus_marker_mean_xy_mm_median_p99_max"][0] <= G.REFERENCE_POINT_MEDIAN_TOL_MM
        for v in per_file.values() for s in v["body_stats"].values())
    ref_detail = {k: {b: s["centroid_minus_marker_mean_xy_mm_median_p99_max"] for b, s in v.get("body_stats", {}).items()
                      if s["centroid_minus_marker_mean_xy_mm_median_p99_max"] is None
                      or s["centroid_minus_marker_mean_xy_mm_median_p99_max"][0] > G.REFERENCE_POINT_MEDIAN_TOL_MM}
                  for k, v in per_file.items()}
    ref_detail = {k: v for k, v in ref_detail.items() if v}
    roles_ok = all(v["file_id_matches_filename"] and v.get("robot_role_consistent_with_filename_condition") is not False
                   for v in per_file.values())
    no_armod_body = not any(v["separate_armod_or_nao_body"] for v in per_file.values())
    decim = G.decimation_table()
    rates_supported = [r["rate_hz"] for r in decim if r["supported_by_exact_decimation"]] if grid_ok else []
    rates_unsupported = [r["rate_hz"] for r in decim if r["rate_hz"] not in rates_supported]
    n_csv = {s: len([e for e in extracted if e["member"].startswith(SCENARIOS[s]["prefix"])]) for s in SCENARIOS}

    c1 = (archive_info["md5_matches_zenodo"] and archive_info["size_matches_zenodo"] and bad_member is None
          and all(n_csv[s] == len(files_by_scenario[s]) == SCENARIOS[s]["n_files"] for s in SCENARIOS) and loader_ok)
    c2 = loader_ok and units_ok and zup_ok and ref_ok and roles_ok and grid_ok
    n_sel = len(selected)
    c3 = n_sel >= MIN_WINDOWS and len(recs_with) >= MIN_RECORDINGS and not overlap_pairs and max(per_rec_counts.values()) <= CAP
    c4 = n_sel > 0 and all(r["status"] != "selected" or r["all_reasons"] == "" for r in log_rows)
    c5 = grid_ok and windows_regular and len(rates_unsupported) == 0
    c7 = True
    robot_z = {k: v["body_stats"][v["robot_body"]]["centroid_z_median_m"] for k, v in per_file.items() if "body_stats" in v}
    robot_radius = {k: v["body_stats"][v["robot_body"]]["clean_frame_max_marker_radius_m"] for k, v in per_file.items()
                    if "body_stats" in v}
    robot_cov = {k: v["body_stats"][v["robot_body"]]["centroid_xy_finite_fraction"] for k, v in per_file.items()
                 if "body_stats" in v}
    human_cov = [s["centroid_xy_finite_fraction"] for v in per_file.values() if "body_stats" in v
                 for b, s in v["body_stats"].items() if b != v["robot_body"]]
    conditions = {
        "1_archive_files_checksums_raw_loading": {
            "pass": bool(c1),
            "evidence": (f"size {size} B and MD5 {md5} match Zenodo; SHA-256 {sha256}; zip testzip OK; "
                         f"{n_csv['Scenario_4']} Scenario 4 and {n_csv['Scenario_5']} Scenario 5 CSVs extracted with CRC-32 "
                         "verified and SHA-256 recorded; raw reader (Scenario 3 gate load_raw) loaded every file; no "
                         "resampling, smoothing, interpolation, gap filling or de-duplication."),
        },
        "2_ids_units_frame_timestamps_reference_points": {
            "pass": bool(c2),
            "evidence": ("Robot = the single DARKO_Robot body with role 'Differential-Autonomous HRI Verbal*' (SC4A) or "
                         "'Differential-Autonomous HRI Multimodal' (SC4B, SC5); no separate ARMoD/NAO body or marker set in "
                         "any header. Humans = Helmet_k bodies with Visitors-* roles. Units Time s, QTM_MARKER mm, "
                         "QTM_CENTROID mm; z-up plausibility, Time = Frame x 0.01 s and centroid-vs-marker-mean checks as for "
                         "Scenario 3."),
            "sub_checks": {"loader_ok": loader_ok, "units_ok": units_ok, "z_up_ok": zup_ok, "reference_point_ok": ref_ok,
                           "roles_cross_check_ok": roles_ok, "grid_ok": grid_ok, "no_separate_armod_body": no_armod_body},
            "reference_point_failures": ref_detail,
            "robot_centroid_z_median_m": robot_z,
            "robot_clean_frame_max_marker_radius_m": robot_radius,
        },
        "3_twenty_windows_five_recordings_after_cap_3": {
            "pass": bool(c3),
            "evidence": f"{n_sel} selected non-overlapping 8 s windows from {len(recs_with)} distinct recordings "
                        f"(max {max(per_rec_counts.values())} per recording; overlaps among selected: {len(overlap_pairs)}); "
                        f"thresholds {MIN_WINDOWS} windows and {MIN_RECORDINGS} recordings, Scenarios 4 and 5 together.",
        },
        "4_within_window_quality": {
            "pass": bool(c4),
            "evidence": "Every selected window passed Q0-Q4 (Scenario 3 window_checks, unchanged).",
        },
        "5_decimation_support": {
            "pass": bool(c5),
            "evidence": f"exact decimation supported for {rates_supported}; unsupported: {rates_unsupported}.",
        },
        "6_footprint_transform": {
            "applies_centre_distance_only": True, "fails_gate": False,
            "evidence": "The marker-to-base transform of DARKO_Robot is not documented, and the ARMoD (NAO) on top has no "
                        "markers of its own; E2 is centre-distance only, as for Scenario 3.",
        },
        "7_reporting_dependence": {
            "pass": bool(c7),
            "evidence": "Recording, scenario, condition, run, focal helmet ID and role are recorded per window. All 12 "
                        "recordings are from one day (300922) and the same helmet IDs recur across recordings, so "
                        "participants very likely repeat across windows; no participant IDs exist in the CSVs. Recording-"
                        "level clustering is the only available unit (day-level clustering impossible) and is disclosed.",
        },
    }
    admit = c1 and c2 and c3 and c4 and c5 and c7
    failing = [k for k, v in conditions.items() if k != "6_footprint_transform" and not v["pass"]]

    def breakdown(key):
        out = {}
        for w in selected:
            out[w[key]] = out.get(w[key], 0) + 1
        return dict(sorted(out.items()))

    recs_by = {}
    for w in selected:
        recs_by.setdefault(w["condition"], set()).add(w["recording"])
    helmet_reuse = {}
    for w in selected:
        helmet_reuse.setdefault(w["focal_human"], []).append(w["window_id"])
    result = {
        "schema": "e2-gate-assessment/1",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": "experiments/e2-v2-s45.yaml",
        "protocol_sha256": G.file_digest(str(PROTOCOL), "sha256"),
        "task_id": "E2-GATE-S45",
        "metric_blind_statement": "No registered metric (path ratio, jerk, irregularity, overacceleration, clearance), "
                                  "verdict or observation-error effect was computed on Scenario 4/5 data. Selection used only "
                                  "the declared rules.",
        "pre_rule_exploration_disclosure": "Before the protocol was committed, only the 16 header rows of the 12 Scenario 4/5 "
                                           "CSVs and docs/tutorials.md were read; no position, time or rotation cell.",
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                        "platform": platform.platform(), "script": "dev/e2/thor_magni_gate_s45.py",
                        "reused_functions_from": "dev/e2/thor_magni_gate.py",
                        "reused_script_sha256": G.file_digest(str(HERE / "thor_magni_gate.py"), "sha256")},
        "archive": archive_info,
        "licence": G.LICENCE,
        "extracted_files": extracted,
        "rules": RULES_S45,
        "time_grid": {"native_rate_hz": 100.0 if grid_ok else None, "all_files_regular": grid_ok},
        "decimation": {"table": decim, "supported_rates_hz": rates_supported, "unsupported_rates_hz": rates_unsupported},
        "reference_points": {
            "robot": "DARKO_Robot rigid-body centroid (7 markers), projected to (x, y); body-to-footprint transform not "
                     "documented; the ARMoD (NAO) on top has no rigid body or markers in the files.",
            "human": "Helmet_k rigid-body centroid (head), projected to (x, y).",
        },
        "recordings": per_file,
        "counts": {
            "recordings_scanned": len(per_file),
            "candidates_total": int(len(log_rows)),
            "candidates_per_recording": {k: v.get("n_candidates", 0) for k, v in per_file.items()},
            "selected_windows_total": n_sel,
            "selected_windows_per_recording": per_rec_counts,
            "selected_windows_by_scenario": breakdown("scenario"),
            "selected_windows_by_condition": breakdown("condition"),
            "recordings_with_windows_by_condition": {k: len(v) for k, v in sorted(recs_by.items())},
            "selected_windows_by_focal_role": breakdown("focal_role"),
            "recordings_with_selected_windows": len(recs_with),
            "distinct_days_with_selected_windows": len(days),
            "primary_exclusion_reasons": reasons,
            "all_flag_counts": all_flags,
            "selected_windows_with_2s_derivative_guard": int(sum(w["derivative_guard_2s_complete"] for w in selected)),
            "additional_windows_under_scenario3_gate_cap_4": int(sum(v.get("cap4_would_add", 0) for v in per_file.values())),
            "robot_centroid_xy_coverage_by_recording": robot_cov,
            "human_centroid_xy_coverage_min_median_max": [round(float(x), 4) for x in np.percentile(human_cov, [0, 50, 100])]
            if human_cov else None,
        },
        "selected_windows": selected,
        "dependence": {"selected_windows_by_day": {d: [w["window_id"] for w in selected if w["day"] == d] for d in days},
                       "selected_windows_by_helmet": helmet_reuse, "participant_ids_available": False,
                       "overlapping_selected_window_pairs": overlap_pairs},
        "robustness": {
            "candidates_excluded_solely_by_Q1_Q3_or_Q4": int(sum(
                1 for r_ in log_rows
                if any(f.startswith(("Q1", "Q3", "Q4")) for f in r_["all_reasons"].split(";"))
                and not any(f.startswith(("Q0", "Q2")) for f in r_["all_reasons"].split(";")))),
            "note": "If 0, the selected set depends only on Q0 (context), Q2 (completeness), overlap and the cap.",
        },
        "gate_conditions": conditions,
        "recommendation": "admit" if admit else "drop",
        "failing_conditions": failing,
        "scope_if_admitted": "centre-distance-only E2 (condition 6 applies); raw branch only; E4-R with an assumed 0.30 m radius",
    }
    with open(os.path.join(out_dir, "e2-gate-assessment-s45.json"), "w") as fh:
        json.dump(result, fh, indent=1, sort_keys=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    cols = ["recording", "scenario", "day", "condition", "run", "candidate_rank_in_recording", "focal_human_id",
            "focal_human_role", "robot_body_id", "frame_of_min", "time_of_min_s", "centre_distance_at_min_m",
            "window_start_s", "window_end_s", "status", "primary_reason", "all_reasons", "window_id", "detail"]
    log_df = log_df[cols] if len(log_df) else pd.DataFrame(columns=cols)
    log_df.to_csv(os.path.join(out_dir, "e2-gate-selection-log-s45.csv"), index=False, lineterminator="\n")
    print(json.dumps({"recommendation": result["recommendation"], "failing": failing, "counts": result["counts"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
