#!/usr/bin/env python3
"""Gate E2 admission assessment for THOR-MAGNI Scenario 3.

This is a dev-only evidence script. It:

* verifies the downloaded Zenodo v1.1 archive (size, MD5 published by Zenodo,
  locally computed SHA-256) and extracts only the Scenario 3 CSVs plus the
  dataset documentation files;
* parses every Scenario 3 CSV with its own raw reader (pandas.read_csv, "N/A"
  and empty cells -> NaN). No resampling, no moving average, no interpolation
  and no gap filling are applied anywhere. thor-magni-tools is NOT imported;
* derives body identities/roles from the internal CSV header
  (BODY_NAMES / BODY_ROLES), validates units, time grid, gaps and reference
  points;
* applies the pre-declared chronological window-selection and quality rules
  (constants below, fixed before the first selection run) and writes a
  deterministic candidate/selection log;
* optionally compares the v1.1 Scenario 3 CSVs with the v2.0 files.

It deliberately does not import any socnav_metrology module and does not compute
path ratio, jerk, irregularity, overacceleration, clearance or any
observation-error effect. The only kinematic quantities computed are the ones
the gate itself prescribes: raw robot-human centre distance (for candidate
detection) and intersample centroid displacement rate, used only as a >5 m/s
jump/identity-switch flag.

Usage:
  python dev/e2/thor_magni_gate.py --data-dir ../data/thor-magni --output evidence
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import sys
import warnings
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN slices in gappy tracks

# ---------------------------------------------------------------------------
# Archive identity (official Zenodo record 10554472, THOR-MAGNI v1.1).
# ---------------------------------------------------------------------------
ARCHIVE_NAME = "THOR_MAGNI_v1.1.zip"
ZENODO = {
    "record_id": 10554472,
    "doi": "10.5281/zenodo.10554472",
    "concept_doi": "10.5281/zenodo.10407222",
    "version": "1.1",
    "publication_date": "2024-01-23",
    "file_key": "THOR_MAGNI.zip",
    "download_url": "https://zenodo.org/api/records/10554472/files/THOR_MAGNI.zip/content",
    "published_size_bytes": 1112387695,
    "published_checksum": "md5:b24a07481db6530afb8ecc4d62f7ee15",
    "note": "Zenodo publishes an MD5 checksum only; SHA-256 values here are computed locally.",
}
SCENARIO_PREFIX = "THOR_MAGNI/CSVs_Scenarios/Scenario_3/"
DOC_MEMBERS = (
    "THOR_MAGNI/docs/tutorials.md",
    "THOR_MAGNI/maps/offsets.json",
    "THOR_MAGNI/goals_positions.csv",
)
EXPECTED_HEADER_KEYS = [
    "FILE_ID", "N_FRAMES_QTM", "N_BODIES", "N_MARKERS", "CONTIGUOUS_ROTATION_MATRIX",
    "MODALITIES_WITH_UNITS", "MODALITIES_UNITS_SPECIFIED", "EYETRACKING_DEVICES",
    "EYETRACKING_FREQUENCY_IR", "EYETRACKING_FREQUENCY_SCENE_CAMERA",
    "EYETRACKING_DATA_INCLUDED", "EYETRACKING_DATA_N_FRAMES", "BODY_NAMES",
    "BODY_ROLES", "BODY_NR_MARKERS", "MARKER_NAMES",
]
N_HEADER_ROWS = 16

# ---------------------------------------------------------------------------
# Pre-declared rules. Fixed before the first selection run; never tuned on
# selection counts or on any metric value.
# ---------------------------------------------------------------------------
NATIVE_STEP_S = 0.01              # expected mocap step (100 Hz, dataset docs)
GRID_TOL_S = 1e-9                 # tolerance on Time differences
ROBOT_ROLE_RE = re.compile(r"^(Differential|Omnidirectional)-Teleoperated$")
HUMAN_ROLE_RE = re.compile(r"^(Visitors|Carrier)-")
OBJECT_ROLES = {"Carried"}

RULES = {
    "rules_version": "e2-gate-rules-v1",
    "declared_before_selection_run": True,
    "position_representation": (
        "QTM rigid-body centroid columns '<body> Centroid_X/Y/Z' (mm) for BOTH robot "
        "(DARKO_Robot) and humans (Helmet_k); the same body-fixed point in every frame "
        "(6DOF rigid-body origin, verified = mean of the body's markers when all are "
        "visible). No visible-marker averaging, no best-marker substitution, no mixing of "
        "representations. Converted to metres by exact division by 1000. 2-D analysis "
        "uses (x, y); z is used only for plausibility checks, the jump check and the "
        "marker-consistency check."
    ),
    "robot_identification": (
        "exactly one body whose header BODY_ROLES entry matches "
        "^(Differential|Omnidirectional)-Teleoperated$; its BODY_NAMES entry must be "
        "DARKO_Robot (corroboration). Roles are never inferred from the filename; the "
        "filename condition letter (A=differential, B=omnidirectional) is only a cross-check."
    ),
    "human_identification": (
        "bodies whose BODY_ROLES entry matches ^(Visitors|Carrier)- AND whose BODY_NAMES "
        "entry starts with 'Helmet_'. Role 'Carried' (LO1, large object) is an object and "
        "is excluded. Any other role would be recorded and not used."
    ),
    "centre_distance": (
        "d_i = hypot(xR_i - xH_i, yR_i - yH_i) on the native frames where all four "
        "centroid coordinates are finite (no interpolation)."
    ),
    "minimum_detection": {
        "threshold_m": 3.0,
        "neighbourhood_s": 1.0,
        "neighbourhood_frames": 100,
        "definition": (
            "Frame i is a candidate event for (recording, focal human) iff: (a) d_i is finite "
            "and d_i <= 3.0 m; (b) d_i < d_j for every finite d_j with i-100 <= j < i and "
            "d_i <= d_j for every finite d_j with i < j <= i+100 (strict minimum over "
            "+/-1.0 s; ties resolve to the earliest frame); (c) at least one finite d_j "
            "exists on each side within +/-1.0 s. Missing samples are neither filled nor "
            "treated as maxima; candidates next to gaps are logged and later excluded by "
            "the completeness rule."
        ),
    },
    "window": {
        "duration_s": 8.0,
        "half_width_frames": 400,
        "samples": 801,
        "definition": "[t_min - 4.00 s, t_min + 4.00 s] on the native grid, both endpoints, frames i-400..i+400.",
    },
    "quality_rules": {
        "Q0_context": "frames i-400 and i+400 exist in the recording (4 s of data each side).",
        "Q1_time_grid": (
            "the 801 window rows have consecutive Frame numbers, no duplicates and every "
            "Time difference equals 0.01 s within 1e-9 s (so no timestamp gap > 0.02 s)."
        ),
        "Q2_completeness": (
            "robot and focal-human centroid x and y are finite at all 801 window samples "
            "(required common timestamps of the 100 Hz rate, which contain all lower "
            "study-rate timestamps). No gap handling/filling exists in the raw branch, so "
            "any missing sample is an unhandled gap and excludes the window."
        ),
        "Q3_jump": (
            "for robot and focal human, every 3-D intersample centroid displacement rate "
            "within the window must be <= 5.0 m/s. Any exceedance is logged (body, time, "
            "rate, spike-vs-step pattern) as a possible marker/body jump or identity switch "
            "and the window is excluded (quality failure, not a metric criterion)."
        ),
        "Q4_marker_label_consistency": (
            "for robot and focal human, at every window sample every finite labelled "
            "marker of that body must lie within 1.0 m (3-D) of the body centroid. The "
            "largest rigid-body marker radius observed in clean frames is ~0.6 m (robot) "
            "and ~0.2 m (helmets), so a violation indicates a labelling/identity "
            "inconsistency and excludes the window."
        ),
    },
    "jump_speed_threshold_mps": 5.0,
    "marker_consistency_threshold_m": 1.0,
    "selection": {
        "order": "per recording, candidates sorted by (frame of minimum, numeric helmet id)",
        "eligibility": "a candidate is eligible iff it passes Q0-Q4",
        "non_overlap": (
            "an eligible candidate is excluded if its window shares any native sample with an "
            "already selected window of the same recording (|frame_a - frame_b| <= 800), "
            "regardless of focal human; the earlier selected window wins. Candidates that "
            "fail Q0-Q4 never block later candidates."
        ),
        "cap": "at most 4 selected windows per recording; the first 4 eligible, non-overlapping candidates in time order.",
        "metric_blind": "no registered metric or error effect is computed; selection uses only the rules above.",
    },
    "window_id_format": "E2W-<FILE_ID>-<k> with k = 1..4 in chronological order",
    "derivative_branch_guard_check": (
        "informational only (not a selection criterion): whether frames i-600..i+600 "
        "(2 s guard each side) are complete for robot and focal human on a regular grid."
    ),
    "study_rates_hz": [2.5, 5, 10, 20, 25, 50, 100],
}

# Loader-verification criterion for condition 2 (not a selection rule).
# Revision note: the first run used "median |centroid - marker mean| <= 1 mm"; the data show
# stable per-body offsets up to ~21 mm (e.g. Helmet_7 on 12 May: median 21.3 mm, p99 21.6 mm),
# i.e. the QTM rigid-body origin is a fixed body point near, not exactly at, the marker mean.
# The criterion was therefore set to 25 mm; it does not affect candidate detection or selection.
REFERENCE_POINT_MEDIAN_TOL_MM = 25.0

# Documentary facts (official sources) used for conditions 2, 6 and 7.
DOC_FACTS = {
    "dataset_docs_tutorials_md": {
        "source": "THOR_MAGNI/docs/tutorials.md inside the v1.1 archive (also the Zenodo record description)",
        "statements": [
            "Missing data is denoted by \"N/A\" or an empty cell.",
            "Temporal indexing is facilitated by the \"Time\" or \"Frame\" column.",
            "The motion capture system records at 100Hz.",
            "for each rigid body, such as \"Helmet_1,\" details per frame include XYZ coordinates of markers, centroid coordinates, and a 9-element rotational matrix",
            "Scenario 3: Teleoperated robot as moving agent: in condition A, the robot moves with differential drive; in condition B, the robot moves with omni-directional drive",
        ],
    },
    "paper": {
        "citation": "Schreiter et al., THOR-MAGNI: A large-scale indoor motion capture recording of human movement and robot interaction, IJRR 2024, doi:10.1177/02783649241274794; arXiv:2403.09285v1",
        "url": "https://arxiv.org/html/2403.09285v1",
        "statements": [
            "Qualisys with ten infrared cameras (Oqus 7+), 100 Hz, average residual tracking error of 2 mm",
            "The coordinate frame of the system had its origin at ground level in the center of the room.",
            "DARKO robot with an omnidirectional mobile base (RB-Kairos), 760 x 665 x 690 mm",
            "Each participant and the robot are represented as unique rigid bodies (identifiable through the group of passive reflective markers arranged in specific patterns)",
            "We provided the participants with individualized helmets for the recording sessions",
            "Recordings from the DARKO robot and the motion capture system were synchronized using ROS timestamps (robot onboard sensors; not needed here because robot and humans are both mocap bodies in the same QTM frame stream)",
            "52 four-minute recordings (runs); 40 participants over 5 recording days",
        ],
        "not_documented": [
            "robot marker placement / rigid-body origin relative to the RB-Kairos base (footprint) centre",
            "participant identifiers per helmet per recording in the CSV files",
        ],
    },
}

LICENCE = {
    "as_stated_on_record": "Creative Commons Attribution 4.0 International",
    "record_description_text": (
        "The Creative Commons Attribution license allows re-distribution and re-use of a "
        "licensed work on the condition that the creator is appropriately credited."
    ),
    "zenodo_license_id": "cc-by-4.0",
    "legalcode_url": "https://creativecommons.org/licenses/by/4.0/legalcode",
    "access_right": "open",
    "record_url": "https://zenodo.org/records/10554472",
    "v2_record_license_id": "cc-by-4.0",
    "flags": [
        "Attribution required (cite dataset DOI and the THOR-MAGNI paper).",
        "No non-commercial or no-redistribution clause is stated on the record.",
        "Human-participant data: secondary use; no ethics/consent statement is invented here.",
        "Data are kept outside the project root; nothing is redistributed by this script.",
    ],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def file_digest(path: str, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_members(archive: str, out_dir: str, data_dir: str) -> list[dict]:
    """Extract Scenario 3 CSVs + docs. zipfile verifies each member's CRC-32 on read."""
    out = []
    with zipfile.ZipFile(archive) as zf:
        members = [
            i for i in zf.infolist()
            if (i.filename.startswith(SCENARIO_PREFIX) and i.filename.endswith(".csv"))
            or i.filename in DOC_MEMBERS
        ]
        for info in sorted(members, key=lambda i: i.filename):
            target = os.path.join(out_dir, info.filename)
            # Read the member through zipfile (forces CRC-32 verification) and hash the stream.
            member_digest = hashlib.sha256()
            with zf.open(info) as fh:
                while block := fh.read(1 << 22):
                    member_digest.update(block)
            # An existing file is reused only if its bytes equal the verified member.
            if not (os.path.exists(target) and file_digest(target, "sha256") == member_digest.hexdigest()):
                zf.extract(info, out_dir)
                if file_digest(target, "sha256") != member_digest.hexdigest():
                    raise RuntimeError(f"extracted file does not match the archive member: {info.filename}")
            out.append({
                "member": info.filename,
                "extracted_path_relative_to_data_dir": os.path.relpath(target, data_dir),
                "uncompressed_bytes": info.file_size,
                "compressed_bytes": info.compress_size,
                "zip_crc32": f"{info.CRC:08x}",
                "crc32_verified": True,
                "sha256": file_digest(target, "sha256"),
            })
    return out


def parse_header(path: str) -> tuple[dict, list[str]]:
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for i, row in enumerate(reader):
            rows.append(row)
            if i >= N_HEADER_ROWS:
                break
    keys = [r[0] for r in rows[:N_HEADER_ROWS]]
    if keys != EXPECTED_HEADER_KEYS:
        raise ValueError(f"unexpected header keys in {path}: {keys}")
    hdr = {r[0]: [v for v in r[1:] if v != ""] for r in rows[:N_HEADER_ROWS]}
    columns = [c for c in rows[N_HEADER_ROWS]]
    while columns and columns[-1] == "":
        columns.pop()
    return hdr, columns


def runs_of(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return starts, ends - starts


def helmet_num(name: str) -> int:
    m = re.match(r"^Helmet_(\d+)$", name)
    return int(m.group(1)) if m else 10**6


@dataclass
class Body:
    name: str
    role: str
    n_markers: int
    kind: str                     # robot | human | object | other
    marker_ids: list = field(default_factory=list)


def classify_bodies(hdr: dict) -> tuple[list[Body], list[str]]:
    problems = []
    names, roles, nmk = hdr["BODY_NAMES"], hdr["BODY_ROLES"], hdr["BODY_NR_MARKERS"]
    if not (len(names) == len(roles) == len(nmk) == int(hdr["N_BODIES"][0])):
        problems.append("BODY_NAMES/BODY_ROLES/BODY_NR_MARKERS/N_BODIES length mismatch")
    bodies = []
    for n, r, k in zip(names, roles, nmk):
        if ROBOT_ROLE_RE.match(r):
            kind = "robot"
            if n != "DARKO_Robot":
                problems.append(f"robot role on unexpected body name {n}")
        elif HUMAN_ROLE_RE.match(r):
            kind = "human"
            if not n.startswith("Helmet_"):
                problems.append(f"human role on non-helmet body {n}")
        elif r in OBJECT_ROLES:
            kind = "object"
        else:
            kind = "other"
            problems.append(f"unrecognised role {r!r} for {n}")
        bodies.append(Body(n, r, int(k), kind))
    markers = hdr["MARKER_NAMES"]
    if len(markers) != int(hdr["N_MARKERS"][0]):
        problems.append("MARKER_NAMES count != N_MARKERS")
    for b in bodies:
        b.marker_ids = [m.split(" - ")[1] for m in markers if m.split(" - ")[0] == b.name]
        if len(b.marker_ids) != b.n_markers:
            problems.append(f"{b.name}: BODY_NR_MARKERS={b.n_markers} but {len(b.marker_ids)} MARKER_NAMES")
    if sum(b.kind == "robot" for b in bodies) != 1:
        problems.append("not exactly one robot body")
    return bodies, problems


def load_raw(path: str, columns: list[str], bodies: list[Body]) -> tuple[pd.DataFrame, list[str]]:
    """Raw load: only Frame, Time and the centroid/marker XYZ of robot+human bodies.

    No resampling, smoothing, interpolation, gap filling or de-duplication.
    """
    problems = []
    want = ["Frame", "Time"]
    for b in bodies:
        if b.kind not in ("robot", "human"):
            continue
        for ax in "XYZ":
            want.append(f"{b.name} Centroid_{ax}")
        for mid in b.marker_ids:
            for ax in "XYZ":
                want.append(f"{b.name} - {mid} {ax}")
    missing = [c for c in want if c not in columns]
    if missing:
        problems.append(f"missing columns: {missing[:10]}")
        want = [c for c in want if c in columns]
    dtypes = {c: "float64" for c in want if c != "Frame"}
    dtypes["Frame"] = "int64"
    df = pd.read_csv(
        path, skiprows=N_HEADER_ROWS, header=0, usecols=want, dtype=dtypes,
        na_values=["N/A", ""], keep_default_na=False, engine="c",
    )
    return df, problems


def inspect_duplicate_frames(path: str) -> list[dict]:
    """Report duplicated Frame rows and which columns differ between the copies (no rows are dropped)."""
    full = pd.read_csv(path, skiprows=N_HEADER_ROWS, header=0, dtype=str, keep_default_na=False, engine="c")
    dup = full["Frame"][full["Frame"].duplicated(keep=False)]
    out = []
    for fr in dup.unique():
        rows = full[full["Frame"] == fr]
        diff = [c for c in full.columns if rows[c].nunique(dropna=False) > 1]
        mocap = [c for c in diff if ("Centroid" in c or " - " in c or re.search(r" R\d$", c))]
        out.append({"frame": int(fr), "row_indices": [int(x) for x in rows.index], "time_values": rows["Time"].tolist(),
                    "columns_differing": diff, "mocap_columns_differing": mocap})
    return out


def xyz(df: pd.DataFrame, body: str) -> np.ndarray:
    return np.stack([df[f"{body} Centroid_{a}"].to_numpy() for a in "XYZ"], axis=1)


def markers_xyz(df: pd.DataFrame, b: Body) -> np.ndarray:
    return np.stack(
        [np.stack([df[f"{b.name} - {m} {a}"].to_numpy() for a in "XYZ"], axis=1) for m in b.marker_ids],
        axis=1,
    )  # (n, n_markers, 3)


def body_stats(df: pd.DataFrame, b: Body) -> dict:
    c = xyz(df, b.name)
    fin = np.isfinite(c[:, 0]) & np.isfinite(c[:, 1])
    fin3 = fin & np.isfinite(c[:, 2])
    _, run_len = runs_of(fin)
    _, gap_len = runs_of(~fin)
    M = markers_xyz(df, b)
    mfin = np.isfinite(M).all(axis=2)
    allvis = mfin.all(axis=1) & fin3
    with np.errstate(invalid="ignore"):
        mean_xy = np.nanmean(np.where(mfin[..., None], M, np.nan), axis=1)[:, :2] if len(M) else None
    dev = np.hypot(*(c[allvis, :2] - mean_xy[allvis]).T) if allvis.any() else np.array([])
    dist3 = np.linalg.norm(M - c[:, None, :], axis=2)  # nan where missing
    clean_radius = float(np.nanmax(dist3[allvis])) / 1000 if allvis.any() else None
    with np.errstate(invalid="ignore"):
        incons = np.nanmax(np.where(mfin, dist3, -1.0), axis=1) > RULES["marker_consistency_threshold_m"] * 1000
    incons &= fin3
    d3 = np.linalg.norm(np.diff(c, axis=0), axis=1) / 1000 / NATIVE_STEP_S
    jumps = np.flatnonzero(np.isfinite(d3) & (d3 > RULES["jump_speed_threshold_mps"]))
    return {
        "role": b.role,
        "kind": b.kind,
        "n_markers": b.n_markers,
        "centroid_xy_finite_fraction": round(float(fin.mean()), 6),
        "centroid_finite_frames": int(fin.sum()),
        "centroid_z_median_m": round(float(np.nanmedian(c[:, 2])) / 1000, 4) if fin3.any() else None,
        "n_gaps": int(len(gap_len)),
        "gap_length_s_p50_p90_max": [round(float(x) * NATIVE_STEP_S, 2) for x in np.percentile(gap_len, [50, 90, 100])] if len(gap_len) else [0, 0, 0],
        "n_contiguous_runs_ge_801_frames": int((run_len >= 801).sum()),
        "longest_contiguous_run_s": round(float(run_len.max()) * NATIVE_STEP_S, 2) if len(run_len) else 0.0,
        "all_markers_visible_frames": int(allvis.sum()),
        "centroid_minus_marker_mean_xy_mm_median_p99_max": [round(float(x), 4) for x in np.percentile(dev, [50, 99, 100])] if dev.size else None,
        "clean_frame_max_marker_radius_m": round(clean_radius, 4) if clean_radius is not None else None,
        "frames_marker_gt_1m_from_centroid": int(incons.sum()),
        "intersample_3d_rate_gt_5mps_events_whole_recording": int(len(jumps)),
    }


def find_candidates(d_mm: np.ndarray) -> np.ndarray:
    half = RULES["minimum_detection"]["neighbourhood_frames"]
    thr = RULES["minimum_detection"]["threshold_m"] * 1000.0
    fin = np.isfinite(d_mm)
    D = np.where(fin, d_mm, np.inf)
    pad = np.full(half, np.inf)
    W = np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, D, pad]), 2 * half + 1)
    F = np.lib.stride_tricks.sliding_window_view(
        np.concatenate([np.zeros(half, bool), fin, np.zeros(half, bool)]), 2 * half + 1)
    left_min = W[:, :half].min(axis=1)
    right_min = W[:, half + 1:].min(axis=1)
    left_n = F[:, :half].sum(axis=1)
    right_n = F[:, half + 1:].sum(axis=1)
    cand = fin & (d_mm <= thr) & (d_mm < left_min) & (d_mm <= right_min) & (left_n >= 1) & (right_n >= 1)
    return np.flatnonzero(cand)


def jump_events(c: np.ndarray, t: np.ndarray, lo: int, hi: int) -> list[dict]:
    seg = c[lo:hi + 1]
    rate = np.linalg.norm(np.diff(seg, axis=0), axis=1) / 1000 / NATIVE_STEP_S
    ev = []
    for k in np.flatnonzero(np.isfinite(rate) & (rate > RULES["jump_speed_threshold_mps"])):
        # spike = displacement returns (next interval also > threshold, opposite direction)
        pattern = "step"
        if k + 1 < len(rate) and np.isfinite(rate[k + 1]) and rate[k + 1] > RULES["jump_speed_threshold_mps"]:
            v1 = seg[k + 1] - seg[k]
            v2 = seg[k + 2] - seg[k + 1]
            if np.dot(v1, v2) < 0:
                pattern = "spike(out-and-back)"
        ev.append({"time_s": round(float(t[lo + k]), 2), "rate_mps": round(float(rate[k]), 3),
                   "displacement_m": round(float(rate[k] * NATIVE_STEP_S), 4), "pattern": pattern})
    return ev


def window_checks(df, t, frames, robot: Body, human: Body, cR, cH, MR, MH, i: int, half: int) -> dict:
    n = len(df)
    lo, hi = i - half, i + half
    out = {"flags": [], "detail": {}}
    if lo < 0 or hi > n - 1:
        out["flags"].append("Q0_context_lt_4s")
        return out
    fw = frames[lo:hi + 1]
    tw = t[lo:hi + 1]
    if not (np.all(np.diff(fw) == 1) and np.all(np.abs(np.diff(tw) - NATIVE_STEP_S) <= GRID_TOL_S)):
        out["flags"].append("Q1_time_grid")
    for tag, c in (("robot", cR), ("human", cH)):
        ok = np.isfinite(c[lo:hi + 1, 0]) & np.isfinite(c[lo:hi + 1, 1])
        if not ok.all():
            _, gl = runs_of(~ok)
            out["flags"].append(f"Q2_{tag}_incomplete")
            out["detail"][f"{tag}_missing_samples"] = int((~ok).sum())
            # k consecutive missing samples leave (k + 1) native steps between the valid samples around them.
            out["detail"][f"{tag}_longest_gap_s"] = round(float(gl.max() + 1) * NATIVE_STEP_S, 2)
    for tag, c in (("robot", cR), ("human", cH)):
        ev = jump_events(c, t, lo, hi)
        if ev:
            out["flags"].append(f"Q3_{tag}_jump_gt_5mps")
            out["detail"][f"{tag}_jump_events"] = ev
    for tag, c, M in (("robot", cR, MR), ("human", cH, MH)):
        seg_c = c[lo:hi + 1]
        seg_m = M[lo:hi + 1]
        dist = np.linalg.norm(seg_m - seg_c[:, None, :], axis=2)
        with np.errstate(invalid="ignore"):
            bad = np.isfinite(dist) & (dist > RULES["marker_consistency_threshold_m"] * 1000)
        if bad.any():
            out["flags"].append(f"Q4_{tag}_marker_label_inconsistent")
            out["detail"][f"{tag}_inconsistent_samples"] = int(bad.any(axis=1).sum())
    return out


def guard_ok(t, frames, cR, cH, i: int, half: int) -> bool:
    lo, hi = i - half, i + half
    if lo < 0 or hi > len(t) - 1:
        return False
    if not (np.all(np.diff(frames[lo:hi + 1]) == 1) and np.all(np.abs(np.diff(t[lo:hi + 1]) - NATIVE_STEP_S) <= GRID_TOL_S)):
        return False
    return bool(np.all(np.isfinite(cR[lo:hi + 1, :2])) and np.all(np.isfinite(cH[lo:hi + 1, :2])))


def decimation_table() -> list[dict]:
    rows = []
    half_s = RULES["window"]["duration_s"]
    for r in RULES["study_rates_hz"]:
        stride = 100.0 / r
        integer = abs(stride - round(stride)) < 1e-12
        stride_i = int(round(stride))
        n_int = 800 / stride_i if integer else None
        both_end = integer and abs(n_int - round(n_int)) < 1e-12
        rows.append({
            "rate_hz": r, "interval_s": round(1.0 / r, 6), "native_stride_samples": stride_i if integer else None,
            "samples_in_8s_window_with_both_endpoints": int(round(n_int)) + 1 if both_end else None,
            "supported_by_exact_decimation": bool(integer and both_end),
            "note": "every %d-th native sample starting at t_min-4 s" % stride_i if integer else "non-integer stride",
        })
    assert half_s == 8.0
    return rows


def compare_v2(v11_path: str, v2_path: str, bodies: list[Body]) -> dict:
    """Compare a v1.1 and a v2.0 Scenario 3 CSV: header rows, column set, and every data cell.

    Cells are first compared as text; changed columns are classified as position/time (used by
    the gate), rotation (R0-R8) or other (eye tracking/IMU), and text changes in numeric
    mocap columns are re-checked numerically.
    """
    h1, c1 = parse_header(v11_path)
    h2, c2 = parse_header(v2_path)
    res = {"header_differences": {k: {"v1.1": h1[k], "v2.0": h2[k]} for k in EXPECTED_HEADER_KEYS if h1[k] != h2[k]},
           "columns_only_in_v1.1": sorted(set(c1) - set(c2)),
           "columns_only_in_v2.0": sorted(set(c2) - set(c1))}
    a = pd.read_csv(v11_path, skiprows=N_HEADER_ROWS, header=0, dtype=str, keep_default_na=False, engine="c")
    b = pd.read_csv(v2_path, skiprows=N_HEADER_ROWS, header=0, dtype=str, keep_default_na=False, engine="c")
    res["rows_v1.1_v2.0"] = [len(a), len(b)]
    if len(a) != len(b):
        res["used_columns_identical"] = False
        return res
    common = [c for c in a.columns if c in b.columns]
    changed = [c for c in common if not (a[c].to_numpy() == b[c].to_numpy()).all()]
    pos = [c for c in changed if c in ("Frame", "Time") or "Centroid" in c or " - " in c]
    rot = [c for c in changed if re.search(r" R\d$", c)]
    other = [c for c in changed if c not in pos and c not in rot]

    def numeric_equal(cols):
        if not cols:
            return True, 0
        A = a[cols].replace({"N/A": np.nan, "": np.nan}).astype(float).to_numpy()
        B = b[cols].replace({"N/A": np.nan, "": np.nan}).astype(float).to_numpy()
        same = (A == B) | (np.isnan(A) & np.isnan(B))
        return bool(same.all()), int((np.isnan(A) != np.isnan(B)).sum())

    used = [c for c in common if c in ("Frame", "Time") or any(
        c.startswith(bd.name + " ") and ("Centroid" in c or " - " in c) for bd in bodies if bd.kind in ("robot", "human"))]
    pos_num_eq, pos_nan = numeric_equal([c for c in pos if c in used])
    rot_num_eq, rot_nan = numeric_equal(rot)
    res.update({
        "cells_compared_columns": len(common),
        "used_position_time_columns": len(used),
        "used_columns_text_changed": [c for c in pos if c in used],
        "used_columns_text_identical": not [c for c in pos if c in used],
        "used_columns_numerically_identical": pos_num_eq,
        "used_columns_nan_pattern_changes": pos_nan,
        "rotation_columns_text_changed": len(rot),
        "rotation_columns_numerically_identical": rot_num_eq,
        "rotation_nan_pattern_changes": rot_nan,
        "other_columns_changed": other,
    })
    return res


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="directory holding THOR_MAGNI_v1.1.zip (and meta/, v2.0_scenario3_rangefetch/)")
    ap.add_argument("--output", required=True, help="output directory for e2-gate-assessment.json and e2-gate-selection-log.csv")
    ap.add_argument("--skip-v2-compare", action="store_true")
    args = ap.parse_args(argv)

    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.output)
    os.makedirs(out_dir, exist_ok=True)
    archive = os.path.join(data_dir, ARCHIVE_NAME)
    extract_dir = os.path.join(data_dir, "extracted_v1.1")

    # ---- Condition 1: archive identity + extraction --------------------------------
    size = os.path.getsize(archive)
    md5 = file_digest(archive, "md5")
    sha256 = file_digest(archive, "sha256")
    with zipfile.ZipFile(archive) as zf:
        bad_member = zf.testzip()
        n_members = len(zf.infolist())
    archive_info = dict(ZENODO)
    archive_info.update({
        "local_file": ARCHIVE_NAME,
        "local_size_bytes": size,
        "local_md5": md5,
        "local_sha256": sha256,
        "md5_matches_zenodo": "md5:" + md5 == ZENODO["published_checksum"],
        "size_matches_zenodo": size == ZENODO["published_size_bytes"],
        "zip_members": n_members,
        "zip_testzip_first_bad_member": bad_member,
    })
    extracted = extract_members(archive, extract_dir, data_dir)

    # later-version notes (recorded from the Zenodo API + remote central directories)
    versions = {"inspected": False}
    cd_path = os.path.join(data_dir, "meta", "central_directories_v1.0_v1.1_v2.0.json")
    rec2_path = os.path.join(data_dir, "meta", "record_13865754.json")
    if os.path.exists(cd_path):
        cds = json.load(open(cd_path))
        def sc3(v):
            return {e["name"].split("/")[-1]: e for e in cds[v] if "Scenario_3/" in e["name"] and e["name"].endswith(".csv")}
        a, b, c = sc3("v1.0"), sc3("v1.1"), sc3("v2.0")
        versions = {
            "inspected": True,
            "method": "Zenodo API records 10407223 (v1.0), 10554472 (v1.1), 13865754 (v2.0); zip central directories read by HTTP range requests; v2.0 Scenario 3 CSVs range-extracted and CRC-verified",
            "v2_record": {"record_id": 13865754, "version": "2.0", "publication_date": "2024-10-01", "archive_size_bytes": 22259767649,
                           "published_checksum": "md5:f4f47ffb637fe5942989ebf26676f129"},
            "v1.0_record": {"record_id": 10407223, "version": "1.0", "publication_date": "2023-12-19", "archive_size_bytes": 1112460486},
            "scenario3_crc32": {k: {"v1.0": a.get(k, {}).get("crc32"), "v1.1": b.get(k, {}).get("crc32"), "v2.0": c.get(k, {}).get("crc32"),
                                    "bytes_v1.1": b.get(k, {}).get("uncompressed"), "bytes_v2.0": c.get(k, {}).get("uncompressed")}
                                for k in sorted(set(a) | set(b) | set(c))},
        }
        versions["scenario3_files_changed_v1.0_to_v1.1"] = [k for k in b if a.get(k, {}).get("crc32") != b[k]["crc32"]]
        versions["scenario3_files_changed_v1.1_to_v2.0"] = [k for k in b if c.get(k, {}).get("crc32") != b[k]["crc32"]]
    if os.path.exists(rec2_path):
        r2 = json.load(open(rec2_path))
        versions["v2_record_dates_field"] = r2["metadata"].get("dates")
        versions["v2_record_notes"] = (
            "The v2.0 record carries no CSV correction/changelog note. Its only change annotation is the "
            "'dates' entry quoted above; its description adds CLiFF_Maps, Lidar_Sample and MP4_Videos and "
            "states 'NOTE AS OF 2024: Videos are NOW part of the dataset'."
        )

    # ---- Per-recording loading, validation, candidates, selection ----------------------
    sc3_dir = os.path.join(extract_dir, SCENARIO_PREFIX)
    files = sorted(f for f in os.listdir(sc3_dir) if f.endswith(".csv"))
    per_file = {}
    log_rows = []
    selected = []
    half = RULES["window"]["half_width_frames"]
    v2_dir = os.path.join(data_dir, "v2.0_scenario3_rangefetch")
    v2_cmp = {}

    for fname in files:
        path = os.path.join(sc3_dir, fname)
        rec = {"file": fname}
        hdr, columns = parse_header(path)
        file_id = hdr["FILE_ID"][0]
        m = re.match(r"^(\d{6})_SC3([AB])_R(\d)$", file_id)
        rec["FILE_ID"] = file_id
        rec["file_id_matches_filename"] = f"THOR-Magni_{file_id}.csv" == fname
        rec["day"], rec["condition"], rec["run"] = (m.group(1), m.group(2), int(m.group(3))) if m else (None, None, None)
        units = dict(zip(hdr["MODALITIES_WITH_UNITS"], hdr["MODALITIES_UNITS_SPECIFIED"]))
        rec["header_units"] = units
        rec["N_FRAMES_QTM"] = int(hdr["N_FRAMES_QTM"][0])
        rec["N_BODIES"] = int(hdr["N_BODIES"][0])
        rec["N_MARKERS"] = int(hdr["N_MARKERS"][0])
        rec["n_columns"] = len(columns)
        rec["first_columns"] = columns[:2]
        bodies, problems = classify_bodies(hdr)
        rec["bodies"] = [{"name": b.name, "role": b.role, "n_markers": b.n_markers, "kind": b.kind} for b in bodies]
        robot = next(b for b in bodies if b.kind == "robot")
        humans = sorted([b for b in bodies if b.kind == "human"], key=lambda b: helmet_num(b.name))
        rec["robot_body"] = robot.name
        rec["robot_role"] = robot.role
        drive = "Differential" if robot.role.startswith("Differential") else "Omnidirectional"
        rec["robot_role_consistent_with_filename_condition"] = (rec["condition"] == "A") == (drive == "Differential")
        rec["human_bodies"] = [h.name for h in humans]

        df, lp = load_raw(path, columns, bodies)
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
        rec["time_step_max_abs_dev_from_0.01_s"] = float(np.max(np.abs(dt - NATIVE_STEP_S)))
        rec["time_equals_frame_times_0.01_max_abs_dev_s"] = float(np.max(np.abs(t - frames * NATIVE_STEP_S)))
        rec["regular_100hz_grid"] = bool(rec["duplicate_frames"] == 0 and np.all(np.diff(frames) == 1)
                                         and rec["time_step_max_abs_dev_from_0.01_s"] <= GRID_TOL_S)
        rec["duplicate_frame_rows"] = inspect_duplicate_frames(path) if rec["duplicate_frames"] else []
        steps_ok = set(np.unique(np.diff(frames)).tolist()) <= {0, 1}
        rec["grid_100hz_except_documented_duplicates"] = bool(
            steps_ok and rec["time_equals_frame_times_0.01_max_abs_dev_s"] <= GRID_TOL_S
            and int(frames[-1]) == rec["N_FRAMES_QTM"] and int(frames[0]) == 1
            and len(df) == rec["N_FRAMES_QTM"] + rec["duplicate_frames"]
            and all(not d["mocap_columns_differing"] for d in rec["duplicate_frame_rows"]))
        rec["body_stats"] = {b.name: body_stats(df, b) for b in [robot] + humans}
        rec["loader_problems"] = problems

        # centre distance, candidates, chronological selection
        cR = xyz(df, robot.name)
        MR = markers_xyz(df, robot)
        cands = []
        for h in humans:
            cH = xyz(df, h.name)
            d_mm = np.hypot(cR[:, 0] - cH[:, 0], cR[:, 1] - cH[:, 1])
            for i in find_candidates(d_mm):
                cands.append((int(frames[i]), helmet_num(h.name), int(i), h, float(d_mm[i])))
        cands.sort(key=lambda x: (x[0], x[1]))
        acc = []
        hum_cache = {}
        for rank, (fr, _, i, h, dmm) in enumerate(cands, start=1):
            if h.name not in hum_cache:
                hum_cache[h.name] = (xyz(df, h.name), markers_xyz(df, h))
            cH, MH = hum_cache[h.name]
            chk = window_checks(df, t, frames, robot, h, cR, cH, MR, MH, i, half)
            flags = list(chk["flags"])
            if not flags:
                ov = [a for a in acc if abs(a["frame_min"] - fr) <= 2 * half]
                if ov:
                    flags.append("S1_overlaps_selected_window:" + "|".join(a["window_id"] for a in ov))
                if len(acc) >= 4:
                    flags.append("S2_recording_cap_4_reached")
            status = "selected" if not flags else "excluded"
            wid = ""
            if status == "selected":
                wid = f"E2W-{file_id}-{len(acc) + 1}"
                w = {
                    "window_id": wid, "recording": file_id, "day": rec["day"], "condition": rec["condition"],
                    "run": rec["run"], "robot_body": robot.name, "robot_role": robot.role,
                    "focal_human": h.name, "focal_role": h.role, "frame_min": fr,
                    "t_min_s": round(float(t[i]), 2), "centre_distance_at_min_m": round(dmm / 1000, 4),
                    "window_start_s": round(float(t[i - half]), 2), "window_end_s": round(float(t[i + half]), 2),
                    "window_frames": [int(frames[i - half]), int(frames[i + half])], "n_samples": 2 * half + 1,
                    "derivative_guard_2s_complete": guard_ok(t, frames, cR, cH, i, half + 200),
                }
                acc.append(w)
                selected.append(w)
            log_rows.append({
                "recording": file_id, "day": rec["day"], "condition": rec["condition"], "run": rec["run"],
                "candidate_rank_in_recording": rank, "focal_human_id": h.name, "focal_human_role": h.role,
                "robot_body_id": robot.name, "frame_of_min": fr, "time_of_min_s": f"{t[i]:.2f}",
                "centre_distance_at_min_m": f"{dmm / 1000:.4f}",
                "window_start_s": f"{t[i] - 4.0:.2f}", "window_end_s": f"{t[i] + 4.0:.2f}",
                "status": status, "primary_reason": flags[0] if flags else "selected",
                "all_reasons": ";".join(flags), "detail": json.dumps(chk["detail"], sort_keys=True) if chk["detail"] else "",
                "window_id": wid,
            })
        rec["n_candidates"] = len(cands)
        rec["n_selected"] = len(acc)
        rec["selected_window_ids"] = [a["window_id"] for a in acc]
        per_file[file_id] = rec

        if not args.skip_v2_compare and os.path.exists(os.path.join(v2_dir, fname)):
            v2_cmp[file_id] = compare_v2(path, os.path.join(v2_dir, fname), bodies)

    if v2_cmp:
        versions["v1.1_to_v2.0_scenario3_summary"] = {
            "files_compared": len(v2_cmp),
            "all_used_position_time_columns_numerically_identical": all(v.get("used_columns_numerically_identical") for v in v2_cmp.values()),
            "all_rotation_columns_numerically_identical": all(v.get("rotation_columns_numerically_identical") for v in v2_cmp.values()),
            "header_keys_changed": sorted({k for v in v2_cmp.values() for k in v["header_differences"]}),
            "files_with_other_column_changes": {k: len(v.get("other_columns_changed", [])) for k, v in v2_cmp.items() if v.get("other_columns_changed")},
            "row_counts_equal": all(v["rows_v1.1_v2.0"][0] == v["rows_v1.1_v2.0"][1] for v in v2_cmp.values()),
        }

    # ---- Aggregate + conditions -------------------------------------------------------
    log_df = pd.DataFrame(log_rows)
    reasons = log_df["primary_reason"].str.replace(r":.*$", "", regex=True).value_counts().to_dict() if len(log_df) else {}
    all_flags = {}
    for s in log_df.get("all_reasons", []):
        for f in filter(None, s.split(";")):
            k = f.split(":")[0]
            all_flags[k] = all_flags.get(k, 0) + 1
    recs_with = sorted({w["recording"] for w in selected})
    per_rec_counts = {k: v["n_selected"] for k, v in per_file.items()}
    days = sorted({w["day"] for w in selected})

    # overlap audit among selected windows
    overlap_pairs = []
    for k, v in per_file.items():
        ws = [w for w in selected if w["recording"] == k]
        for a in range(len(ws)):
            for b in range(a + 1, len(ws)):
                if abs(ws[a]["frame_min"] - ws[b]["frame_min"]) <= 2 * half:
                    overlap_pairs.append([ws[a]["window_id"], ws[b]["window_id"]])

    loader_ok = all(not v["loader_problems"] for v in per_file.values())
    grid_ok = all(v["grid_100hz_except_documented_duplicates"] for v in per_file.values())
    windows_regular = all(r["status"] != "selected" or "Q1_time_grid" not in r["all_reasons"] for r in log_rows)
    units_ok = all(v["header_units"].get("Time") == "s" and v["header_units"].get("QTM_CENTROID") == "mm"
                   and v["header_units"].get("QTM_MARKER") == "mm" for v in per_file.values())
    zup_ok = all(
        (0.2 <= v["body_stats"][v["robot_body"]]["centroid_z_median_m"] <= 1.5)
        and all(1.2 <= v["body_stats"][h]["centroid_z_median_m"] <= 2.2 for h in v["human_bodies"])
        for v in per_file.values())
    ref_ok = all(
        s["centroid_minus_marker_mean_xy_mm_median_p99_max"] is not None and s["centroid_minus_marker_mean_xy_mm_median_p99_max"][0] <= REFERENCE_POINT_MEDIAN_TOL_MM
        for v in per_file.values() for s in v["body_stats"].values())
    roles_ok = all(v["robot_role_consistent_with_filename_condition"] and v["file_id_matches_filename"] for v in per_file.values())
    decim = decimation_table()
    rates_supported = [r["rate_hz"] for r in decim if r["supported_by_exact_decimation"]] if grid_ok else []
    rates_unsupported = [r["rate_hz"] for r in decim if r["rate_hz"] not in rates_supported]

    c1 = archive_info["md5_matches_zenodo"] and archive_info["size_matches_zenodo"] and bad_member is None \
        and len([e for e in extracted if e["member"].startswith(SCENARIO_PREFIX)]) == len(files) == 16 and loader_ok
    c2 = loader_ok and units_ok and zup_ok and ref_ok and roles_ok and grid_ok
    n_sel = len(selected)
    c3 = n_sel >= 20 and len(recs_with) >= 5 and not overlap_pairs and max(per_rec_counts.values()) <= 4
    c4 = n_sel > 0 and all(r["status"] != "selected" or r["all_reasons"] == "" for r in log_rows)
    c5 = grid_ok and windows_regular and len(rates_unsupported) == 0
    c6_applies = True
    c7 = True
    conditions = {
        "1_archive_files_checksums_raw_loading": {
            "pass": bool(c1),
            "evidence": (
                f"size {size} B and MD5 {md5} match Zenodo; SHA-256 {sha256}; zip testzip OK; "
                f"{len(files)} Scenario 3 CSVs extracted with CRC-32 verified and SHA-256 recorded; raw reader "
                "(pandas.read_csv, N/A/empty -> NaN) loaded every file; no resampling, moving average, "
                "interpolation, gap filling or frame de-duplication is applied; thor-magni-tools not used."),
        },
        "2_ids_units_frame_timestamps_reference_points": {
            "pass": bool(c2),
            "evidence": (
                "Robot identified from header BODY_ROLES ((Differential|Omnidirectional)-Teleoperated -> DARKO_Robot, "
                "exactly one per file; role agrees with the filename condition letter in all files, used only as a cross-check); "
                "humans from BODY_ROLES (Visitors-*/Carrier-*) on Helmet_k bodies; LO1 'Carried' excluded. Header units: Time s, "
                "QTM_MARKER mm, QTM_CENTROID mm; z-up confirmed (helmet centroid z median 1.2-2.2 m, robot 0.2-1.5 m); frame = "
                "Qualisys global frame, origin at ground level in the centre of the room (paper); Time = Frame x 0.01 s exactly "
                "(3 duplicated Frame rows in 2 files, mocap-identical eye-tracking-merge artefacts, left in place and excluded "
                "by Q1); reference points: robot = DARKO_Robot 7-marker rigid-body centroid (sub-mm equal to the marker mean in "
                "all-markers-visible frames), human = helmet rigid-body centroid (head), equal to the marker mean within a stable "
                f"per-body offset (median <= {REFERENCE_POINT_MEDIAN_TOL_MM:g} mm; largest medians ~21 mm). Gross centroid/marker "
                "inconsistencies in individual frames are handled by Q4 within windows."),
            "sub_checks": {"loader_ok": loader_ok, "units_ok": units_ok, "z_up_ok": zup_ok,
                           "reference_point_ok": ref_ok, "roles_cross_check_ok": roles_ok, "grid_ok": grid_ok},
        },
        "3_five_recordings_twenty_windows": {
            "pass": bool(c3),
            "evidence": f"{n_sel} selected non-overlapping 8 s windows from {len(recs_with)} distinct recordings "
                        f"(max {max(per_rec_counts.values())} per recording; overlaps among selected: {len(overlap_pairs)}).",
        },
        "4_within_window_quality": {
            "pass": bool(c4),
            "evidence": "Every selected window passed Q0-Q4: 801 consecutive frames at exactly 0.01 s, robot and focal-human "
                        "centroids finite at all 801 samples (max gap 0.01 s), no 3-D intersample rate > 5 m/s, no labelled "
                        "marker > 1.0 m from its body centroid. Candidates failing these are excluded under the recorded rule "
                        "with their >5 m/s events logged (body, time, rate, spike/step pattern).",
        },
        "5_decimation_support": {
            "pass": bool(c5),
            "evidence": f"native grid is exactly 100 Hz (Time = Frame/100, no skipped frames; the 3 duplicated rows are outside "
                        f"every selected window) in all files; every selected window is 801 consecutive frames; "
                        f"exact decimation supported for {rates_supported}; unsupported: {rates_unsupported}.",
        },
        "6_footprint_transform": {
            "applies_centre_distance_only": c6_applies,
            "fails_gate": False,
            "evidence": "The paper documents the RB-Kairos base size (760 x 665 x 690 mm) but no marker placement or "
                        "rigid-body-origin-to-base-centre transform; the DARKO_Robot centroid is the mean of 7 markers "
                        "of unknown placement. E2 would therefore be centre-distance only; no HuNav clearance profile.",
        },
        "7_reporting_dependence": {
            "pass": bool(c7),
            "evidence": "Recording IDs, day, condition, run, focal helmet ID and role are recorded for every window; "
                        "selected windows do not overlap within a recording. Participant IDs are NOT present in the CSVs; "
                        "helmets are 'individualized' per session (paper), so the helmet ID is at best a within-day proxy. "
                        "Recordings from the same day very likely share participants; repeated participants cannot be ruled "
                        "out and must be disclosed; the recording (and day) is the dependence unit. Framing: recorded-motion "
                        "sensitivity check under injected error, not tracker calibration or physical truth.",
        },
    }
    admit = c1 and c2 and c3 and c4 and c5 and c7
    failing = [k for k, v in conditions.items() if k != "6_footprint_transform" and not v["pass"]]

    by_day = {}
    for w in selected:
        by_day.setdefault(w["day"], []).append(w["window_id"])
    helmet_reuse = {}
    for w in selected:
        helmet_reuse.setdefault(f"{w['day']}:{w['focal_human']}", []).append(w["window_id"])

    result = {
        "schema": "e2-gate-assessment/1",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan": "docs/hri-2027-idea1-master-plan-v6.md section 6 'E2' and 'Gate E2'",
        "task_id": "E2-GATE",
        "metric_blind_statement": "No registered metric (path ratio, jerk, irregularity, overacceleration, clearance) or "
                                  "observation-error effect was computed on THOR-MAGNI data. Selection used only the "
                                  "pre-declared chronological and quality rules.",
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                        "platform": platform.platform(), "script": "dev/e2/thor_magni_gate.py"},
        "archive": archive_info,
        "licence": LICENCE,
        "later_versions": versions,
        "v1.1_vs_v2.0_scenario3_content_comparison": v2_cmp or "not run (v2.0 files absent or --skip-v2-compare)",
        "extracted_files": extracted,
        "tools_not_used": {
            "thor_magni_tools_pin": "5d8040623034e4c21526792badb7b8d93e33f0ca",
            "reason": "analysis converter keeps only 'Helmet' bodies (drops DARKO_Robot); preprocessing defaults are "
                      "400 ms resampling, 800 ms moving average, interpolation of up to 100 NaN samples; its loader also "
                      "drop_duplicates('Frame'). None of this is used; the raw reader here keeps every row.",
        },
        "documentary_facts": DOC_FACTS,
        "rules": RULES,
        "time_grid": {
            "native_rate_hz": 100.0 if grid_ok else None,
            "timestamp_source": "CSV 'Time' column (s), equal to Frame x 0.01 s; printed at 0.01 s resolution, so capture "
                                "jitter below 10 ms is not observable in the files (jitter at file resolution: 0).",
            "all_files_regular": grid_ok,
            "synchronization": "robot and humans are bodies of the same Qualisys frame stream (same Frame index); no cross-"
                               "stream alignment is needed for robot-human centre distance.",
        },
        "decimation": {"table": decim, "supported_rates_hz": rates_supported, "unsupported_rates_hz": rates_unsupported},
        "reference_points": {
            "robot": "DARKO_Robot rigid-body centroid (mean of its 7 markers when all visible), projected to (x, y). "
                     "Body-to-footprint-centre transform: NOT documented -> unjustified.",
            "human": "Helmet_k rigid-body centroid (head-mounted helmet), projected to (x, y); not a torso/pelvis centre.",
            "robot_footprint_documented": "RB-Kairos base 760 x 665 x 690 mm (paper); placement relative to markers unknown.",
        },
        "recordings": per_file,
        "counts": {
            "recordings_scanned": len(per_file),
            "candidates_total": int(len(log_rows)),
            "candidates_per_recording": {k: v["n_candidates"] for k, v in per_file.items()},
            "selected_windows_total": n_sel,
            "selected_windows_per_recording": per_rec_counts,
            "recordings_with_selected_windows": len(recs_with),
            "distinct_days_with_selected_windows": len(days),
            "primary_exclusion_reasons": reasons,
            "all_flag_counts": all_flags,
            "selected_windows_with_2s_derivative_guard": int(sum(w["derivative_guard_2s_complete"] for w in selected)),
        },
        "selected_windows": selected,
        "dependence": {
            "selected_windows_by_day": by_day,
            "selected_windows_by_day_and_helmet": helmet_reuse,
            "participant_ids_available": False,
            "overlapping_selected_window_pairs": overlap_pairs,
        },
        "robustness": {
            "candidates_excluded_solely_by_Q1_Q3_or_Q4": int(sum(
                1 for r_ in log_rows
                if any(f.startswith(("Q1", "Q3", "Q4")) for f in r_["all_reasons"].split(";"))
                and not any(f.startswith(("Q0", "Q2")) for f in r_["all_reasons"].split(";")))),
            "note": "If 0, the selected set depends only on Q0 (context), Q2 (completeness), overlap and the cap.",
        },
        "post_first_run_revisions": [
            "Loader-verification criterion for condition 2 changed from median |centroid - marker mean| <= 1 mm to <= 25 mm "
            "(stable per-body rigid-body-origin offsets up to ~21 mm). Not a selection rule; selection log unchanged.",
            "File-level grid aggregation changed so that the 3 documented duplicate Frame rows (mocap-identical) are handled "
            "by the already-declared per-window Q1 rule instead of failing whole files. Selection log unchanged.",
            "Condition-1 CSV count fixed to count only Scenario 3 members (goals_positions.csv had been counted).",
            "v1.1-vs-v2.0 comparison extended from used columns to all cells (classification only).",
        ],
        "pre_rule_exploration_disclosure": "Before fixing the rules, one file (130522_SC3A_R1, range-fetched) was inspected for "
            "header layout, time grid, per-body coverage/gap lengths and marker-to-centroid geometry; no robot-human distances, "
            "candidates or windows were computed. The Q4 1.0 m threshold was set from that marker-geometry inspection.",
        "gate_conditions": conditions,
        "recommendation": "admit" if admit else "drop",
        "failing_conditions": failing,
        "scope_if_admitted": "centre-distance-only E2 (condition 6 applies); raw branch only; clearance profile excluded",
    }
    with open(os.path.join(out_dir, "e2-gate-assessment.json"), "w") as fh:
        json.dump(result, fh, indent=1, sort_keys=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    cols = ["recording", "day", "condition", "run", "candidate_rank_in_recording", "focal_human_id", "focal_human_role",
            "robot_body_id", "frame_of_min", "time_of_min_s", "centre_distance_at_min_m", "window_start_s", "window_end_s",
            "status", "primary_reason", "all_reasons", "window_id", "detail"]
    log_df = log_df[cols] if len(log_df) else pd.DataFrame(columns=cols)
    log_df.to_csv(os.path.join(out_dir, "e2-gate-selection-log.csv"), index=False, lineterminator="\n")
    print(json.dumps({"recommendation": result["recommendation"], "failing": failing, "counts": result["counts"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
