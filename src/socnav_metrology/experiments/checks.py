"""Structural and analytic checks applied to pilot and main runs.

These checks are fixed by protocol core-v1 before any run: counts,
pairing, timing, zero-noise identity and noise-free analytic relations. They do
not look at the size or direction of observation effects.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from . import noise
from .protocol import count_cases, enumerate_cases

ROUNDOFF_JERK_MPS3 = 1e-6  # third-difference roundoff bound for |x| <= 20 m at h >= 0.01 s is ~2e-8
ANALYTIC_TOL_M = 1e-12


def _result(name: str, passed: bool, detail: Any = None) -> dict[str, Any]:
    return {"check": name, "pass": bool(passed), "detail": detail}


PAIRING_TOL = 1e-9  # (observed - clean) / sigma recovers the unit error to rounding


def _pairing_check(config: Mapping[str, Any], stage: str, rows: pd.DataFrame,
                   traces: Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Recover the injected unit errors from the retained traces and compare them with the generator.

    For the traced trial, every rate's error must be the 100 Hz base-grid error
    subset at that rate's indices and scaled by sigma, identically across sigma
    values; this is the pairing that the paired bootstrap relies on.
    """

    rates = list(config["sampling"]["rates_hz"])
    steps = dict(zip(rates, config["sampling"]["intervals_ns"], strict=True))
    branch = noise.BRANCH_CODES["scalar_speed" if stage == "e1-velocity" else "position"]
    channel = "speed" if stage == "e1-velocity" else "robot_xy"
    n_axes = 1 if stage == "e1-velocity" else 2
    codes = rows.groupby("scenario_id")["rng_scenario_code"].first().to_dict()
    checked, worst, person_checked = 0, 0.0, 0
    for key, trace in traces.items():
        scenario_id, process, sigma_text, rate_text, trial_text = key.split("|")
        sigma = float(sigma_text)
        if sigma == 0.0:
            continue
        rate = next(r for r in rates if f"{r}" == rate_text)
        clean_key = f"{scenario_id}|none|0.0|{rate_text}|{trial_text}"
        if clean_key not in traces:
            return False, {"missing_clean_trace": clean_key}
        # The robot stream, and for position stages also the person stream (its own agent code).
        streams = [(channel, "robot")]
        if channel == "robot_xy" and trace.get("person_xy") is not None and traces[clean_key].get("person_xy") is not None:
            streams.append(("person_xy", "person"))
        for stream, agent in streams:
            observed = np.asarray(trace[stream], dtype=np.float64).reshape(-1, n_axes)
            clean = np.asarray(traces[clean_key][stream], dtype=np.float64).reshape(-1, n_axes)
            unit = noise.unit_process(branch, int(codes[scenario_id]), int(trial_text), process,
                                      noise.AGENT_CODES[agent], n_axes)[noise.base_indices(steps[rate])]
            deviation = float(np.max(np.abs((observed - clean) / sigma - unit)))
            worst = max(worst, deviation)
            checked += 1
            person_checked += agent == "person"
    return checked > 0 and worst <= PAIRING_TOL, {"traces_checked": checked, "person_streams_checked": person_checked,
                                                   "max_abs_unit_deviation": worst}


def run_checks(config: Mapping[str, Any], stage: str, rows: pd.DataFrame, failures: list[dict[str, Any]], *,
               pilot: bool, traces: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    cases = enumerate_cases(config, stage, pilot=pilot)
    expected = count_cases(cases)
    observed = {"unique": int(len(rows)), "nominal": int(rows["nominal_weight"].sum())}
    results.append(_result("counts_reconcile", observed == expected, {"expected": expected, "observed": observed}))
    rates = list(config["sampling"]["rates_hz"])
    expected_keys = {(c.scenario_id, c.trial_id, float(rates[c.rate_index]), float(c.sigma), c.process) for c in cases}
    observed_keys = set(zip(rows["scenario_id"], rows["trial_id"].astype(int), rows["rate_hz"].astype(float),
                            rows["sigma"].astype(float), rows["process"], strict=True))
    results.append(_result("case_keys_equal_enumeration", observed_keys == expected_keys,
                           {"missing": len(expected_keys - observed_keys), "unexpected": len(observed_keys - expected_keys)}))
    trial_ids = sorted(rows["trial_id"].unique().tolist())
    wanted = list(config["trials"]["pilot_ids"]) if pilot else list(range(0, 100))
    results.append(_result("trial_ids", trial_ids == wanted, {"first": trial_ids[:3], "last": trial_ids[-3:]}))
    keys = ["scenario_id", "trial_id", "rate_hz", "sigma", "process"]
    results.append(_result("unique_case_keys", not rows.duplicated(keys).any()))

    phases = rows.groupby(["scenario_id", "trial_id"])["phase_ns"].nunique()
    results.append(_result("pairing_single_phase_per_scenario_trial", bool((phases == 1).all())))
    if stage == "e3":
        shared = rows.groupby("trial_id")["phase_ns"].nunique()
        results.append(_result("e3_phase_shared_across_geometries", bool((shared == 1).all())))
    results.append(_result("phase_range", bool(rows["phase_ns"].between(0, 399_999_999).all())))
    counts_ok = (rows["n_samples"] == 8_000_000_000 // rows["step_ns"] + 1).all()
    durations_ok = ((rows["last_ns"] - rows["first_ns"]) == 8_000_000_000).all() and (rows["first_ns"] == rows["phase_ns"]).all()
    results.append(_result("exact_sample_counts", bool(counts_ok)))
    results.append(_result("paired_8s_durations", bool(durations_ok)))

    keys_eval = sorted({c.split("__")[0] for c in rows.columns if c.endswith("__obs_error")})
    zero = rows[rows["sigma"] == 0.0]
    # A zero-noise observation error must be exactly 0; it may be missing only where the case failed.
    identity = all(((zero[f"{k}__obs_error"] == 0.0) | (zero[f"{k}__status"] != "ok")).all() for k in keys_eval)
    results.append(_result("zero_noise_identity", identity))
    results.append(_result("zero_noise_process_label", bool((zero["process"] == "none").all()
                                                             and (zero["nominal_weight"] == 3).all())))
    # The runner records a failure when either the observed or the clean status is not ok.
    status_cols = [c for c in rows.columns if c.endswith("__status") or c.endswith("__clean_status")]
    failure_rows = int((rows[status_cols] != "ok").any(axis=1).sum())
    results.append(_result("failures_recorded", failure_rows == len(failures),
                           {"rows_with_non_ok_status": failure_rows, "failure_records": len(failures)}))

    if traces is not None:
        passed, detail = _pairing_check(config, stage, rows, traces)
        results.append(_result("noise_pairing_across_rates_and_sigma", passed, detail))

    # Noise-free analytic relations (sigma = 0 rows).
    if stage in ("e1-position", "e3"):
        for key in ("hunav_min", "ref_min_sampled"):
            gap = zero[f"{key}__clean"] - zero[f"{key}__target"]
            results.append(_result(f"{key}_sampled_not_below_continuous_minimum",
                                   bool((gap >= -ANALYTIC_TOL_M).all()), {"min_gap_m": float(gap.min())}))
        linear = zero[zero["scenario_id"].isin(["P01", "P02", "P03", "D075", "D080", "D085"])]
        gap = (linear["ref_min_segment__clean"] - linear["ref_min_segment__target"]).abs()
        results.append(_result("ref_min_segment_exact_for_linear_relative_motion",
                               bool((gap <= ANALYTIC_TOL_M).all()), {"max_abs_gap_m": float(gap.max())}))
        both = zero[zero["hunav_min__clean"] > 0]
        diff = (both["hunav_min__clean"] - both["ref_min_sampled__clean"]).abs()
        results.append(_result("hunav_equals_reference_sampled_clearance_when_positive",
                               bool((diff <= ANALYTIC_TOL_M).all()), {"max_abs_diff_m": float(diff.max())}))
    if stage == "e1-position":
        straight = zero[zero["scenario_id"].isin(["P01", "P02", "P03"])]
        for key in ("snb_jerk", "ref_jerk"):
            value = straight[f"{key}__clean"].abs()
            results.append(_result(f"{key}_zero_for_constant_velocity", bool((value <= ROUNDOFF_JERK_MPS3).all()),
                                   {"max_abs_mps3": float(value.max())}))
        gap = zero["ref_ratio__clean"] - zero["ref_ratio__target"]
        results.append(_result("polyline_ratio_not_above_continuous_ratio", bool((gap <= ANALYTIC_TOL_M).all()),
                               {"max_gap": float(gap.max())}))
        straight_ratio = (straight["ref_ratio__clean"] - 1.0).abs()
        results.append(_result("straight_ratio_is_one", bool((straight_ratio <= ANALYTIC_TOL_M).all()),
                               {"max_abs_dev": float(straight_ratio.max())}))
        goal_same = (zero["snb_ratio__clean"] - zero["snb_ratio_goal__clean"]).abs()
        results.append(_result("clean_endpoint_goal_equals_explicit_clean_goal", bool((goal_same <= 1e-15).all()),
                               {"max_abs_diff": float(goal_same.max())}))
    if stage == "e1-velocity":
        diff = (zero["hunav_overacc__clean"] - zero["hunav_overacc__target"]).abs()
        scale = zero["hunav_overacc__target"].abs().clip(lower=1.0)
        results.append(_result("hunav_clean_equals_closed_form_legacy_prediction", bool((diff <= 1e-9 * scale).all()),
                               {"max_abs_diff": float(diff.max())}))
        results.append(_result("negative_speed_observations_counted",
                               "negative_speed_observations" in rows.columns,
                               {"total": int(rows.get("negative_speed_observations", pd.Series([0])).sum())}))
    if stage == "e3":
        analytic = rows.groupby("scenario_id")["analytic_category"].unique().apply(list).to_dict()
        results.append(_result("e3_analytic_categories",
                               analytic == {"D075": ["below"], "D080": ["boundary"], "D085": ["above"]}, analytic))
    return results
