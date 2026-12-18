"""Build evidence/e1g-run-2026-10-02.json from results/core-v2/e1g and scratch reruns.

  python scripts/build_e1g_evidence.py <scratch dir with first-run, rerun2, head-run> "<test summary>"
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "results" / "core-v2" / "e1g"
S = Path(sys.argv[1])
FIRST, RERUN = S / "first-run", S / "rerun2"
FILES = ["rows.csv.gz", "failures.csv.gz", "checks.json", "evaluations.csv", "success_summary.csv",
         "navtime_summary.csv", "motion_efficiency_summary.csv", "srpb_rate_invariance.csv", "failure_accounting.csv"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


manifest = json.loads((OUT / "manifest.json").read_text())
rerun_manifest = json.loads((RERUN / "manifest.json").read_text())
checks = json.loads((OUT / "checks.json").read_text())
s = pd.read_csv(OUT / "success_summary.csv")
n = pd.read_csv(OUT / "navtime_summary.csv")
m = pd.read_csv(OUT / "motion_efficiency_summary.csv")
inv = pd.read_csv(OUT / "srpb_rate_invariance.csv")
rows = pd.read_csv(OUT / "rows.csv.gz", low_memory=False)
fa = pd.read_csv(OUT / "failure_accounting.csv")

timing = ("started_at_utc", "finished_at_utc", "runtime_s", "workers", "command")
strip = lambda d: {k: v for k, v in d.items() if k not in timing}
determinism = {f: sha(OUT / f) == sha(RERUN / f) for f in FILES}
determinism["manifest_outside_timing_workers_command"] = strip(manifest) == strip(rerun_manifest)

# first full run vs final run: which outputs changed
first_vs_final = {f: ("identical" if sha(FIRST / f) == sha(OUT / f) else "differs") for f in FILES}
first_rows = pd.read_csv(FIRST / "rows.csv.gz", low_memory=False)
non_diag = [c for c in rows.columns if not c.endswith("__diagnostics")]
same_non_diag = bool(rows[non_diag].equals(first_rows[non_diag])) and list(rows.columns) == list(first_rows.columns)
diag_cols = [c for c in rows.columns if c.endswith("__diagnostics")]
changed_diag = {c: int((rows[c].fillna("") != first_rows[c].fillna("")).sum()) for c in diag_cols}
changed_diag = {c: v for c, v in changed_diag.items() if v}
bare_notes = int(sum(rows[c].dropna().str.contains(r"(^|\|)future_window_(exhausted|incomplete)").sum()
                     for c in diag_cols))


def cell(score, goal, sc, sigma, proc):
    g = s[(s.score == score) & (s.goal == goal) & (s.scenario_id == sc) & (s.sigma == sigma) & (s.process == proc)]
    return {f"{r:g} Hz": f"{int(k)}/100 [{lo:.3f}, {hi:.3f}]"
            for r, k, lo, hi in zip(g.rate_hz, g.n_success, g.cp95_lower, g.cp95_upper)}


def clean_counts(score, goal):
    z = s[(s.score == score) & (s.goal == goal) & (s.sigma == 0)]
    return {sc: ",".join(str(v) for v in g.sort_values("rate_hz").n_success) for sc, g in z.groupby("scenario_id")}


def nav(score, goal, sc, sigma=0.0, proc="none", col="clean_mean_s"):
    g = n[(n.score == score) & (n.goal == goal) & (n.scenario_id == sc) & (n.sigma == sigma) & (n.process == proc)]
    return {f"{r:g} Hz": (None if pd.isna(v) else round(float(v), 6)) for r, v in zip(g.rate_hz, g[col])}


zero_g0 = n[(n.sigma == 0) & (n.goal.isin(["g0", "dm2"])) & n.clean_minus_analytic_min_s.notna()]
flips = s[s.sigma > 0].groupby(["score", "goal"])[["flips_clean_success_to_non_success",
                                                     "flips_clean_non_success_to_success"]].sum()
srpb_g0 = s[(s.score == "srpb") & (s.goal == "g0")].groupby("sigma").n_success.agg(["min", "max"])
ig_g0_collisions = s[(s.score == "ig") & (s.goal == "g0")].outcome_counts.str.extract(
    r"PedestrianCollision=(\d+)")[0].dropna().astype(int).sum()
status_by_eval = {k: v for k, v in manifest["status_counts"].items()}

git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
evidence = {
    "schema_version": 1,
    "task": "E1-G: position observation error and logging rate for the goal (success) and time scores of CrowdNav, "
            "CrowdNav++, iGibson and SRPB (declared secondary extension of E1-P)",
    "recorded_at_utc": subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], capture_output=True, text=True).stdout.strip(),
    "protocol": "experiments/core-v2-e1g.yaml",
    "results_commit": "the commit that adds this file",
    "protocol_sha256": manifest["protocol_sha256"],
    "base_protocol_sha256": manifest["base_protocol_sha256"],
    "package_version": manifest["package_version"],
    "environment": manifest["environment"],
    "pre_freeze_check": "none: no E1-G evaluation was run before the protocol was frozen",
    "commands": {
        "run": "SNM_MAX_WORKERS=12 OMP_NUM_THREADS=1 taskset -c 0-11 .venv/bin/python scripts/run_e1g.py "
               "--output results/core-v2/e1g --workers 12",
        "determinism": "same command with --output <scratch>/rerun2 --workers 5, then byte comparison of every output "
                       "and of manifest.json outside timing, workers and command",
        "tests": "SNM_MAX_WORKERS=12 OMP_NUM_THREADS=1 taskset -c 0-11 .venv/bin/python -m pytest -q tests",
    },
    "tests": {"full_suite": sys.argv[2]},
    "design_used": {
        "motion": "core-v1 P01-P05, trials 0-99, rates 2.5/5/10/20/25/50/100 Hz, sigma 0/0.02/0.05/0.10 m per axis, "
                  "iid / exp tau 0.2 s / exp tau 1.0 s; 35000 unique (42000 nominal) cases paired with E1-P",
        "goals": "g0 = true final position p(phi + 8 s) (same at every rate); dm2/d0/dp2 = p_end + d along the true final "
                 "heading with d = tol - 0.02, tol, tol + 0.02",
        "tolerances_m": manifest["tolerances_m"], "offsets_m": manifest["offsets_m"],
        "tolerance_sources": {
            "crowdnav": "ReachGoal iff |commanded end - goal| < robot radius 0.30 (strict, holonomic); every step's end = next sample",
            "crowdnav_pp": "ReachGoal iff |robot - goal| < goal_radius = robot radius 0.30 (strict, holonomic); every sample",
            "igibson": "PointGoal iff |robot[k] - goal| < dist_tol 0.36 (strict), k = 1..N-1",
            "srpb": "violated iff hypot > 0.2 m (strict >) or |yaw diff| > 0.2 rad; last sample only"},
        "time_limits": {"crowdnav": "time_limit_s 25 (Timeout at >= 24 s; never)", "crowdnav_pp": "time_limit_s 50 (never)",
                        "igibson": "max_step = N - 1 (budget ends at the last sample, which is still goal-tested)",
                        "srpb": "none"},
        "scores": "cn (crowdnav.success_nav_time: success_rate, avg_nav_time_s), cnpp (crowdnav_pp.episode_outcome success, "
                  "crowdnav_pp.navigation_time recorded_time_s; registered strict replay), cnppns (declared non-strict "
                  "variant of cnpp), ig (igibson.success), srpb (srpb.goal_reached), srpbme (srpb.motion_efficiency, "
                  "goal-independent)",
        "evaluations_per_case": manifest["counts"]["score_goal_evaluations_per_case"],
    },
    "counts": manifest["counts"],
    "runtime_s": manifest["runtime_s"], "workers": manifest["workers"],
    "status_counts": status_by_eval,
    "failure_records": manifest["failure_records"],
    "failure_note": "non-ok statuses are expected domain outcomes, not defects: cnpp/cnppns pred_interval_zero at 2.5 Hz "
                    "(5000 cases per goal); cnpp future_window_exhausted whenever the robot is not inside the radius one "
                    "prediction horizon (1.0-1.2 s) before the end; cn episode_not_terminated and cnppns no_terminal_event "
                    "when the goal is never reached in the 8 s recording (time limits never fire). All count as non-success.",
    "checks": {c["check"]: c["pass"] for c in checks},
    "checks_detail": {c["check"]: c["detail"] for c in checks if c["detail"] is not None},
    "checks_passed": manifest["checks_passed"],
    "determinism_byte_identical": determinism,
    "regeneration_at_later_head": {
        "commit": "eff9b72 (includes concurrent adapter commits a510f65 and 2b0776e: HuNavSim derived-speed rounding, "
                  "CrowdNav++ 'recording' time limit +1 s, iGibson 'challenge' max_step, replay_step_s / velocity-window "
                  "switches with release defaults)",
        "workers": 9,
        "byte_identical_to_committed": {f: sha(OUT / f) == sha(S / "head-run" / f) for f in FILES},
        "why_unaffected": "E1-G passes integer time limits (CrowdNav 25, CrowdNav++ 50) and iGibson max_step 'recording', "
                          "uses no replay_step_s or velocity window, and the 1e-9 m/s speed rounding is in the HuNavSim "
                          "adapter only",
    },
    "first_run_vs_final": {
        "first_run_vs_final_outputs": first_vs_final,
        "rows_identical_outside_diagnostics_columns": same_non_diag,
        "diagnostics_values_changed_per_column": changed_diag,
        "bare_note_codes_remaining_in_rows": bare_notes,
    },
    "key_numbers": {
        "clean_success_counts_by_rate_2p5_to_100Hz": {f"{sc}_{g}": clean_counts(sc, g) for sc in
                                                       ["cn", "cnpp", "cnppns", "ig", "srpb"] for g in ["g0", "dm2", "d0", "dp2"]},
        "srpbme_seconds": {"n_ok": int(m.n_ok.sum()), "min": float(m.min_s.min()), "max": float(m.max_s.max()),
                           "max_abs_minus_8": float(m.max_abs_minus_8_s.max()),
                           "observed_differs_from_clean": int(m.n_differs_from_clean.sum())},
        "srpb_rate_invariance": {"trial_conditions": int(inv.n_trials.sum()),
                                 "outcome_differs_across_rates": int(inv.n_trials_outcome_differs_across_rates.sum())},
        "srpb_g0_success_range_by_sigma": {str(k): [int(v["min"]), int(v["max"])] for k, v in srpb_g0.iterrows()},
        "flips_paired_by_trial_sigma_gt_0": {f"{a}_{b}": [int(x), int(y)] for (a, b), (x, y) in flips.iterrows()},
        "flips_columns": ["clean success -> observed non-success", "clean non-success -> observed success"],
        "ig_g0_pedestrian_collisions": int(ig_g0_collisions),
        "cells_success_with_cp95": {
            "cn g0 P01 sigma 0.05 iid": cell("cn", "g0", "P01", 0.05, "iid"),
            "cn g0 P01 sigma 0.10 iid": cell("cn", "g0", "P01", 0.10, "iid"),
            "cn g0 P04 sigma 0.10 iid": cell("cn", "g0", "P04", 0.10, "iid"),
            "cnppns g0 P01 sigma 0.10 iid": cell("cnppns", "g0", "P01", 0.10, "iid"),
            "ig g0 P02 sigma 0.10 iid": cell("ig", "g0", "P02", 0.10, "iid"),
            "srpb g0 P01 sigma 0.10 iid": cell("srpb", "g0", "P01", 0.10, "iid"),
            "srpb dm2 P01 sigma 0.02 iid": cell("srpb", "dm2", "P01", 0.02, "iid"),
            "srpb dp2 P01 sigma 0.02 iid": cell("srpb", "dp2", "P01", 0.02, "iid"),
            "cn dm2 P01 sigma 0.02 iid": cell("cn", "dm2", "P01", 0.02, "iid"),
            "cn dp2 P01 sigma 0.02 iid": cell("cn", "dp2", "P01", 0.02, "iid"),
            "cn dp2 P04 sigma 0.02 iid": cell("cn", "dp2", "P04", 0.02, "iid"),
            "cn dp2 P04 sigma 0.02 exp_tau1": cell("cn", "dp2", "P04", 0.02, "exp_tau1"),
            "ig dm2 P01 sigma 0.02 iid": cell("ig", "dm2", "P01", 0.02, "iid"),
            "ig dp2 P01 sigma 0.10 iid": cell("ig", "dp2", "P01", 0.10, "iid"),
            "ig dp2 P04 sigma 0.02 iid": cell("ig", "dp2", "P04", 0.02, "iid"),
            "cnppns dp2 P04 sigma 0.02 iid": cell("cnppns", "dp2", "P04", 0.02, "iid"),
        },
        "navigation_time_clean_mean_s": {
            "analytic_arrival_g0_s": {"P01-P03": 7.75, "P05": 7.624647544616417, "P04": "phase-dependent, mean "
                                      + str(round(float(nav("cn", "g0", "P04", col="analytic_arrival_mean_s")["100 Hz"]), 6))},
            "cn g0 P01": nav("cn", "g0", "P01"), "cn g0 P05": nav("cn", "g0", "P05"), "cn g0 P04": nav("cn", "g0", "P04"),
            "cn g0 P04 clean minus analytic mean": nav("cn", "g0", "P04", col="clean_minus_analytic_mean_s"),
            "clean_minus_analytic_range_s_all_g0_dm2": [float(zero_g0.clean_minus_analytic_min_s.min()),
                                                        float(zero_g0.clean_minus_analytic_max_s.max())],
            "clean_minus_analytic_max_over_h": float(zero_g0.clean_minus_analytic_max_over_h.max()),
            "cn_equals_cnppns_clean_where_both_ok": "see checks: cnppns_equals_cnpp_where_cnpp_ok; cn and cnppns clean "
                                                     "g0/dm2 times identical at 5-100 Hz",
        },
        "navigation_time_bias_obs_minus_clean_mean_s": {
            "cn g0 P01 sigma 0.05 iid": nav("cn", "g0", "P01", 0.05, "iid", "bias_obs_minus_clean_mean_s"),
            "cn g0 P05 sigma 0.05 iid": nav("cn", "g0", "P05", 0.05, "iid", "bias_obs_minus_clean_mean_s"),
            "cn g0 P04 sigma 0.10 iid": nav("cn", "g0", "P04", 0.10, "iid", "bias_obs_minus_clean_mean_s"),
            "cn dm2 P04 sigma 0.10 iid": nav("cn", "dm2", "P04", 0.10, "iid", "bias_obs_minus_clean_mean_s"),
            "cn dm2 P01 sigma 0.10 exp_tau1": nav("cn", "dm2", "P01", 0.10, "exp_tau1", "bias_obs_minus_clean_mean_s"),
        },
    },
    "observations": [
        "Clean behaviour matches the declared expectations: g0 and dm2 succeed in every supported cell, dp2 never; d0 "
        "(boundary control) is decided by float rounding and differs by benchmark and scenario but not by rate.",
        "SRPB goal_reached (last sample only) is exactly rate-invariant (0 trial-conditions differ across the 7 rates); "
        "only tracking error changes it, in both directions at the offsets.",
        "CrowdNav, CrowdNav++ and iGibson test every sample, so success at dp2 (2 cm outside tolerance) rises with rate "
        "where the robot dwells near the goal (P04) and, for iGibson, also for the moving robot at sigma 0.10; for a "
        "moving robot at small sigma only the last sample matters and rate has little effect.",
        "With the goal at the true end (g0), CrowdNav success is lost through Collision, not the goal test: its projected "
        "clearance uses velocities differenced from noisy positions, and collisions grow with rate under iid error.",
        "The registered CrowdNav++ replay is unsupported whenever arrival is within one prediction horizon of the end "
        "(P01-P03, P05) and at 2.5 Hz; the declared non-strict variant matches it exactly wherever it is ok.",
        "Clean navigation time is the analytic arrival rounded up to the sampling grid (clean - analytic in [0, h] up to "
        "~1e-12 s; equal to h when the arrival falls exactly on a sample whose distance rounds to the tolerance).",
        "srpb.motion_efficiency is 8 s (to 8.9e-16 s) in every case: it is the recording duration and does not read the goal.",
    ],
    "outputs_sha256": manifest["outputs_sha256"],
}
(ROOT / "evidence" / "e1g-run-2026-10-02.json").write_text(json.dumps(evidence, indent=1, sort_keys=False,
                                                                      allow_nan=False, default=str) + "\n")
print(json.dumps({k: evidence[k] for k in ("checks_passed", "determinism_byte_identical", "first_run_vs_final")}, indent=1))
