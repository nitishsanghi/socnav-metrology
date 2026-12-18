"""Locked core-v1 analysis rules.

* Per scenario x evaluation summary x rate x sigma x process: bias (mean signed
  error), RMSE and the 5th/50th/95th signed-error percentiles (method "linear"),
  in absolute native units, with native clean/observed means alongside.
* 95% percentile-bootstrap intervals from 2000 resamples of trial IDs. Indices
  come from SeedSequence([20260925, 90, branch_code, scenario_code]) with shape
  (2000, 100) and are shared across rates, evaluations, sigma and processes
  within a scenario/branch.
* n_planned, n_ok and counts by status; any failure suppresses intervals.
* Observation error and sampling-reference error are summarized separately.
* E3: outcome counts over all 100 planned trials, flip proportions for the two
  non-boundary geometries with paired bootstrap intervals when every trial is
  valid, category frequencies for the boundary control, and threshold margins.
  Percentile-bootstrap intervals have zero width at 0 or 100 flips, so exact
  Clopper-Pearson 95% intervals are reported alongside (the locked bootstrap
  columns are unchanged).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from . import noise

QUANTILES = (0.05, 0.50, 0.95)
STAT_NAMES = ("bias", "rmse", "q05", "q50", "q95")
N_RESAMPLES = 2000
INTERVAL = (2.5, 97.5)


def statistics(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    q = np.quantile(values, QUANTILES, method="linear")
    return {"bias": float(np.mean(values)), "rmse": float(np.sqrt(np.mean(values**2))),
            "q05": float(q[0]), "q50": float(q[1]), "q95": float(q[2])}


def sorted_linear_quantiles(sorted_rows: np.ndarray, quantiles: Iterable[float]) -> list[np.ndarray]:
    """Row-wise ``np.quantile(..., method="linear")`` on rows that are already sorted.

    Mirrors NumPy's arithmetic exactly (virtual index (n-1)q, floor/next index
    with upper clipping, and NumPy's two-sided lerp), so results are bitwise
    identical to ``np.quantile`` for finite data while avoiding a partition
    per call.
    """

    n = sorted_rows.shape[1]
    results = []
    for q in quantiles:
        virtual = (n - 1) * float(q)
        previous = int(np.floor(virtual))
        if virtual >= n - 1:
            previous = following = n - 1
        else:
            following = previous + 1
        gamma = virtual - previous
        a = sorted_rows[:, previous]
        b = sorted_rows[:, following]
        diff = b - a
        results.append(b - diff * (1 - gamma) if gamma >= 0.5 else a + diff * gamma)
    return results


def bootstrap_intervals(values: np.ndarray, indices: np.ndarray) -> dict[str, tuple[float, float]]:
    """Percentile intervals for every statistic from resampled trial vectors."""

    resampled = np.asarray(values, dtype=np.float64)[indices]  # (2000, 100)
    stats = {
        "bias": resampled.mean(axis=1),
        "rmse": np.sqrt((resampled**2).mean(axis=1)),
    }
    if np.isfinite(resampled).all():
        q05, q50, q95 = sorted_linear_quantiles(np.sort(resampled, axis=1), QUANTILES)
    else:  # NumPy's NaN propagation rules apply
        q05, q50, q95 = np.quantile(resampled, QUANTILES, axis=1, method="linear")
    stats.update({"q05": q05, "q50": q50, "q95": q95})
    bounds = np.percentile(np.stack([stats[name] for name in STAT_NAMES]), INTERVAL, axis=1)
    return {name: (float(bounds[0, i]), float(bounds[1, i])) for i, name in enumerate(STAT_NAMES)}


def clopper_pearson(successes: int, trials: int, level: float = 0.95) -> tuple[float, float]:
    """Exact two-sided binomial interval for a proportion."""

    from scipy.stats import beta

    alpha = 1.0 - level
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return lower, upper


def _indices_for(branch_code: int, scenario_code: int, n_trials: int) -> np.ndarray:
    return noise.bootstrap_indices(branch_code, scenario_code, N_RESAMPLES, n_trials)


def evaluation_keys(rows: pd.DataFrame) -> list[str]:
    return sorted({c.split("__")[0] for c in rows.columns if c.endswith("__obs_error")})


def summarize_errors(rows: pd.DataFrame, *, branch_code: int, error_column: str, sigma_filter: str,
                     n_planned: int = 100) -> pd.DataFrame:
    """Summarize one error target (``obs_error`` for sigma > 0, ``sampling_error`` for sigma = 0)."""

    records: list[dict[str, Any]] = []
    subset = rows[rows["sigma"] > 0] if sigma_filter == "positive" else rows[rows["sigma"] == 0]
    keys = evaluation_keys(rows)
    for scenario_id, scenario_rows in subset.groupby("scenario_id", sort=True):
        scenario_code = int(scenario_rows["rng_scenario_code"].iloc[0])
        indices = _indices_for(branch_code, scenario_code, n_planned)
        groups = [(condition, group.sort_values("trial_id"))
                  for condition, group in scenario_rows.groupby(["rate_hz", "sigma", "process"], sort=True)]
        for key in keys:
            column = f"{key}__{error_column}"
            if error_column == "sampling_error" and scenario_rows[f"{key}__target"].isna().all():
                continue  # no compatible analytic target for this evaluation
            for (rate, sigma, process), group in groups:
                observed_status = group[f"{key}__status"]
                clean_status = group[f"{key}__clean_status"]
                status = observed_status if error_column == "obs_error" else clean_status
                counts = status.value_counts().to_dict()
                clean_counts = clean_status.value_counts().to_dict()
                # An observation error needs both the clean and the observed value.
                ok_mask = (status == "ok").to_numpy() & group[column].notna().to_numpy()
                if error_column == "obs_error":
                    ok_mask &= (clean_status == "ok").to_numpy()
                values = group[column].to_numpy(dtype=np.float64)
                record: dict[str, Any] = {
                    "scenario_id": scenario_id, "evaluation": key, "error_target":
                        "observation" if error_column == "obs_error" else "sampling_reference",
                    "rate_hz": rate, "sigma": sigma, "process": process, "n_planned": n_planned,
                    "n_rows": int(len(group)), "n_ok": int(ok_mask.sum()),
                    "status_counts": ";".join(f"{k}={v}" for k, v in sorted(counts.items())),
                    "clean_status_counts": ";".join(f"{k}={v}" for k, v in sorted(clean_counts.items())),
                    "clean_mean": float(group[f"{key}__clean"].mean()),
                    "observed_mean": float(group[f"{key}__observed"].mean()),
                    "target_mean": float(group[f"{key}__target"].mean()) if group[f"{key}__target"].notna().any() else None,
                }
                trial_ids = group["trial_id"].to_numpy()
                aligned = len(group) == n_planned and np.array_equal(trial_ids, np.arange(n_planned))
                if ok_mask.sum() == 0:
                    record["intervals"] = "suppressed: no valid trials"
                    records.append(record)
                    continue
                record.update(statistics(values[ok_mask]))
                if ok_mask.all() and aligned:
                    for name, (lo, hi) in bootstrap_intervals(values, indices).items():
                        record[f"{name}_lo"] = lo
                        record[f"{name}_hi"] = hi
                    record["intervals"] = "bootstrap_2000_trial_ids"
                else:
                    record["intervals"] = "suppressed: failures present (valid-trial descriptive statistics only)"
                records.append(record)
    return pd.DataFrame.from_records(records)


def summarize_model_checks(rows: pd.DataFrame, *, branch_code: int, value: str, prediction: str,
                           n_planned: int = 100) -> pd.DataFrame:
    """Mean of (observed second moment / predicted) per scenario x rate x sigma x process."""

    records = []
    subset = rows[rows["sigma"] > 0]
    for scenario_id, scenario_rows in subset.groupby("scenario_id", sort=True):
        indices = _indices_for(branch_code, int(scenario_rows["rng_scenario_code"].iloc[0]), n_planned)
        for (rate, sigma, process), group in scenario_rows.groupby(["rate_hz", "sigma", "process"], sort=True):
            group = group.sort_values("trial_id")
            ratio = (group[value] / group[prediction]).to_numpy(dtype=np.float64)
            resampled = ratio[indices].mean(axis=1)
            records.append({"scenario_id": scenario_id, "quantity": value, "rate_hz": rate, "sigma": sigma,
                            "process": process, "n": int(np.isfinite(ratio).sum()),
                            "prediction": float(group[prediction].iloc[0]),
                            "mean_observed": float(np.mean(group[value])),
                            "ratio_mean": float(np.mean(ratio)),
                            "ratio_lo": float(np.percentile(resampled, INTERVAL[0])),
                            "ratio_hi": float(np.percentile(resampled, INTERVAL[1]))})
    return pd.DataFrame.from_records(records)


def summarize_decisions(rows: pd.DataFrame, *, keys: Iterable[str], branch_code: int = 1, scenario_code: int = 201,
                        n_planned: int = 100) -> pd.DataFrame:
    indices = _indices_for(branch_code, scenario_code, n_planned)
    records = []
    for key in keys:
        for (scenario_id, rate, sigma, process), group in rows.groupby(["scenario_id", "rate_hz", "sigma", "process"],
                                                                        sort=True):
            group = group.sort_values("trial_id")
            outcomes = group[f"{key}__outcome"]
            categories = group[f"{key}__category"]
            margins = group[f"{key}__margin_m"].to_numpy(dtype=np.float64)
            analytic = group["analytic_category"].iloc[0]
            record: dict[str, Any] = {
                "scenario_id": scenario_id, "evaluation": key, "rate_hz": rate, "sigma": sigma, "process": process,
                "analytic_category": analytic, "n_planned": n_planned, "n_rows": int(len(group)),
                **{f"n_{name}": int((outcomes == name).sum()) for name in ("match", "opposite", "boundary", "failed")},
                **{f"n_category_{name}": int((categories == name).sum()) for name in ("below", "boundary", "above",
                                                                                      "failed")},
                "margin_mean_m": float(np.nanmean(margins)), "margin_min_m": float(np.nanmin(margins)),
                "margin_q05_m": float(np.nanquantile(margins, 0.05, method="linear")),
                "margin_q50_m": float(np.nanquantile(margins, 0.50, method="linear")),
                "margin_q95_m": float(np.nanquantile(margins, 0.95, method="linear")),
            }
            valid = bool((categories != "failed").all()) and len(group) == n_planned
            if analytic == "boundary":
                record["flip_proportion"] = None
                record["flip_interval"] = "not applicable: boundary control (category frequencies only)"
            else:
                flips = (outcomes == "opposite").to_numpy(dtype=np.float64)
                record["flip_proportion"] = float(flips.mean())
                exact_lo, exact_hi = clopper_pearson(int(flips.sum()), int(len(flips)))
                record["flip_exact_lo"] = exact_lo
                record["flip_exact_hi"] = exact_hi
                if valid:
                    resampled = flips[indices].mean(axis=1)
                    record["flip_lo"] = float(np.percentile(resampled, INTERVAL[0]))
                    record["flip_hi"] = float(np.percentile(resampled, INTERVAL[1]))
                    record["flip_interval"] = "bootstrap_2000_trial_ids"
                else:
                    record["flip_interval"] = "suppressed: failed outcomes present"
            record["outcomes_sum_to_planned"] = (record["n_match"] + record["n_opposite"] + record["n_boundary"]
                                                 + record["n_failed"] + int(outcomes.str.startswith("boundary_control").sum())
                                                 == n_planned)
            records.append(record)
    return pd.DataFrame.from_records(records)


def failure_accounting(rows: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Status counts per evaluation.

    Observed inputs are counted per unique case (and nominal weight). A clean
    input is one computation shared by every sigma/process condition of its
    scenario, trial and rate, so clean inputs are counted once each (from the
    sigma = 0 rows) rather than once per row that reuses them.
    """

    records = []
    clean_rows = rows[rows["sigma"] == 0]
    for key in evaluation_keys(rows):
        counts = rows.groupby(rows[f"{key}__status"])["nominal_weight"].agg(["count", "sum"])
        for status, row in counts.iterrows():
            records.append({"stage": stage, "evaluation": key, "input": "observed", "status": status,
                            "unique_cases": int(row["count"]), "nominal_cases": int(row["sum"])})
        clean_counts = clean_rows[f"{key}__clean_status"].value_counts()
        for status, count in sorted(clean_counts.items()):
            records.append({"stage": stage, "evaluation": key, "input": "clean", "status": status,
                            "unique_cases": int(count), "nominal_cases": int(count)})
    return pd.DataFrame.from_records(records)
