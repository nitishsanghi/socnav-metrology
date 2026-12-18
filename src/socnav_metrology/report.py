from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

from .models import MetricResult


SIGNATURE_SCHEMA = "snm-signature-v1"
SIGNATURE_FIELDS = (
    "profile",
    "contract",
    "rate",
    "channel",
    "sigma",
    "tau",
    "agent_cov",
    "aggregation",
    "rounding",
    "resampling",
    "time_grid_sha256",
    "params_sha256",
    "lib",
)


def canonical_json_bytes(value: Any) -> bytes:
    safe = json_safe(value)
    return json.dumps(
        safe,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_time_grid(timestamps_ns: np.ndarray) -> str:
    values = np.asarray(timestamps_ns, dtype="<i8")
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def build_signature(
    *,
    profile: str,
    contract: str,
    rate: str,
    channel: str,
    sigma: str,
    tau: str,
    agent_cov: str,
    aggregation: str,
    rounding: str,
    resampling: str,
    timestamps_ns: np.ndarray,
    params: Mapping[str, Any],
    library_version: str,
) -> str:
    values = {
        "profile": profile,
        "contract": contract,
        "rate": rate,
        "channel": channel,
        "sigma": sigma,
        "tau": tau,
        "agent_cov": agent_cov,
        "aggregation": aggregation,
        "rounding": rounding,
        "resampling": resampling,
        "time_grid_sha256": sha256_time_grid(timestamps_ns),
        "params_sha256": sha256_json(dict(params)),
        "lib": library_version,
    }
    serialized = [SIGNATURE_SCHEMA]
    for key in SIGNATURE_FIELDS:
        serialized.append(f"{key}={quote(str(values[key]), safe='-._~')}")
    return "|".join(serialized)


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"non-finite value requires an explicit diagnostic: {result!r}")
        return result
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [json_safe(item) for item in value]
    raise TypeError(f"value is not JSON serializable under the result contract: {type(value)!r}")


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = json_safe(value)
    path.write_text(
        json.dumps(safe, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_result_bundle(
    output_dir: str | Path,
    results: Sequence[MetricResult],
    manifest: Mapping[str, Any],
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"
    manifest_path = output_dir / "manifest.json"
    write_json(results_path, {"schema_version": 1, "results": [r.to_dict() for r in results]})
    write_json(manifest_path, dict(manifest))
    return results_path, manifest_path

