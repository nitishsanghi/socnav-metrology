from __future__ import annotations

import importlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .adapters import AdapterOutput
from .models import Diagnostic, Episode, MetricResult
from .registry import MetricProfile, get_profile
from .report import build_signature
from .validation import Requirements, validate_for_profile


@dataclass(frozen=True)
class ObservationLabels:
    """Signature fields describing the observation model of the input."""

    sigma: str = "unknown"
    tau: str = "unknown"
    agent_cov: str = "unknown"
    resampling: str = "none"


def _empty_result(profile_id: str, status: str, diagnostics: Sequence[Diagnostic], *, units: str = "unknown",
                  native_kind: str = "none") -> MetricResult:
    return MetricResult(
        profile_id=profile_id,
        status=status,
        native_kind=native_kind,
        native_shape=None,
        native_value=None,
        units=units,
        named_summaries={},
        diagnostics=tuple(diagnostics),
        signature="",
        manifest_ref="manifest.json",
    )


def rate_label(timestamps_ns: np.ndarray) -> str:
    differences = np.diff(np.asarray(timestamps_ns, dtype=np.int64))
    if len(differences) == 0 or np.any(differences <= 0):
        return "unknown"
    if not np.all(differences == differences[0]):
        return "irregular"
    rate = 1e9 / int(differences[0])
    if float(rate).is_integer():
        return f"{int(rate)}Hz"
    return f"{rate:.12g}Hz"


def _contract(profile: MetricProfile) -> str:
    return profile.profile_id.rsplit(":", maxsplit=1)[-1]


def resolve_params(profile: MetricProfile, params: Mapping[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
    """Merge declared defaults and reject unknown names or values."""

    declared = dict(profile.raw.get("parameters", {}) or {})
    supplied = dict(params or {})
    errors = [f"unknown parameter {name!r}" for name in supplied if name not in declared]
    resolved: dict[str, Any] = {}
    for name, spec in declared.items():
        value = supplied.get(name, spec.get("default"))
        allowed = spec.get("allowed")
        if allowed is not None and value not in allowed:
            errors.append(f"parameter {name!r} must be one of {allowed}, got {value!r}")
        resolved[name] = value
    return resolved, errors


def _nonfinite_class(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return "+infinity" if value > 0 else "-infinity"


def finite_native(value: Any, episode_id: str, path: tuple[Any, ...] = (), *,
                  code: str = "nonfinite_native_element", label: str = "native element") -> tuple[Any, list[Diagnostic]]:
    """Replace non-finite floats with None, preserving shape and recording each position."""

    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        diagnostics: list[Diagnostic] = []
        for key, item in value.items():
            converted, found = finite_native(item, episode_id, (*path, str(key)), code=code, label=label)
            output[str(key)] = converted
            diagnostics.extend(found)
        return output, diagnostics
    if isinstance(value, (list, tuple)):
        output_list = []
        diagnostics = []
        for index, item in enumerate(value):
            converted, found = finite_native(item, episode_id, (*path, index), code=code, label=label)
            output_list.append(converted)
            diagnostics.extend(found)
        return output_list, diagnostics
    if isinstance(value, (bool, np.bool_)):
        return bool(value), []
    if isinstance(value, (int, np.integer)):
        return int(value), []
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isfinite(number):
            return number, []
        location = "/".join(str(item) for item in path) or "scalar"
        return None, [Diagnostic(code, f"{label} at {location} is {_nonfinite_class(number)}; emitted as null",
                                 episode_id, field=location)]
    if value is None:
        return None, []
    if isinstance(value, str):  # outcome labels in episode-level native records
        return value, []
    raise TypeError(f"unsupported native value type {type(value)!r}")


def _resolve_adapter(profile: MetricProfile):
    target = profile.raw.get("adapter")
    if not target:
        return None
    module_name, _, attribute = str(target).partition(":")
    return getattr(importlib.import_module(module_name), attribute)


@dataclass(frozen=True)
class _PreparedProfile:
    profile: MetricProfile
    requirements: Requirements
    requirements_key: str
    adapter: Any


@lru_cache(maxsize=None)
def _prepared(profile_id: str) -> _PreparedProfile:
    """Profile record, parsed requirements and adapter, resolved once per process."""

    profile = get_profile(profile_id)
    requirements_key = json.dumps(profile.raw.get("requirements", {}), sort_keys=True, default=str)
    return _PreparedProfile(profile, Requirements.from_record(profile.raw), requirements_key, _resolve_adapter(profile))


_PACKAGE_DIR = Path(__file__).resolve().parent
_METRICS_DIR = _PACKAGE_DIR / "metrics"
_RELEASE_ONLY_METRIC_MODULES = {"reference.py", "__init__.py"}


def _exception_origin(exc: BaseException) -> str:
    """``upstream`` when the innermost package frame is a port of upstream code, else ``release``.

    Ports reproduce upstream failures on purpose (for example ``min([])``);
    anything raised by adapters, validation or project reference code is a
    release defect and must not be reported as upstream behaviour.
    """

    innermost: Path | None = None
    tb = exc.__traceback__
    while tb is not None:
        filename = Path(tb.tb_frame.f_code.co_filename).resolve()
        if _PACKAGE_DIR in filename.parents:
            innermost = filename
        tb = tb.tb_next
    if innermost is not None and innermost.parent == _METRICS_DIR and innermost.name not in _RELEASE_ONLY_METRIC_MODULES:
        return "upstream"
    return "release"


def _exception_status(exc: BaseException, episode_id: str) -> tuple[str, Diagnostic]:
    if _exception_origin(exc) == "upstream":
        return "upstream_error", Diagnostic("metric_exception",
                                            f"metric computation raised {type(exc).__name__}: {exc}", episode_id)
    return "internal_error", Diagnostic("release_exception",
                                        f"release code raised {type(exc).__name__}: {exc} (please report)", episode_id)


def compute(
    episode: Episode,
    profile_id: str,
    *,
    params: Mapping[str, Any] | None = None,
    observation: ObservationLabels | None = None,
) -> MetricResult:
    observation = observation or ObservationLabels()
    try:
        profile = get_profile(profile_id)
    except KeyError:
        return _empty_result(profile_id, "unsupported", [Diagnostic(
            "unknown_profile", "profile is not bundled in this release", episode.episode_id)])

    adapter = _resolve_adapter(profile)
    if adapter is None or profile.conformance_status == "unavailable":
        return _empty_result(profile_id, "unsupported", [Diagnostic(
            "implementation_not_available",
            str(profile.raw.get("unavailable_reason", "profile record exists without an executable implementation")),
            episode.episode_id)], units=profile.units, native_kind=profile.native_kind)

    resolved, errors = resolve_params(profile, params)
    if errors:
        return _empty_result(profile_id, "invalid_input", [Diagnostic("invalid_parameter", message, episode.episode_id)
                                                           for message in errors],
                             units=profile.units, native_kind=profile.native_kind)

    status, diagnostics = validate_for_profile(episode, Requirements.from_record(profile.raw), resolved)
    if status is not None:
        return _empty_result(profile_id, status, diagnostics, units=profile.units, native_kind=profile.native_kind)

    try:
        output: AdapterOutput = adapter(episode, resolved)
    except Exception as exc:  # structured failure at the public boundary
        failure_status, diagnostic = _exception_status(exc, episode.episode_id)
        return _empty_result(profile_id, failure_status, [diagnostic],
                             units=profile.units, native_kind=profile.native_kind)

    native, nonfinite = finite_native(output.native, episode.episode_id)
    summaries, summary_nonfinite = finite_native(output.summaries, episode.episode_id,
                                                 code="nonfinite_summary", label="named summary")
    status = output.status
    all_diagnostics = [*output.diagnostics, *nonfinite, *summary_nonfinite]
    if status == "ok" and (nonfinite or summary_nonfinite):  # a non-finite named summary is not "ok" either
        status = "nonfinite_output"

    signature = ""
    if status in {"ok", "nonfinite_output", "undefined"}:
        signature = build_signature(
            profile=profile_id,
            contract=_contract(profile),
            rate=rate_label(episode.robot.timestamps_ns),
            channel=output.channel,
            sigma=observation.sigma,
            tau=observation.tau,
            agent_cov=observation.agent_cov,
            aggregation=output.aggregation,
            rounding=str(profile.raw.get("native_output", {}).get("rounding", "none")),
            resampling=observation.resampling,
            timestamps_ns=episode.robot.timestamps_ns,
            params=resolved,
            library_version=__version__,
        )
    return MetricResult(
        profile_id=profile_id,
        status=status,
        native_kind=output.native_kind,
        native_shape=output.native_shape,
        native_value=native if status not in {"upstream_error", "internal_error"} else None,
        units=profile.units,
        named_summaries=summaries,
        diagnostics=tuple(all_diagnostics),
        signature=signature,
        manifest_ref="manifest.json",
    )


def compute_fast_native(
    episode: Episode, profile_id: str, params: Mapping[str, Any] | None = None, *,
    validation_cache: dict[tuple[str, str], tuple[str | None, list[Diagnostic]]] | None = None,
) -> tuple[str, AdapterOutput | None, tuple[Diagnostic, ...]]:
    """Validated native computation without JSON conversion (experiment inner loop).

    Returns (status, adapter output or None, diagnostics). Status is the
    validation failure, the adapter's own status, ``upstream_error`` when a
    port reproduces an upstream exception, or ``internal_error`` for a release
    defect. Non-finite handling is left to the caller. ``validation_cache`` (a
    fresh dict per episode) reuses validation across profiles with identical
    requirements and goal policy.
    """

    prepared = _prepared(profile_id)
    profile = prepared.profile
    if prepared.adapter is None or profile.conformance_status == "unavailable":
        return "unsupported", None, (Diagnostic(
            "implementation_not_available",
            str(profile.raw.get("unavailable_reason", "profile record exists without an executable implementation")),
            episode.episode_id),)
    resolved, errors = resolve_params(profile, params)
    if errors:
        return "invalid_input", None, tuple(Diagnostic("invalid_parameter", m, episode.episode_id) for m in errors)
    cache_key = (prepared.requirements_key, str(resolved.get("goal_policy", "")))
    if validation_cache is not None and cache_key in validation_cache:
        status, diagnostics = validation_cache[cache_key]
    else:
        status, diagnostics = validate_for_profile(episode, prepared.requirements, resolved)
        if validation_cache is not None:
            validation_cache[cache_key] = (status, diagnostics)
    if status is not None:
        return status, None, tuple(diagnostics)
    try:
        output = prepared.adapter(episode, resolved)
    except Exception as exc:  # recorded as a failure, never dropped
        failure_status, diagnostic = _exception_status(exc, episode.episode_id)
        return failure_status, None, (diagnostic,)
    return output.status, output, tuple(output.diagnostics)


@dataclass(frozen=True)
class AuditReport:
    results: tuple[MetricResult, ...]
    compatibility: tuple[dict[str, Any], ...]
    comparisons: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [result.to_dict() for result in self.results],
            "compatibility": list(self.compatibility),
            "comparisons": list(self.comparisons),
        }


SEMANTIC_FIELDS = ("quantity", "input_channel", "units", "aggregation", "time_source")


def audit(episode: Episode, profile_ids: Sequence[str],
          params: Mapping[str, Mapping[str, Any]] | None = None) -> AuditReport:
    """Compute profiles and report which ones are interchangeable quantities."""

    params = dict(params or {})
    results = tuple(compute(episode, profile_id, params=params.get(profile_id)) for profile_id in profile_ids)
    compatibility = []
    semantics: dict[str, dict[str, Any]] = {}
    for result in results:
        try:
            profile = get_profile(result.profile_id)
        except KeyError:
            compatibility.append({"profile_id": result.profile_id, "known": False, "status": result.status})
            continue
        semantic = dict(profile.raw.get("semantics", {}))
        resolved, _ = resolve_params(profile, params.get(result.profile_id))
        semantics[result.profile_id] = {"family": profile.family, "status": result.status, "params": resolved,
                                        **{k: semantic.get(k) for k in SEMANTIC_FIELDS}}
        compatibility.append({
            "profile_id": result.profile_id,
            "known": True,
            "family": profile.family,
            "conformance_status": profile.conformance_status,
            "status": result.status,
            "missing_or_invalid": sorted({d.code for d in result.diagnostics if result.status == "invalid_input"}),
            **{k: semantic.get(k) for k in SEMANTIC_FIELDS},
        })
    comparisons = []
    ids = list(semantics)
    for index, first in enumerate(ids):
        for second in ids[index + 1:]:
            if semantics[first]["family"] != semantics[second]["family"]:
                continue
            differing = [k for k in SEMANTIC_FIELDS if semantics[first][k] != semantics[second][k]]
            # Parameters that select a different quantity (for example mode=centre
            # vs clearance) make otherwise identical records non-interchangeable.
            if semantics[first]["params"] != semantics[second]["params"]:
                differing.append("params")
            both_ok = semantics[first]["status"] == "ok" and semantics[second]["status"] == "ok"
            comparisons.append({
                "family": semantics[first]["family"],
                "profiles": [first, second],
                "interchangeable": (not differing) and both_ok,
                "differing_fields": differing,
                "statuses": [semantics[first]["status"], semantics[second]["status"]],
            })
    return AuditReport(results, tuple(compatibility), tuple(comparisons))
