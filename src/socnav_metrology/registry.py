from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

import yaml


@dataclass(frozen=True)
class MetricProfile:
    profile_id: str
    family: str
    implementation: str
    conformance_status: str
    required_channels: tuple[str, ...]
    units: str
    native_kind: str
    source: dict[str, Any]
    tolerances: dict[str, Any]
    raw: dict[str, Any]


def _profile_documents() -> list[dict[str, Any]]:
    directory = resources.files("socnav_metrology").joinpath("profiles")
    documents: list[dict[str, Any]] = []
    for path in sorted(directory.iterdir(), key=lambda item: item.name):
        if path.name.endswith((".yaml", ".yml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"profile {path.name} is not a mapping")
            documents.append(data)
    return documents


@lru_cache(maxsize=1)
def list_profiles() -> tuple[MetricProfile, ...]:
    """Bundled immutable profile records, parsed once per process."""

    profiles = []
    for data in _profile_documents():
        profiles.append(
            MetricProfile(
                profile_id=data["id"],
                family=data["family"],
                implementation=data["implementation"],
                conformance_status=data["conformance_status"],
                required_channels=tuple(data["required_channels"]),
                units=data["native_output"]["units"],
                native_kind=data["native_output"]["kind"],
                source=dict(data["source"]),
                tolerances=dict(data["tolerances"]),
                raw=data,
            )
        )
    return tuple(profiles)


def get_profile(profile_id: str) -> MetricProfile:
    matches = [profile for profile in list_profiles() if profile.profile_id == profile_id]
    if not matches:
        raise KeyError(profile_id)
    if len(matches) != 1:
        raise RuntimeError(f"duplicate profile id: {profile_id}")
    return matches[0]

