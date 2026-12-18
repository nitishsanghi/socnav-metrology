from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    episode_id: str
    agent_id: str | None = None
    field: str | None = None
    sample_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class AgentTrack:
    agent_id: str
    role: str
    timestamps_ns: np.ndarray
    xy_m: np.ndarray
    yaw_rad: np.ndarray | None = None
    linear_vel_mps: np.ndarray | None = None
    velocity_xy_mps: np.ndarray | None = None
    radius_m: float | None = None
    goal_xy_m: np.ndarray | None = None
    goal_yaw_rad: float | None = None
    channel_provenance: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Episode:
    episode_id: str
    robot: AgentTrack
    humans: tuple[AgentTrack, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MetricResult:
    profile_id: str
    status: str
    native_kind: str
    native_shape: dict[str, Any] | list[Any] | None
    native_value: Any
    units: str
    named_summaries: dict[str, Any]
    diagnostics: tuple[Diagnostic, ...]
    signature: str
    manifest_ref: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "status": self.status,
            "native_kind": self.native_kind,
            "native_shape": self.native_shape,
            "native_value": self.native_value,
            "units": self.units,
            "named_summaries": self.named_summaries,
            "diagnostics": [item.to_dict() for item in self.diagnostics],
            "signature": self.signature,
            "manifest_ref": self.manifest_ref,
        }

