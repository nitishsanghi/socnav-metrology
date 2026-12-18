#!/usr/bin/env python3
"""Validate protocol core-v1 against its schema and the frozen design values, and record dry-run counts."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from socnav_metrology import __version__  # noqa: E402
from socnav_metrology.experiments.protocol import dry_run, load_protocol, validate_protocol  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "experiments" / "core-v1.yaml")
    parser.add_argument("--schema", type=Path, default=ROOT / "experiments" / "core-v1.schema.json")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "proto-001-dry-run.json")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = load_protocol(config_path)
    errors = validate_protocol(config, root=ROOT, schema_path=args.schema)
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": "python scripts/protocol_dry_run.py",
        "protocol": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
        "protocol_sha256": sha256(config_path),
        "schema_sha256": sha256(args.schema),
        "package_version": __version__,
        "environment": {"python": platform.python_version(),
                        **{name: version(name) for name in ("numpy", "PyYAML", "jsonschema")}},
        "validation_errors": errors,
        "valid": not errors,
        "dry_run": dry_run(config),
        "declared": {"e1_position": [42000, 35000], "e1_velocity": [25200, 21000], "e3": [12600, 8400],
                     "core_totals": [79800, 64400]},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"valid": report["valid"], "errors": errors, "totals": report["dry_run"]["core_totals_main"]}))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
