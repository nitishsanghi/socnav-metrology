# Contributing

- Run `python -m pytest -q tests` and `python scripts/protocol_dry_run.py --output dry-run.json` before proposing a change.
- A new upstream revision, or any change in a port's behaviour, gets a **new
  profile identity** (`family.function@commit:contractN`). Never edit an
  existing contract's behaviour, fixtures or tolerances in place; keep them for
  reproduction of earlier results.
- Expected outputs come only from executing pinned upstream code with the
  development harness. The release code must never generate its own expected values.
- Declare tolerances (with an arithmetic rationale) in the profile record before
  running parity, and add at least one mutation that the fixtures must reject.
- Preserve legacy behaviour under its identity; add project definitions as
  separately named `ref.*` profiles.
- Experiment protocols are frozen before pilots; changes need a new protocol
  revision recorded before main runs.
- Report issues and proposals through the repository issue tracker:
  https://github.com/nitishsanghi/socnav-metrology/issues.
