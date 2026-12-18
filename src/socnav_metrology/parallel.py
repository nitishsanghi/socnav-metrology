"""Worker-count policy shared by the experiment runner and the scripts.

Outputs never depend on the worker count (rows are gathered in task order), so
the cap only bounds resource use. The default cap is 12 processes and can be
changed with the ``SNM_MAX_WORKERS`` environment variable; the CPU affinity
mask (for example ``taskset``) is respected.
"""

from __future__ import annotations

import os

DEFAULT_MAX_WORKERS = 12
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def max_workers() -> int:
    raw = os.environ.get("SNM_MAX_WORKERS")
    if raw is None:
        return DEFAULT_MAX_WORKERS
    value = int(raw)
    if value < 1:
        raise ValueError(f"SNM_MAX_WORKERS must be >= 1, got {value}")
    return value


def resolve_workers(n_tasks: int, requested: int | None = None) -> int:
    """Effective worker count: an explicit request (>= 1) or the capped default."""

    if requested is not None:
        if requested < 1:
            raise ValueError(f"workers must be >= 1, got {requested}")
        return max(1, min(requested, max(1, n_tasks)))
    return max(1, min(max(1, n_tasks), available_cpus(), max_workers()))


def single_thread_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for subprocesses with one BLAS/OpenMP thread per process."""

    result = dict(os.environ if env is None else env)
    for name in THREAD_ENV:
        result.setdefault(name, "1")
    return result
