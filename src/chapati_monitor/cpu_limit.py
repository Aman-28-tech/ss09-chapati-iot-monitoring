"""Strict CPU core limit guards for macOS training and inference."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator

MAX_CPU_CORES: int = 2

CPU_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)


def _validate_max_cores(max_cores: int) -> int:
    cores = int(max_cores)
    if cores < 1 or cores > MAX_CPU_CORES:
        raise ValueError(
            f"max_cores must be between 1 and {MAX_CPU_CORES}, got {max_cores!r}."
        )
    return cores


def enforce_cpu_limit(max_cores: int = MAX_CPU_CORES) -> dict[str, str]:
    """Unconditionally enforce thread-pool environment caps at or below max_cores."""
    cores = _validate_max_cores(max_cores)
    value = str(cores)
    applied: dict[str, str] = {}
    for var in CPU_ENV_VARS:
        os.environ[var] = value
        applied[var] = value
    return applied


def cap_n_jobs(n_jobs: int | None, max_cores: int = MAX_CPU_CORES) -> int:
    """Clamp requested parallelism to {1, 2}."""
    cores = _validate_max_cores(max_cores)
    if n_jobs is None or int(n_jobs) <= 0 or int(n_jobs) > cores:
        return cores
    return int(n_jobs)


@contextlib.contextmanager
def limited_cpu_context(max_cores: int = MAX_CPU_CORES) -> Iterator[None]:
    """Run BLAS/OpenMP and joblib workloads strictly within max_cores threads."""
    cores = _validate_max_cores(max_cores)
    enforce_cpu_limit(cores)

    import joblib
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=cores):
        with joblib.parallel_backend("threading", n_jobs=cores):
            yield
