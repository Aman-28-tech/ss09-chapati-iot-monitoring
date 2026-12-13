"""IoT temperature monitoring and ML analysis package for the SS09 SLIM chapati machine."""

from __future__ import annotations

from chapati_monitor.cpu_limit import (
    CPU_ENV_VARS,
    MAX_CPU_CORES,
    cap_n_jobs,
    enforce_cpu_limit,
    limited_cpu_context,
)

# Enforce <= 2 CPU cores immediately upon package import before any numeric library loads.
enforce_cpu_limit(MAX_CPU_CORES)

__all__ = [
    "CPU_ENV_VARS",
    "MAX_CPU_CORES",
    "cap_n_jobs",
    "enforce_cpu_limit",
    "limited_cpu_context",
]
