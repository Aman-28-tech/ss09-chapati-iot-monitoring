"""Shared pytest configuration enforcing the <= 2 CPU core limit before scientific imports."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chapati_monitor.cpu_limit import MAX_CPU_CORES, enforce_cpu_limit  # noqa: E402

# Enforce <= 2 CPU cores prior to importing numpy, pandas, scikit-learn, or streamlit.
enforce_cpu_limit(MAX_CPU_CORES)

import pytest  # noqa: E402

from chapati_monitor.config import REAL_SESSION_PATH  # noqa: E402
from chapati_monitor.data_loader import load_session_csv  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def real_session_path() -> Path:
    return REAL_SESSION_PATH


@pytest.fixture(scope="session")
def real_session_df():
    return load_session_csv(REAL_SESSION_PATH)
