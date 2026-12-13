"""Black-box acceptance tests for CSV ingestion, report context, and <= 2 CPU core enforcement."""

from __future__ import annotations

import io
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_info

from chapati_monitor.config import MACHINE_SPECS, QUALITY_CLASSES, TRAINING_DIR
from chapati_monitor.cpu_limit import (
    CPU_ENV_VARS,
    MAX_CPU_CORES,
    cap_n_jobs,
    enforce_cpu_limit,
    limited_cpu_context,
)
from chapati_monitor.data_loader import (
    compute_session_statistics,
    list_available_sessions,
    load_report_context,
    load_session_csv,
)
from chapati_monitor.ml_pipeline import RF_FEATURES, train_and_evaluate_isolation_forest


def test_cpu_env_vars_and_enforce_cpu_limit():
    assert MAX_CPU_CORES == 2
    assert len(CPU_ENV_VARS) == 6
    for var in CPU_ENV_VARS:
        assert os.environ.get(var) == "2"

    applied_one = enforce_cpu_limit(1)
    try:
        assert all(os.environ[var] == "1" for var in CPU_ENV_VARS)
        assert applied_one == {var: "1" for var in CPU_ENV_VARS}
    finally:
        applied_two = enforce_cpu_limit(2)

    assert all(os.environ[var] == "2" for var in CPU_ENV_VARS)
    assert applied_two == {var: "2" for var in CPU_ENV_VARS}

    for invalid in (0, -1, 3, 6):
        with pytest.raises(ValueError):
            enforce_cpu_limit(invalid)


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (None, 2),
        (-1, 2),
        (0, 2),
        (1, 1),
        (2, 2),
        (4, 2),
        (8, 2),
    ],
)
def test_cap_n_jobs_always_bounded(requested: int | None, expected: int):
    capped = cap_n_jobs(requested, max_cores=2)
    assert capped in {1, 2}
    assert capped == expected
    assert cap_n_jobs(requested, max_cores=1) == 1


def test_limited_cpu_context_threadpool_and_training(tmp_path: Path):
    with limited_cpu_context(2):
        for var in CPU_ENV_VARS:
            assert os.environ.get(var) == "2"

        pools = threadpool_info()
        for pool in pools:
            assert pool.get("num_threads", 0) <= 2

        backend, n_jobs = joblib.parallel.get_active_backend()
        assert backend.__class__.__name__.lower().startswith("threading")
        assert n_jobs <= 2

    # Verify actual ML fit inside limited_cpu_context completes cleanly without raising core limits.
    normal_df = load_session_csv(TRAINING_DIR / "normal_calibration_sessions.csv").head(120)
    eval_df = load_session_csv(TRAINING_DIR / "anomaly_eval_sessions.csv")
    eval_subset = pd.concat(
        [
            eval_df[eval_df["is_anomaly"] == 0].head(60),
            eval_df[eval_df["is_anomaly"] == 1].head(60),
        ],
        ignore_index=True,
    )
    metrics = train_and_evaluate_isolation_forest(
        normal_df,
        eval_subset,
        model_out_path=tmp_path / "if_check.joblib",
        max_cores=2,
    )
    assert metrics["n_train_rows"] == 120
    assert (tmp_path / "if_check.joblib").exists()
    for var in CPU_ENV_VARS:
        assert os.environ.get(var) == "2"


def test_session_04_ingestion_and_statistics(real_session_df: pd.DataFrame):
    assert len(real_session_df) == 165
    assert (real_session_df["session_id"] == "session_04").all()
    assert (real_session_df["status_flags"] == "OK").all()

    # zone3_temp_C is completely unrecorded in session_04 (1).csv and handled cleanly as float64 NaN
    assert real_session_df["zone3_temp_C"].dtype == np.float64
    assert real_session_df["zone3_temp_C"].isna().all()
    assert real_session_df["zone3_rate_C_per_min"].isna().all()

    assert real_session_df["zone1_temp_C"].min() == pytest.approx(15.50)
    assert real_session_df["zone1_temp_C"].max() == pytest.approx(153.25)
    assert real_session_df["zone2_temp_C"].min() == pytest.approx(25.00)
    assert real_session_df["zone2_temp_C"].max() == pytest.approx(178.75)

    assert real_session_df["elapsed_s"].iloc[0] == pytest.approx(0.0)
    assert real_session_df["elapsed_s"].iloc[-1] == pytest.approx(840.0)
    assert real_session_df["zone1_rate_C_per_min"].iloc[0] == pytest.approx(0.0)
    assert real_session_df["zone2_rate_C_per_min"].iloc[0] == pytest.approx(0.0)

    stats = compute_session_statistics(real_session_df)
    assert stats["row_count"] == 165
    assert stats["session_id"] == "session_04"
    assert stats["duration_s"] == pytest.approx(840.0)
    assert stats["median_dt_s"] == pytest.approx(5.0)

    assert stats["zone1_temp_C"]["available"] is True
    assert stats["zone1_temp_C"]["count"] == 165
    assert stats["zone1_temp_C"]["min"] == pytest.approx(15.50)
    assert stats["zone1_temp_C"]["max"] == pytest.approx(153.25)
    assert stats["zone1_temp_C"]["mean"] == pytest.approx(139.45, abs=0.05)

    assert stats["zone2_temp_C"]["available"] is True
    assert stats["zone2_temp_C"]["count"] == 165
    assert stats["zone2_temp_C"]["min"] == pytest.approx(25.00)
    assert stats["zone2_temp_C"]["max"] == pytest.approx(178.75)
    assert stats["zone2_temp_C"]["mean"] == pytest.approx(93.8424, abs=0.05)

    assert stats["zone3_temp_C"] == {
        "available": False,
        "count": 0,
        "min": None,
        "max": None,
        "mean": None,
        "std": None,
    }


def test_grouped_rate_of_change_and_status_flag_normalization():
    csv_text = (
        "timestamp,session_id,zone1_temp_C,zone2_temp_C,status_flags\n"
        "2026-12-12T10:00:00+05:30,sess_a,80.0,40.0,\n"
        "2026-12-12T10:00:10+05:30,sess_a,85.0,41.0,nan\n"
        "2026-12-12T10:00:10+05:30,sess_a,86.0,41.5,None\n"
        "2026-12-12T10:00:20+05:30,sess_b,100.0,30.0, TC1_OPEN \n"
        "2026-12-12T10:00:35+05:30,sess_b,103.0,,OK\n"
    )
    df = load_session_csv(io.StringIO(csv_text))
    assert len(df) == 5
    assert df["zone3_temp_C"].isna().all()
    assert df["status_flags"].tolist() == ["OK", "OK", "OK", "TC1_OPEN", "OK"]

    # First row of each session resets elapsed_s and rate to 0.0
    sess_a = df[df["session_id"] == "sess_a"].reset_index(drop=True)
    sess_b = df[df["session_id"] == "sess_b"].reset_index(drop=True)

    assert sess_a["elapsed_s"].tolist() == pytest.approx([0.0, 10.0, 10.0])
    assert sess_a["zone1_rate_C_per_min"].iloc[0] == pytest.approx(0.0)
    # +5 C in 10 s = +30 C/min
    assert sess_a["zone1_rate_C_per_min"].iloc[1] == pytest.approx(30.0)
    # Duplicate timestamp (dt_s == 0) guarded to 0.0
    assert sess_a["zone1_rate_C_per_min"].iloc[2] == pytest.approx(0.0)

    # sess_b must NOT compute rate against sess_a's last row
    assert sess_b["elapsed_s"].iloc[0] == pytest.approx(0.0)
    assert sess_b["zone1_rate_C_per_min"].iloc[0] == pytest.approx(0.0)
    assert sess_b["zone2_rate_C_per_min"].iloc[0] == pytest.approx(0.0)
    # +3 C in 15 s = +12 C/min; missing zone2 temp yields NaN rate
    assert sess_b["zone1_rate_C_per_min"].iloc[1] == pytest.approx(12.0)
    assert np.isnan(sess_b["zone2_rate_C_per_min"].iloc[1])


def test_missing_optional_columns_and_invalid_csv_errors():
    minimal_csv = (
        "timestamp,zone1_temp_C,zone2_temp_C\n"
        "2026-12-12T10:00:00+05:30,90.0,42.0\n"
    )
    df = load_session_csv(io.StringIO(minimal_csv), fallback_session_id="custom_upload")
    assert df["session_id"].tolist() == ["custom_upload"]
    assert df["status_flags"].tolist() == ["OK"]
    assert np.isnan(df["zone3_temp_C"].iloc[0])

    bad_payloads = [
        "",
        "timestamp,zone1_temp_C,zone2_temp_C\n",
        "timestamp,zone1_temp_C\n2026-12-12T10:00:00+05:30,90.0\n",
        "timestamp,zone1_temp_C,zone2_temp_C\nnot-a-timestamp,90.0,42.0\n",
    ]
    for payload in bad_payloads:
        with pytest.raises(ValueError):
            load_session_csv(io.StringIO(payload))


def test_load_report_context_and_fallback(tmp_path: Path):
    ctx = load_report_context()
    assert ctx["source_loaded"] is True
    assert "SS09 SLIM" in ctx["machine_model"]
    assert ctx["rated_capacity_chapatis_per_hr"] == 1000
    assert ctx["observed_capacity_chapatis_per_hr"] == 800
    assert "227" in ctx["observed_supply_voltage_range_V"]
    assert "243" in ctx["observed_supply_voltage_range_V"]
    assert "MAX6675" in ctx["adc_converter"]
    assert "ESP32" in ctx["controller"]
    assert ctx["thermocouple_type"] == "Type-K"
    assert ctx["prototype_core_cost_inr"] == 3035

    missing_ctx = load_report_context(tmp_path / "missing_report.docx")
    assert missing_ctx["source_loaded"] is False
    assert missing_ctx["machine_model"] == MACHINE_SPECS["machine_model"]


def test_session_catalog_and_training_dataset_schema():
    catalog = list_available_sessions()
    assert len(catalog) == 8
    assert catalog[0].key == "session_04"
    assert catalog[0].is_primary_field_log is True
    assert catalog[0].path.exists()

    keys = [entry.key for entry in catalog]
    for expected_key in (
        "session_01",
        "session_02",
        "session_03",
        "session_04",
        "session_05",
        "session_06",
        "session_07",
        "session_08",
    ):
        assert expected_key in keys

    quality_df = pd.read_csv(TRAINING_DIR / "quality_operating_logs.csv")
    for feat in RF_FEATURES:
        assert feat in quality_df.columns
        assert quality_df[feat].notna().all()
    assert set(QUALITY_CLASSES).issubset(set(quality_df["quality_class"].unique()))
