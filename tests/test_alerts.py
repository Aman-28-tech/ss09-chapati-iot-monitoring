"""Black-box acceptance tests for R3 rule-based temperature warnings and burning alerts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chapati_monitor.alerts import (
    ALERT_HISTORY_COLUMNS,
    build_alert_history,
    evaluate_row_alerts,
    evaluate_zone_reading,
    summarize_session_alerts,
)
from chapati_monitor.config import ZONE_LIMITS


def test_provisional_zone_limits_configuration():
    z1 = ZONE_LIMITS["zone1"]
    z2 = ZONE_LIMITS["zone2"]

    assert (z1.normal_min, z1.normal_max, z1.burning_threshold) == (39.5, 135.5, 173.0)
    assert (z2.normal_min, z2.normal_max, z2.burning_threshold) == (25.0, 56.5, 158.0)


@pytest.mark.parametrize(
    ("zone_key", "temp_c", "expected_severity", "expected_condition"),
    [
        # Zone 1: normal 39.5 - 135.5 C, burning >= 173.0 C
        ("zone1", 39.49, "Warning", "low"),
        ("zone1", 15.50, "Warning", "low"),
        ("zone1", 39.50, "Normal", "normal"),
        ("zone1", 100.00, "Normal", "normal"),
        ("zone1", 135.50, "Normal", "normal"),
        ("zone1", 135.51, "Warning", "high"),
        ("zone1", 172.99, "Warning", "high"),
        ("zone1", 173.00, "Burning Alert", "burning"),
        ("zone1", 190.25, "Burning Alert", "burning"),
        # Zone 2: normal 25.0 - 56.5 C, burning >= 158.0 C
        ("zone2", 24.99, "Warning", "low"),
        ("zone2", 25.00, "Normal", "normal"),
        ("zone2", 42.50, "Normal", "normal"),
        ("zone2", 56.50, "Normal", "normal"),
        ("zone2", 56.51, "Warning", "high"),
        ("zone2", 157.99, "Warning", "high"),
        ("zone2", 158.00, "Burning Alert", "burning"),
        ("zone2", 178.75, "Burning Alert", "burning"),
        # Missing / invalid readings
        ("zone1", None, "No Data", "missing"),
        ("zone1", float("nan"), "No Data", "missing"),
        ("zone2", np.nan, "No Data", "missing"),
        ("zone2", pd.NA, "No Data", "missing"),
        ("zone1", float("inf"), "No Data", "missing"),
        ("zone2", "bad_reading", "No Data", "missing"),
    ],
)
def test_evaluate_zone_reading_boundaries(
    zone_key: str,
    temp_c,
    expected_severity: str,
    expected_condition: str,
):
    res = evaluate_zone_reading(zone_key, temp_c)
    assert res["zone_key"] == zone_key
    assert res["severity"] == expected_severity
    assert res["condition"] == expected_condition
    if expected_condition == "missing":
        assert res["temperature_C"] is None
    else:
        assert res["temperature_C"] == pytest.approx(float(temp_c))


def test_evaluate_zone_reading_unknown_zone_raises():
    with pytest.raises(KeyError):
        evaluate_zone_reading("zone3", 80.0)


@pytest.mark.parametrize(
    ("row", "expected_status_flags", "expected_sensor_status", "expected_overall"),
    [
        (
            {"zone1_temp_C": 100.0, "zone2_temp_C": 40.0, "status_flags": None},
            "OK",
            "OK",
            "Normal",
        ),
        (
            {"zone1_temp_C": 100.0, "zone2_temp_C": 40.0, "status_flags": "  "},
            "OK",
            "OK",
            "Normal",
        ),
        (
            {"zone1_temp_C": 100.0, "zone2_temp_C": 40.0, "status_flags": np.nan},
            "OK",
            "OK",
            "Normal",
        ),
        (
            {"zone1_temp_C": 100.0, "zone2_temp_C": 40.0, "status_flags": "nan"},
            "OK",
            "OK",
            "Normal",
        ),
        (
            {"zone1_temp_C": None, "zone2_temp_C": None, "status_flags": ""},
            "OK",
            "OK",
            "No Data",
        ),
        (
            {"zone1_temp_C": 100.0, "zone2_temp_C": 40.0, "status_flags": "TC1_FAULT"},
            "TC1_FAULT",
            "Warning",
            "Warning",
        ),
        (
            {"zone1_temp_C": None, "zone2_temp_C": None, "status_flags": "PROBE_OPEN"},
            "PROBE_OPEN",
            "Warning",
            "Warning",
        ),
        (
            {"zone1_temp_C": 173.0, "zone2_temp_C": 40.0, "status_flags": "TC2_FAULT"},
            "TC2_FAULT",
            "Warning",
            "Burning Alert",
        ),
        (
            {"zone1_temp_C": 140.0, "zone2_temp_C": 158.0, "status_flags": "OK"},
            "OK",
            "OK",
            "Burning Alert",
        ),
    ],
)
def test_evaluate_row_alerts_precedence_and_status_flags(
    row: dict,
    expected_status_flags: str,
    expected_sensor_status: str,
    expected_overall: str,
):
    res = evaluate_row_alerts(row)
    assert res["status_flags"] == expected_status_flags
    assert res["sensor_status"] == expected_sensor_status
    assert res["overall_severity"] == expected_overall


def test_build_alert_history_schema_and_sensor_faults():
    empty_hist = build_alert_history(pd.DataFrame())
    assert list(empty_hist.columns) == ALERT_HISTORY_COLUMNS
    assert empty_hist.empty

    df = pd.DataFrame(
        [
            {
                "timestamp": "2026-12-12T10:00:00+05:30",
                "session_id": "s_test",
                "zone1_temp_C": 95.0,
                "zone2_temp_C": 40.0,
                "status_flags": "",
            },
            {
                "timestamp": "2026-12-12T10:00:05+05:30",
                "session_id": "s_test",
                "zone1_temp_C": 145.0,
                "zone2_temp_C": 158.0,
                "status_flags": "TC_DRIFT",
            },
        ]
    )
    hist = build_alert_history(df)
    assert list(hist.columns) == ALERT_HISTORY_COLUMNS
    assert len(hist) == 3

    assert hist.iloc[0]["zone_key"] == "zone1"
    assert hist.iloc[0]["severity"] == "Warning"
    assert hist.iloc[0]["condition"] == "high"

    assert hist.iloc[1]["zone_key"] == "zone2"
    assert hist.iloc[1]["severity"] == "Burning Alert"
    assert hist.iloc[1]["condition"] == "burning"

    assert hist.iloc[2]["zone"] == "Sensor Status"
    assert hist.iloc[2]["zone_key"] == "status_flags"
    assert pd.isna(hist.iloc[2]["temperature_C"])
    assert hist.iloc[2]["severity"] == "Warning"
    assert hist.iloc[2]["condition"] == "sensor_fault"
    assert hist.iloc[2]["message"] == "Sensor status flag reported: TC_DRIFT"


def test_summarize_session_alerts_window_and_session_04(real_session_df: pd.DataFrame):
    empty_summary = summarize_session_alerts(pd.DataFrame())
    assert empty_summary["total_readings"] == 0
    assert empty_summary["latest_overall_severity"] == "No Data"
    assert empty_summary["peak_severity"] == "No Data"

    full_summary = summarize_session_alerts(real_session_df)
    assert full_summary["total_readings"] == 165
    assert full_summary["zone1_warning_count"] == 137  # 1 low (15.5 C) + 136 high (> 135.5 C)
    assert full_summary["zone1_burning_count"] == 0
    assert full_summary["zone2_warning_count"] == 104
    assert full_summary["zone2_burning_count"] == 28
    assert full_summary["sensor_fault_count"] == 0
    assert full_summary["peak_severity"] == "Burning Alert"
    assert full_summary["total_alert_events"] == 137 + 104 + 28

    # Slicing with up_to_idx stops before Zone 2 burning excursion (starts at 20:57:25, index 94)
    first_burning_idx = int(
        real_session_df.index[real_session_df["zone2_temp_C"] >= 158.0][0]
    )
    assert first_burning_idx > 0
    pre_burn_summary = summarize_session_alerts(real_session_df, up_to_idx=first_burning_idx - 1)
    assert pre_burn_summary["total_readings"] == first_burning_idx
    assert pre_burn_summary["zone2_burning_count"] == 0
    assert pre_burn_summary["peak_severity"] != "Burning Alert"

    at_burn_summary = summarize_session_alerts(real_session_df, up_to_idx=first_burning_idx)
    assert at_burn_summary["zone2_burning_count"] == 1
    assert at_burn_summary["peak_severity"] == "Burning Alert"
    assert at_burn_summary["latest_overall_severity"] == "Burning Alert"

    # Clamping bounds check
    first_row_summary = summarize_session_alerts(real_session_df, up_to_idx=-5)
    assert first_row_summary["total_readings"] == 1
    oversized_summary = summarize_session_alerts(real_session_df, up_to_idx=9999)
    assert oversized_summary["total_readings"] == 165
