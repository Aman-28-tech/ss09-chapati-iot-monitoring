"""Rule-based temperature warning and burning alert evaluation (monitoring-only)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from chapati_monitor.config import ZONE_LIMITS

SEVERITY_RANK: dict[str, int] = {
    "No Data": 0,
    "Normal": 1,
    "Warning": 2,
    "Burning Alert": 3,
}

ALERT_HISTORY_COLUMNS: list[str] = [
    "timestamp",
    "session_id",
    "zone",
    "zone_key",
    "temperature_C",
    "severity",
    "condition",
    "message",
]


def _normalize_status_flags(value: Any) -> str:
    if value is None or pd.isna(value):
        return "OK"
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return "OK"
    return text


def _highest_severity(severities: list[str]) -> str:
    best = "No Data"
    best_rank = -1
    for sev in severities:
        rank = SEVERITY_RANK.get(sev, 0)
        if rank > best_rank:
            best_rank = rank
            best = sev
    return best


def evaluate_zone_reading(zone_key: str, temp_c: float | None) -> dict[str, Any]:
    """Evaluate a single temperature reading against provisional limits for zone_key."""
    if zone_key not in ZONE_LIMITS:
        raise KeyError(f"Unknown zone_key {zone_key!r}; expected one of {tuple(ZONE_LIMITS)}.")

    limit = ZONE_LIMITS[zone_key]
    label = limit.display_name

    if temp_c is None or pd.isna(temp_c):
        return {
            "zone": label,
            "zone_key": zone_key,
            "temperature_C": None,
            "severity": "No Data",
            "condition": "missing",
            "message": f"{label}: No reading available",
        }

    try:
        temp_val = float(temp_c)
    except (TypeError, ValueError):
        return {
            "zone": label,
            "zone_key": zone_key,
            "temperature_C": None,
            "severity": "No Data",
            "condition": "missing",
            "message": f"{label}: No reading available",
        }

    if not np.isfinite(temp_val):
        return {
            "zone": label,
            "zone_key": zone_key,
            "temperature_C": None,
            "severity": "No Data",
            "condition": "missing",
            "message": f"{label}: No reading available",
        }

    if temp_val >= limit.burning_threshold:
        return {
            "zone": label,
            "zone_key": zone_key,
            "temperature_C": temp_val,
            "severity": "Burning Alert",
            "condition": "burning",
            "message": (
                f"{label} at {temp_val:.2f}°C reached burning threshold "
                f"(>= {limit.burning_threshold:.1f}°C)"
            ),
        }

    if temp_val > limit.normal_max:
        return {
            "zone": label,
            "zone_key": zone_key,
            "temperature_C": temp_val,
            "severity": "Warning",
            "condition": "high",
            "message": (
                f"{label} at {temp_val:.2f}°C exceeded normal upper bound "
                f"({limit.normal_min:.1f}-{limit.normal_max:.1f}°C)"
            ),
        }

    if temp_val < limit.normal_min:
        return {
            "zone": label,
            "zone_key": zone_key,
            "temperature_C": temp_val,
            "severity": "Warning",
            "condition": "low",
            "message": (
                f"{label} at {temp_val:.2f}°C fell below normal lower bound "
                f"({limit.normal_min:.1f}-{limit.normal_max:.1f}°C)"
            ),
        }

    return {
        "zone": label,
        "zone_key": zone_key,
        "temperature_C": temp_val,
        "severity": "Normal",
        "condition": "normal",
        "message": (
            f"{label} at {temp_val:.2f}°C is within normal range "
            f"({limit.normal_min:.1f}-{limit.normal_max:.1f}°C)"
        ),
    }


def evaluate_row_alerts(row: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Zone 1, Zone 2, and sensor status_flags for one reading row."""
    z1_eval = evaluate_zone_reading("zone1", row.get("zone1_temp_C"))
    z2_eval = evaluate_zone_reading("zone2", row.get("zone2_temp_C"))
    status_flags = _normalize_status_flags(row.get("status_flags"))
    sensor_status = "OK" if status_flags.upper() == "OK" else "Warning"

    severities = [z1_eval["severity"], z2_eval["severity"]]
    if sensor_status != "OK":
        severities.append("Warning")

    overall_severity = _highest_severity(severities)

    return {
        "zone1": z1_eval,
        "zone2": z2_eval,
        "status_flags": status_flags,
        "sensor_status": sensor_status,
        "overall_severity": overall_severity,
    }


def build_alert_history(df: pd.DataFrame) -> pd.DataFrame:
    """Build chronological alert history table for warnings, burning alerts, and sensor faults."""
    if df.empty:
        return pd.DataFrame(columns=ALERT_HISTORY_COLUMNS)

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        evaluated = evaluate_row_alerts(row_dict)
        ts = row_dict.get("timestamp")
        sid = str(row_dict.get("session_id", "session"))

        for key in ("zone1", "zone2"):
            zone_res = evaluated[key]
            if zone_res["severity"] in ("Warning", "Burning Alert"):
                records.append(
                    {
                        "timestamp": ts,
                        "session_id": sid,
                        "zone": zone_res["zone"],
                        "zone_key": zone_res["zone_key"],
                        "temperature_C": zone_res["temperature_C"],
                        "severity": zone_res["severity"],
                        "condition": zone_res["condition"],
                        "message": zone_res["message"],
                    }
                )

        if evaluated["status_flags"].upper() != "OK":
            status_str = evaluated["status_flags"]
            records.append(
                {
                    "timestamp": ts,
                    "session_id": sid,
                    "zone": "Sensor Status",
                    "zone_key": "status_flags",
                    "temperature_C": None,
                    "severity": "Warning",
                    "condition": "sensor_fault",
                    "message": f"Sensor status flag reported: {status_str}",
                }
            )

    if not records:
        return pd.DataFrame(columns=ALERT_HISTORY_COLUMNS)
    return pd.DataFrame(records, columns=ALERT_HISTORY_COLUMNS)


def summarize_session_alerts(
    df: pd.DataFrame,
    up_to_idx: int | None = None,
) -> dict[str, Any]:
    """Summarize latest and cumulative rule-based alert status across a session window."""
    if df.empty:
        empty_z1 = evaluate_zone_reading("zone1", None)
        empty_z2 = evaluate_zone_reading("zone2", None)
        return {
            "total_readings": 0,
            "latest_zone1": empty_z1,
            "latest_zone2": empty_z2,
            "latest_status_flags": "OK",
            "latest_sensor_status": "OK",
            "latest_overall_severity": "No Data",
            "peak_severity": "No Data",
            "overall_severity_counts": {
                "Normal": 0,
                "Warning": 0,
                "Burning Alert": 0,
                "No Data": 0,
            },
            "normal_count": 0,
            "warning_count": 0,
            "burning_alert_count": 0,
            "zone1_warning_count": 0,
            "zone1_burning_count": 0,
            "zone2_warning_count": 0,
            "zone2_burning_count": 0,
            "sensor_fault_count": 0,
            "total_alert_events": 0,
        }

    if up_to_idx is not None:
        end_idx = max(0, min(int(up_to_idx), len(df) - 1))
        window_df = df.iloc[: end_idx + 1]
    else:
        window_df = df

    overall_counts = {"Normal": 0, "Warning": 0, "Burning Alert": 0, "No Data": 0}
    z1_warn = 0
    z1_burn = 0
    z2_warn = 0
    z2_burn = 0
    sensor_faults = 0
    latest_eval: dict[str, Any] | None = None
    seen_severities: list[str] = []

    for _, row in window_df.iterrows():
        ev = evaluate_row_alerts(row.to_dict())
        latest_eval = ev
        sev = ev["overall_severity"]
        overall_counts[sev] = overall_counts.get(sev, 0) + 1
        seen_severities.append(sev)

        if ev["zone1"]["severity"] == "Warning":
            z1_warn += 1
        elif ev["zone1"]["severity"] == "Burning Alert":
            z1_burn += 1

        if ev["zone2"]["severity"] == "Warning":
            z2_warn += 1
        elif ev["zone2"]["severity"] == "Burning Alert":
            z2_burn += 1

        if ev["status_flags"].upper() != "OK":
            sensor_faults += 1

    assert latest_eval is not None
    peak_severity = _highest_severity(seen_severities)
    history_df = build_alert_history(window_df)

    return {
        "total_readings": int(len(window_df)),
        "latest_zone1": latest_eval["zone1"],
        "latest_zone2": latest_eval["zone2"],
        "latest_status_flags": latest_eval["status_flags"],
        "latest_sensor_status": latest_eval["sensor_status"],
        "latest_overall_severity": latest_eval["overall_severity"],
        "peak_severity": peak_severity,
        "overall_severity_counts": overall_counts,
        "normal_count": overall_counts["Normal"],
        "warning_count": overall_counts["Warning"],
        "burning_alert_count": overall_counts["Burning Alert"],
        "zone1_warning_count": z1_warn,
        "zone1_burning_count": z1_burn,
        "zone2_warning_count": z2_warn,
        "zone2_burning_count": z2_burn,
        "sensor_fault_count": sensor_faults,
        "total_alert_events": int(len(history_df)),
    }
