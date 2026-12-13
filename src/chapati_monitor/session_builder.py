"""Builders for machine operating sessions, calibration logs, and quality logs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from chapati_monitor.config import (
    KNOB_BOUNDS,
    PROJECT_ROOT,
    QUALITY_CLASSES,
    SESSIONS_DIR,
    SUPPLY_VOLTAGE_BOUNDS,
    TRAINING_DIR,
)

IST = timezone(timedelta(hours=5, minutes=30))

SHOWCASE_COLUMNS: list[str] = [
    "timestamp",
    "session_id",
    "zone1_temp_C",
    "zone2_temp_C",
    "zone3_temp_C",
    "status_flags",
    "machine_state",
    "knob_upper",
    "knob_middle",
    "knob_lower",
    "supply_voltage_V",
    "quality_label",
]


def _quantize_max6675(values: np.ndarray) -> np.ndarray:
    """Quantize temperatures to 0.25 C increments matching MAX6675 ADC resolution."""
    return np.round(values * 4.0) / 4.0


def _clip_knobs(values: np.ndarray) -> np.ndarray:
    return np.round(np.clip(values, KNOB_BOUNDS[0], KNOB_BOUNDS[1]), 2)


def _clip_voltage(values: np.ndarray) -> np.ndarray:
    return np.round(
        np.clip(values, SUPPLY_VOLTAGE_BOUNDS[0], SUPPLY_VOLTAGE_BOUNDS[1]), 1
    )


def _make_timestamps(start: datetime, count: int, step_s: int = 5) -> list[str]:
    return [(start + timedelta(seconds=i * step_s)).isoformat() for i in range(count)]


def _compute_session_rates(temps: np.ndarray, step_s: float = 5.0) -> np.ndarray:
    rates = np.zeros_like(temps, dtype=np.float64)
    if len(temps) > 1:
        dt_min = step_s / 60.0
        rates[1:] = (temps[1:] - temps[:-1]) / dt_min
    return np.round(rates, 3)


def _smooth_normal_trajectory(
    rng: np.random.Generator,
    n_rows: int,
    z1_start: float,
    z1_target: float,
    z2_start: float,
    z2_target: float,
    z3_start: float,
    z3_target: float,
    warmup_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth warm-up + steady production temperature curves inside normal limits."""
    t = np.arange(n_rows, dtype=np.float64)
    tau = max(1.0, warmup_rows / 2.2)
    rise = 1.0 - np.exp(-t / tau)

    z1_base = z1_start + (z1_target - z1_start) * rise
    z2_base = z2_start + (z2_target - z2_start) * rise
    z3_base = z3_start + (z3_target - z3_start) * rise

    # Smooth low-amplitude thermal ripple + small MAX6675 reading jitter
    ripple1 = 2.0 * np.sin(2.0 * np.pi * t / 48.0) + rng.normal(0.0, 0.35, n_rows)
    ripple2 = 1.1 * np.sin(2.0 * np.pi * t / 42.0 + 0.7) + rng.normal(0.0, 0.25, n_rows)
    ripple3 = 1.6 * np.sin(2.0 * np.pi * t / 50.0 + 1.2) + rng.normal(0.0, 0.30, n_rows)

    z1 = _quantize_max6675(np.clip(z1_base + ripple1, 40.0, 134.5))
    z2 = _quantize_max6675(np.clip(z2_base + ripple2, 25.25, 55.75))
    z3 = _quantize_max6675(np.clip(z3_base + ripple3, 45.0, 92.0))
    return z1, z2, z3


def _build_showcase_sessions(rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """Construct the 7 showcase operating sessions (session_01..03, session_05..08)."""
    sessions: dict[str, pd.DataFrame] = {}

    # 1. session_01_morning_steady (180 rows, normal steady production)
    n1 = 180
    z1, z2, z3 = _smooth_normal_trajectory(
        rng, n1, 88.0, 118.5, 34.0, 46.5, 62.0, 78.0, warmup_rows=36
    )
    sessions["session_01_morning_steady.csv"] = pd.DataFrame(
        {
            "timestamp": _make_timestamps(datetime(2026, 12, 10, 7, 30, 0, tzinfo=IST), n1),
            "session_id": "session_01",
            "zone1_temp_C": z1,
            "zone2_temp_C": z2,
            "zone3_temp_C": z3,
            "status_flags": ["OK"] * n1,
            "machine_state": ["warm-up"] * 24 + ["production"] * (n1 - 24),
            "knob_upper": _clip_knobs(np.full(n1, 0.50) + rng.normal(0.0, 0.01, n1)),
            "knob_middle": _clip_knobs(np.full(n1, 0.45) + rng.normal(0.0, 0.01, n1)),
            "knob_lower": _clip_knobs(np.full(n1, 0.50) + rng.normal(0.0, 0.01, n1)),
            "supply_voltage_V": _clip_voltage(234.0 + rng.normal(0.0, 1.2, n1)),
            "quality_label": ["Good"] * n1,
        },
        columns=SHOWCASE_COLUMNS,
    )

    # 2. session_02_lunch_peak (180 rows, higher steady load within normal bands)
    n2 = 180
    z1, z2, z3 = _smooth_normal_trajectory(
        rng, n2, 96.0, 127.0, 36.5, 51.0, 68.0, 84.0, warmup_rows=30
    )
    sessions["session_02_lunch_peak.csv"] = pd.DataFrame(
        {
            "timestamp": _make_timestamps(datetime(2026, 12, 11, 12, 30, 0, tzinfo=IST), n2),
            "session_id": "session_02",
            "zone1_temp_C": z1,
            "zone2_temp_C": z2,
            "zone3_temp_C": z3,
            "status_flags": ["OK"] * n2,
            "machine_state": ["warm-up"] * 18 + ["production"] * (n2 - 18),
            "knob_upper": _clip_knobs(np.full(n2, 0.55) + rng.normal(0.0, 0.01, n2)),
            "knob_middle": _clip_knobs(np.full(n2, 0.50) + rng.normal(0.0, 0.01, n2)),
            "knob_lower": _clip_knobs(np.full(n2, 0.55) + rng.normal(0.0, 0.01, n2)),
            "supply_voltage_V": _clip_voltage(236.0 + rng.normal(0.0, 1.5, n2)),
            "quality_label": ["Good"] * n2,
        },
        columns=SHOWCASE_COLUMNS,
    )

    # 3. session_03_evening_calibrated (180 rows, unseen normal held-out session)
    n3 = 180
    z1, z2, z3 = _smooth_normal_trajectory(
        rng, n3, 44.0, 122.0, 27.0, 48.5, 50.0, 80.5, warmup_rows=48
    )
    sessions["session_03_evening_calibrated.csv"] = pd.DataFrame(
        {
            "timestamp": _make_timestamps(datetime(2026, 12, 12, 19, 15, 0, tzinfo=IST), n3),
            "session_id": "session_03",
            "zone1_temp_C": z1,
            "zone2_temp_C": z2,
            "zone3_temp_C": z3,
            "status_flags": ["OK"] * n3,
            "machine_state": ["warm-up"] * 36 + ["production"] * (n3 - 36),
            "knob_upper": _clip_knobs(np.full(n3, 0.52) + rng.normal(0.0, 0.01, n3)),
            "knob_middle": _clip_knobs(np.full(n3, 0.48) + rng.normal(0.0, 0.01, n3)),
            "knob_lower": _clip_knobs(np.full(n3, 0.50) + rng.normal(0.0, 0.01, n3)),
            "supply_voltage_V": _clip_voltage(233.0 + rng.normal(0.0, 1.4, n3)),
            "quality_label": ["Good"] * n3,
        },
        columns=SHOWCASE_COLUMNS,
    )

    # 4. session_05_zone1_overheat (165 rows: climbs above 135.5 C and exceeds 173.0 C)
    n5 = 165
    t5 = np.arange(n5, dtype=np.float64)
    z1_5 = np.empty(n5, dtype=np.float64)
    z2_5 = np.empty(n5, dtype=np.float64)
    z3_5 = np.empty(n5, dtype=np.float64)
    for i in range(n5):
        if i < 15:
            z1_5[i] = 114.0 + 0.25 * i
            z2_5[i] = 45.0 + 0.10 * i
            z3_5[i] = 76.0 + 0.15 * i
        elif i < 45:
            z1_5[i] = 118.0 + 1.95 * (i - 15)
            z2_5[i] = 46.5 + 0.85 * (i - 15)
            z3_5[i] = 78.25 + 0.80 * (i - 15)
        elif i < 130:
            z1_5[i] = 176.5 + 0.22 * (i - 45) + 2.2 * np.sin(t5[i] / 3.5)
            z2_5[i] = 72.0 + 0.18 * (i - 45) + 1.0 * np.cos(t5[i] / 4.0)
            z3_5[i] = 102.25 + 0.14 * (i - 45)
        else:
            z1_5[i] = 195.0 - 0.55 * (i - 130)
            z2_5[i] = 87.0 - 0.40 * (i - 130)
            z3_5[i] = 114.0 - 0.30 * (i - 130)
    z1_5 = _quantize_max6675(z1_5 + rng.normal(0.0, 0.7, n5))
    z2_5 = _quantize_max6675(z2_5 + rng.normal(0.0, 0.5, n5))
    z3_5 = _quantize_max6675(z3_5 + rng.normal(0.0, 0.4, n5))
    q5 = [
        "Good" if z1 < 135.5 else ("Burnt" if z1 >= 173.0 else "Slightly burnt")
        for z1 in z1_5
    ]
    sessions["session_05_zone1_overheat.csv"] = pd.DataFrame(
        {
            "timestamp": _make_timestamps(datetime(2026, 12, 13, 8, 10, 0, tzinfo=IST), n5),
            "session_id": "session_05",
            "zone1_temp_C": z1_5,
            "zone2_temp_C": z2_5,
            "zone3_temp_C": z3_5,
            "status_flags": ["OK"] * n5,
            "machine_state": ["production"] * n5,
            "knob_upper": _clip_knobs(np.linspace(0.65, 0.94, n5)),
            "knob_middle": _clip_knobs(np.full(n5, 0.62) + rng.normal(0.0, 0.02, n5)),
            "knob_lower": _clip_knobs(np.full(n5, 0.60) + rng.normal(0.0, 0.02, n5)),
            "supply_voltage_V": _clip_voltage(243.0 + rng.normal(0.0, 0.8, n5)),
            "quality_label": q5,
        },
        columns=SHOWCASE_COLUMNS,
    )

    # 5. session_06_zone2_thermal_runaway (165 rows: Zone 2 past 56.5 C and 158.0 C)
    n6 = 165
    z1_6 = np.empty(n6, dtype=np.float64)
    z2_6 = np.empty(n6, dtype=np.float64)
    z3_6 = np.empty(n6, dtype=np.float64)
    for i in range(n6):
        if i < 15:
            z1_6[i] = 114.0 + 0.25 * i
            z2_6[i] = 44.0 + 0.15 * i
            z3_6[i] = 75.0 + 0.15 * i
        elif i < 50:
            z1_6[i] = 118.0 + 0.95 * (i - 15)
            z2_6[i] = 46.25 + 3.25 * (i - 15)
            z3_6[i] = 77.25 + 0.95 * (i - 15)
        elif i < 120:
            z1_6[i] = 151.25 + 2.0 * np.sin(i / 5.0)
            z2_6[i] = 160.0 + 0.24 * (i - 50) + 1.5 * np.sin(i / 4.0)
            z3_6[i] = 110.5 + 0.16 * (i - 50)
        else:
            z1_6[i] = 151.0 - 0.30 * (i - 120)
            z2_6[i] = 176.5 - 0.90 * (i - 120)
            z3_6[i] = 121.5 - 0.45 * (i - 120)
    z1_6 = _quantize_max6675(z1_6 + rng.normal(0.0, 0.5, n6))
    z2_6 = _quantize_max6675(z2_6 + rng.normal(0.0, 0.5, n6))
    z3_6 = _quantize_max6675(z3_6 + rng.normal(0.0, 0.4, n6))
    q6 = [
        "Good" if z2 <= 56.5 else ("Burnt" if z2 >= 158.0 else "Slightly burnt")
        for z2 in z2_6
    ]
    sessions["session_06_zone2_thermal_runaway.csv"] = pd.DataFrame(
        {
            "timestamp": _make_timestamps(datetime(2026, 12, 13, 12, 40, 0, tzinfo=IST), n6),
            "session_id": "session_06",
            "zone1_temp_C": z1_6,
            "zone2_temp_C": z2_6,
            "zone3_temp_C": z3_6,
            "status_flags": ["OK"] * n6,
            "machine_state": ["production"] * n6,
            "knob_upper": _clip_knobs(np.full(n6, 0.62) + rng.normal(0.0, 0.02, n6)),
            "knob_middle": _clip_knobs(np.linspace(0.60, 0.95, n6)),
            "knob_lower": _clip_knobs(np.full(n6, 0.65) + rng.normal(0.0, 0.02, n6)),
            "supply_voltage_V": _clip_voltage(241.0 + rng.normal(0.0, 1.0, n6)),
            "quality_label": q6,
        },
        columns=SHOWCASE_COLUMNS,
    )

    # 6. session_07_low_heat_underbaked (165 rows: drops below 39.5 C / 25.0 C)
    n7 = 165
    z1_7 = np.empty(n7, dtype=np.float64)
    z2_7 = np.empty(n7, dtype=np.float64)
    z3_7 = np.empty(n7, dtype=np.float64)
    for i in range(n7):
        if i < 15:
            z1_7[i] = 108.0 - 0.4 * i
            z2_7[i] = 43.0 - 0.15 * i
            z3_7[i] = 72.0 - 0.25 * i
        elif i < 45:
            z1_7[i] = 102.0 - 2.1 * (i - 15)
            z2_7[i] = 40.75 - 0.58 * (i - 15)
            z3_7[i] = 68.25 - 1.05 * (i - 15)
        elif i < 120:
            z1_7[i] = 39.0 - 0.13 * (i - 45) + 0.6 * np.sin(i / 6.0)
            z2_7[i] = 23.25 - 0.05 * (i - 45) + 0.3 * np.sin(i / 5.0)
            z3_7[i] = 36.75 - 0.10 * (i - 45)
        else:
            z1_7[i] = 29.25 + 0.12 * (i - 120)
            z2_7[i] = 19.5 + 0.08 * (i - 120)
            z3_7[i] = 29.25 + 0.10 * (i - 120)
    z1_7 = _quantize_max6675(z1_7 + rng.normal(0.0, 0.35, n7))
    z2_7 = _quantize_max6675(z2_7 + rng.normal(0.0, 0.25, n7))
    z3_7 = _quantize_max6675(z3_7 + rng.normal(0.0, 0.30, n7))
    q7 = ["Dropped" if z1 < 33.0 or z2 < 21.0 else "Pale" for z1, z2 in zip(z1_7, z2_7)]
    sessions["session_07_low_heat_underbaked.csv"] = pd.DataFrame(
        {
            "timestamp": _make_timestamps(datetime(2026, 12, 13, 16, 15, 0, tzinfo=IST), n7),
            "session_id": "session_07",
            "zone1_temp_C": z1_7,
            "zone2_temp_C": z2_7,
            "zone3_temp_C": z3_7,
            "status_flags": ["OK"] * n7,
            "machine_state": ["idle"] * 30 + ["production"] * (n7 - 30),
            "knob_upper": _clip_knobs(np.full(n7, 0.18) + rng.normal(0.0, 0.02, n7)),
            "knob_middle": _clip_knobs(np.full(n7, 0.20) + rng.normal(0.0, 0.02, n7)),
            "knob_lower": _clip_knobs(np.full(n7, 0.22) + rng.normal(0.0, 0.02, n7)),
            "supply_voltage_V": _clip_voltage(227.0 + rng.normal(0.0, 1.0, n7)),
            "quality_label": q7,
        },
        columns=SHOWCASE_COLUMNS,
    )

    # 7. session_08_probe_drift_instability (165 rows: >10 C/min spikes/drops, frozen probe, FAULT)
    n8 = 165
    z1_8 = np.full(n8, 118.0, dtype=np.float64)
    z2_8 = np.full(n8, 46.0, dtype=np.float64)
    z3_8 = np.full(n8, 76.0, dtype=np.float64)
    flags_8 = ["OK"] * n8
    q8 = ["Good"] * n8

    for i in range(n8):
        if i < 20:
            z1_8[i] = 104.0 + 0.5 * i + rng.normal(0.0, 0.4)
            z2_8[i] = 40.0 + 0.25 * i + rng.normal(0.0, 0.3)
            z3_8[i] = 68.0 + 0.35 * i + rng.normal(0.0, 0.3)
        elif i < 55:
            # Rapid high-amplitude oscillation (>10 C/min swings) + zone imbalance
            swing = 14.0 if i % 2 == 0 else -13.5
            z1_8[i] = 128.0 + swing + rng.normal(0.0, 0.8)
            z2_8[i] = 68.0 - 0.4 * swing + rng.normal(0.0, 0.6)
            z3_8[i] = 88.0 + 0.3 * swing + rng.normal(0.0, 0.5)
            q8[i] = "Dropped"
        elif i < 80:
            # Frozen probe segment (exact constant reading on Zone 1 while Zone 2 drifts)
            z1_8[i] = 131.50
            z2_8[i] = 72.0 + 1.4 * (i - 55)
            z3_8[i] = 92.0 + 0.5 * (i - 55)
            q8[i] = "Slightly burnt" if z2_8[i] > 78.0 else "Dropped"
            if i in (58, 59, 60, 72, 73):
                flags_8[i] = "PROBE_DRIFT_FAULT"
        elif i < 125:
            # Steep drop + probe spike + imbalance
            if i % 5 == 0:
                z1_8[i] = 31.5 + rng.normal(0.0, 0.5)
                flags_8[i] = "THERMOCOUPLE_FAULT"
            else:
                z1_8[i] = 148.0 + 7.5 * np.sin(i * 0.9)
            z2_8[i] = 108.0 + 5.0 * np.cos(i * 0.8)
            z3_8[i] = 96.0 + 4.0 * np.sin(i * 0.7)
            q8[i] = "Dropped" if i % 2 == 0 else "Slightly burnt"
        else:
            # Unstable low-voltage oscillation
            z1_8[i] = 72.0 + 11.0 * np.sin(i * 1.1)
            z2_8[i] = 31.0 + 4.5 * np.cos(i * 1.1)
            z3_8[i] = 52.0 + 4.0 * np.sin(i * 0.9)
            q8[i] = "Pale" if z1_8[i] < 75.0 else "Dropped"

    z1_8 = _quantize_max6675(z1_8)
    z2_8 = _quantize_max6675(z2_8)
    z3_8 = _quantize_max6675(z3_8)
    sessions["session_08_probe_drift_instability.csv"] = pd.DataFrame(
        {
            "timestamp": _make_timestamps(datetime(2026, 12, 13, 19, 45, 0, tzinfo=IST), n8),
            "session_id": "session_08",
            "zone1_temp_C": z1_8,
            "zone2_temp_C": z2_8,
            "zone3_temp_C": z3_8,
            "status_flags": flags_8,
            "machine_state": ["production"] * n8,
            "knob_upper": _clip_knobs(0.75 + 0.15 * np.sin(np.arange(n8) * 0.3)),
            "knob_middle": _clip_knobs(0.35 + 0.25 * np.cos(np.arange(n8) * 0.25)),
            "knob_lower": _clip_knobs(0.45 + 0.15 * np.sin(np.arange(n8) * 0.2)),
            "supply_voltage_V": _clip_voltage(220.0 + 8.0 * np.sin(np.arange(n8) * 0.15)),
            "quality_label": q8,
        },
        columns=SHOWCASE_COLUMNS,
    )

    return sessions


def _build_normal_calibration_sessions(rng: np.random.Generator) -> pd.DataFrame:
    """Build 6 distinct normal production sessions (1,080 rows) for Isolation Forest fitting."""
    configs = [
        ("cal_01", datetime(2026, 12, 4, 7, 30, 0, tzinfo=IST), 42.0, 114.0, 26.0, 44.5, 48.0, 74.0, 44),
        ("cal_02", datetime(2026, 12, 5, 12, 15, 0, tzinfo=IST), 78.0, 126.0, 32.0, 49.5, 58.0, 82.0, 36),
        ("cal_03", datetime(2026, 12, 6, 19, 0, 0, tzinfo=IST), 52.0, 121.0, 28.0, 47.0, 52.0, 78.5, 40),
        ("cal_04", datetime(2026, 12, 7, 8, 0, 0, tzinfo=IST), 92.0, 129.0, 36.0, 52.5, 64.0, 85.0, 28),
        ("cal_05", datetime(2026, 12, 8, 13, 0, 0, tzinfo=IST), 45.0, 118.0, 26.5, 45.5, 49.0, 76.0, 46),
        ("cal_06", datetime(2026, 12, 9, 20, 0, 0, tzinfo=IST), 84.0, 131.5, 34.5, 53.5, 60.0, 86.5, 32),
    ]
    frames: list[pd.DataFrame] = []
    n_rows = 180
    for sid, start_dt, z1_s, z1_t, z2_s, z2_t, z3_s, z3_t, warm in configs:
        z1, z2, z3 = _smooth_normal_trajectory(
            rng, n_rows, z1_s, z1_t, z2_s, z2_t, z3_s, z3_t, warmup_rows=warm
        )
        frames.append(
            pd.DataFrame(
                {
                    "timestamp": _make_timestamps(start_dt, n_rows),
                    "session_id": sid,
                    "zone1_temp_C": z1,
                    "zone2_temp_C": z2,
                    "zone3_temp_C": z3,
                    "status_flags": ["OK"] * n_rows,
                    "is_anomaly": np.zeros(n_rows, dtype=int),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _build_anomaly_eval_sessions(showcase: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build held-out IF evaluation dataset from session_03 (normal) and session_05..08."""
    eval_frames: list[pd.DataFrame] = []

    # Normal held-out session_03: all 180 rows are normal (is_anomaly=0)
    s3 = showcase["session_03_evening_calibrated.csv"][
        ["timestamp", "session_id", "zone1_temp_C", "zone2_temp_C", "zone3_temp_C", "status_flags"]
    ].copy()
    s3["is_anomaly"] = 0
    eval_frames.append(s3)

    # Anomalous sessions: initial baseline rows (first 15) are normal (0), excursion/fault rows are 1
    anomaly_files = [
        "session_05_zone1_overheat.csv",
        "session_06_zone2_thermal_runaway.csv",
        "session_07_low_heat_underbaked.csv",
        "session_08_probe_drift_instability.csv",
    ]
    for fname in anomaly_files:
        df_s = showcase[fname][
            ["timestamp", "session_id", "zone1_temp_C", "zone2_temp_C", "zone3_temp_C", "status_flags"]
        ].copy()
        labels = np.ones(len(df_s), dtype=int)
        labels[:15] = 0
        df_s["is_anomaly"] = labels
        eval_frames.append(df_s)

    return pd.concat(eval_frames, ignore_index=True)


def _build_class_segment(
    rng: np.random.Generator,
    quality_class: str,
    count: int,
    day_voltage_offset: float,
    day_temp_offset: float,
) -> dict[str, np.ndarray]:
    """Construct physically consistent temperature, rate, knob, and voltage samples for a class."""
    if quality_class == "Good":
        z1 = rng.normal(108.0, 14.0, count) + day_temp_offset
        z2 = rng.normal(42.5, 6.5, count) + 0.4 * day_temp_offset
        z3 = rng.normal(74.0, 9.0, count) + 0.5 * day_temp_offset
        r1 = rng.normal(0.5, 3.2, count)
        r2 = rng.normal(0.2, 2.0, count)
        r3 = rng.normal(0.3, 2.1, count)
        ku = rng.normal(0.51, 0.09, count)
        km = rng.normal(0.49, 0.09, count)
        kl = rng.normal(0.51, 0.09, count)
        volt = rng.normal(234.0, 4.2, count) + day_voltage_offset
    elif quality_class == "Pale":
        z1 = rng.normal(63.0, 11.5, count) + day_temp_offset
        z2 = rng.normal(28.5, 4.2, count) + 0.3 * day_temp_offset
        z3 = rng.normal(49.0, 7.5, count) + 0.4 * day_temp_offset
        r1 = rng.normal(-1.6, 2.8, count)
        r2 = rng.normal(-0.8, 1.8, count)
        r3 = rng.normal(-1.0, 1.9, count)
        ku = rng.normal(0.29, 0.09, count)
        km = rng.normal(0.28, 0.09, count)
        kl = rng.normal(0.31, 0.09, count)
        volt = rng.normal(225.5, 4.5, count) + day_voltage_offset
    elif quality_class == "Slightly burnt":
        z1 = rng.normal(152.0, 11.5, count) + day_temp_offset
        z2 = rng.normal(102.0, 26.0, count) + 0.5 * day_temp_offset
        z3 = rng.normal(101.0, 10.5, count) + 0.4 * day_temp_offset
        r1 = rng.normal(2.0, 3.3, count)
        r2 = rng.normal(2.2, 3.5, count)
        r3 = rng.normal(1.5, 2.6, count)
        ku = rng.normal(0.71, 0.09, count)
        km = rng.normal(0.69, 0.09, count)
        kl = rng.normal(0.66, 0.09, count)
        volt = rng.normal(239.5, 3.8, count) + day_voltage_offset
    elif quality_class == "Burnt":
        z1 = rng.normal(181.0, 10.5, count) + day_temp_offset
        z2 = rng.normal(164.0, 13.5, count) + 0.5 * day_temp_offset
        z3 = rng.normal(126.0, 11.0, count) + 0.4 * day_temp_offset
        r1 = rng.normal(3.0, 3.6, count)
        r2 = rng.normal(3.2, 3.8, count)
        r3 = rng.normal(2.0, 2.9, count)
        ku = rng.normal(0.86, 0.08, count)
        km = rng.normal(0.85, 0.08, count)
        kl = rng.normal(0.81, 0.09, count)
        volt = rng.normal(243.5, 3.5, count) + day_voltage_offset
    elif quality_class == "Dropped":
        half = count // 2
        z1_a = rng.normal(36.0, 6.5, half)
        z1_b = rng.normal(114.0, 18.0, count - half)
        z1 = np.concatenate([z1_a, z1_b])
        z2 = np.concatenate(
            [rng.normal(23.0, 3.5, half), rng.normal(96.0, 18.0, count - half)]
        )
        z3 = rng.normal(62.0, 16.0, count)
        signs = rng.choice([-1.0, 1.0], size=count)
        r1 = signs * rng.uniform(6.5, 23.0, count)
        r2 = -signs * rng.uniform(4.5, 18.0, count)
        r3 = signs * rng.uniform(3.5, 15.0, count)
        ku = np.concatenate([rng.normal(0.24, 0.09, half), rng.normal(0.81, 0.09, count - half)])
        km = np.concatenate([rng.normal(0.72, 0.10, half), rng.normal(0.25, 0.09, count - half)])
        kl = rng.normal(0.37, 0.11, count)
        volt = rng.normal(220.0, 5.2, count) + day_voltage_offset
    else:
        raise ValueError(f"Unsupported quality_class: {quality_class!r}")

    return {
        "zone1_temp_C": _quantize_max6675(np.clip(z1, 15.0, 220.0)),
        "zone2_temp_C": _quantize_max6675(np.clip(z2, 15.0, 210.0)),
        "zone3_temp_C": _quantize_max6675(np.clip(z3, 18.0, 175.0)),
        "zone1_rate_C_per_min": np.round(r1, 3),
        "zone2_rate_C_per_min": np.round(r2, 3),
        "zone3_rate_C_per_min": np.round(r3, 3),
        "knob_upper": _clip_knobs(ku),
        "knob_middle": _clip_knobs(km),
        "knob_lower": _clip_knobs(kl),
        "supply_voltage_V": _clip_voltage(volt),
    }


def _build_quality_operating_logs(rng: np.random.Generator) -> pd.DataFrame:
    """Build 16-session, 8-day balanced quality log dataset (~2,400 rows across 5 classes)."""
    frames: list[pd.DataFrame] = []
    per_session_rows = 150  # 30 per class * 5 classes = 150 rows per session
    per_class = per_session_rows // len(QUALITY_CLASSES)  # 30

    base_day = datetime(2026, 12, 1, 8, 0, 0, tzinfo=IST)
    session_counter = 1

    for day_idx in range(1, 9):
        day_id = f"day_{day_idx:02d}"
        for shift_idx in range(2):
            sid = f"qlog_{session_counter:02d}"
            session_counter += 1
            shift_start = base_day + timedelta(days=day_idx - 1, hours=shift_idx * 5)
            day_voltage_offset = float(rng.uniform(-2.0, 2.0))
            day_temp_offset = float(rng.uniform(-2.5, 2.5))

            seg_rows: list[pd.DataFrame] = []
            offset_cursor = 0
            for q_cls in QUALITY_CLASSES:
                seg = _build_class_segment(
                    rng,
                    q_cls,
                    per_class,
                    day_voltage_offset=day_voltage_offset,
                    day_temp_offset=day_temp_offset,
                )
                ts_list = _make_timestamps(
                    shift_start + timedelta(seconds=offset_cursor * 5), per_class
                )
                offset_cursor += per_class
                seg_df = pd.DataFrame(
                    {
                        "timestamp": ts_list,
                        "session_id": sid,
                        "day_id": day_id,
                        "zone1_temp_C": seg["zone1_temp_C"],
                        "zone2_temp_C": seg["zone2_temp_C"],
                        "zone3_temp_C": seg["zone3_temp_C"],
                        "zone1_rate_C_per_min": seg["zone1_rate_C_per_min"],
                        "zone2_rate_C_per_min": seg["zone2_rate_C_per_min"],
                        "zone3_rate_C_per_min": seg["zone3_rate_C_per_min"],
                        "knob_upper": seg["knob_upper"],
                        "knob_middle": seg["knob_middle"],
                        "knob_lower": seg["knob_lower"],
                        "supply_voltage_V": seg["supply_voltage_V"],
                        "status_flags": ["OK"] * per_class,
                        "machine_state": ["production"] * per_class,
                        "quality_class": [q_cls] * per_class,
                    }
                )
                seg_rows.append(seg_df)

            frames.append(pd.concat(seg_rows, ignore_index=True))

    return pd.concat(frames, ignore_index=True)


def build_all_datasets(
    project_root: Path | None = None,
    seed: int = 42,
) -> dict[str, Path]:
    """Build and persist all showcase operating sessions and ML training/evaluation logs."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    sessions_dir = root / "data" / "sessions" if project_root is not None else SESSIONS_DIR
    training_dir = root / "data" / "training" if project_root is not None else TRAINING_DIR

    sessions_dir.mkdir(parents=True, exist_ok=True)
    training_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    written: dict[str, Path] = {}

    showcase = _build_showcase_sessions(rng)
    for fname, df_session in showcase.items():
        out_path = sessions_dir / fname
        df_session.to_csv(out_path, index=False)
        written[fname] = out_path

    normal_cal_df = _build_normal_calibration_sessions(rng)
    normal_cal_path = training_dir / "normal_calibration_sessions.csv"
    normal_cal_df.to_csv(normal_cal_path, index=False)
    written["normal_calibration_sessions.csv"] = normal_cal_path

    anomaly_eval_df = _build_anomaly_eval_sessions(showcase)
    anomaly_eval_path = training_dir / "anomaly_eval_sessions.csv"
    anomaly_eval_df.to_csv(anomaly_eval_path, index=False)
    written["anomaly_eval_sessions.csv"] = anomaly_eval_path

    quality_df = _build_quality_operating_logs(rng)
    quality_path = training_dir / "quality_operating_logs.csv"
    quality_df.to_csv(quality_path, index=False)
    written["quality_operating_logs.csv"] = quality_path

    return written
