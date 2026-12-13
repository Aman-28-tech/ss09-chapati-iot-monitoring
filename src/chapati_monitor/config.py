"""Domain configuration, machine specifications, and provisional temperature limits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
REPORT_DOCX_PATH: Path = PROJECT_ROOT / "Major_Project_Report.docx"
REAL_SESSION_PATH: Path = PROJECT_ROOT / "session_04 (1).csv"
SESSIONS_DIR: Path = PROJECT_ROOT / "data" / "sessions"
TRAINING_DIR: Path = PROJECT_ROOT / "data" / "training"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class ZoneThreshold:
    """Provisional normal operating band and burning threshold for a heated zone."""

    zone_key: str
    column: str
    display_name: str
    normal_min: float
    normal_max: float
    burning_threshold: float


ZONE_LIMITS: dict[str, ZoneThreshold] = {
    "zone1": ZoneThreshold(
        zone_key="zone1",
        column="zone1_temp_C",
        display_name="Zone 1 (Upper Conveyor)",
        normal_min=39.5,
        normal_max=135.5,
        burning_threshold=173.0,
    ),
    "zone2": ZoneThreshold(
        zone_key="zone2",
        column="zone2_temp_C",
        display_name="Zone 2 (Middle Conveyor)",
        normal_min=25.0,
        normal_max=56.5,
        burning_threshold=158.0,
    ),
}

ZONE3_COLUMN: str = "zone3_temp_C"
ZONE3_DISPLAY_NAME: str = "Zone 3 (Lower Wire-Mesh Conveyor)"

QUALITY_CLASSES: tuple[str, ...] = (
    "Good",
    "Pale",
    "Slightly burnt",
    "Burnt",
    "Dropped",
)

REQUIRED_ESP32_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "session_id",
    "zone1_temp_C",
    "zone2_temp_C",
    "zone3_temp_C",
    "status_flags",
)

OPERATING_LOG_COLUMNS: tuple[str, ...] = (
    "machine_state",
    "knob_upper",
    "knob_middle",
    "knob_lower",
    "supply_voltage_V",
)

KNOB_BOUNDS: tuple[float, float] = (0.0, 1.0)
SUPPLY_VOLTAGE_BOUNDS: tuple[float, float] = (210.0, 250.0)

DEFAULT_OPERATING_CONTEXT: dict[str, float] = {
    "knob_upper": 0.50,
    "knob_middle": 0.50,
    "knob_lower": 0.50,
    "supply_voltage_V": 235.0,
}

MACHINE_SPECS: dict[str, Any] = {
    "project_title": (
        "IoT-Based Temperature Monitoring of the Mess Chapati-Making Machine "
        "for Consistent Chapati Quality"
    ),
    "institution": (
        "Department of Industrial and Production Engineering, "
        "Dr. B. R. Ambedkar National Institute of Technology Jalandhar"
    ),
    "machine_model": "Sunshine Industries SS09 SLIM",
    "architecture_mode": "Monitoring-only (no automated valve, heater, or conveyor actuation)",
    "zones": [
        "Upper Conveyor (Zone 1)",
        "Middle Conveyor (Zone 2)",
        "Lower Wire-Mesh Conveyor (Zone 3)",
    ],
    "rated_capacity_chapatis_per_hr": 1000,
    "observed_capacity_chapatis_per_hr": 800,
    "rated_lpg_kg_per_hr": "2.25-2.5 kg/hr",
    "rated_electricity_kw": 2.8,
    "thermocouple_type": "Type-K",
    "adc_converter": "MAX6675 (0-1024 C range, 0.25 C resolution)",
    "controller": "ESP32 DevKit V1 (Wi-Fi, 5 s sampling interval)",
    "observed_supply_voltage_range_V": "227 V - 243 V",
    "prototype_core_cost_inr": 3035,
    "prototype_contingency_cost_inr": 3339,
    "machine_states": ("warm-up", "production", "idle", "shutdown"),
}
