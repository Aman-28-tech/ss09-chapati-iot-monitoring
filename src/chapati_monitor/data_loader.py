"""CSV session ingestion, report context loading, and session statistics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError, ParserError

from chapati_monitor.config import (
    MACHINE_SPECS,
    PROJECT_ROOT,
    REAL_SESSION_PATH,
    REPORT_DOCX_PATH,
    SESSIONS_DIR,
)

REQUIRED_INPUT_COLUMNS: tuple[str, ...] = ("timestamp", "zone1_temp_C", "zone2_temp_C")
OPTIONAL_NUMERIC_COLUMNS: tuple[str, ...] = (
    "knob_upper",
    "knob_middle",
    "knob_lower",
    "supply_voltage_V",
)


@dataclass(frozen=True)
class SessionCatalogEntry:
    """Catalog descriptor for a selectable machine operating session."""

    key: str
    label: str
    description: str
    path: Path
    is_primary_field_log: bool


def _normalize_status_flag(value: Any) -> str:
    if value is None or pd.isna(value):
        return "OK"
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return "OK"
    return text


def _normalize_session_id(value: Any, fallback: str) -> str:
    if value is None or pd.isna(value):
        return fallback
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return fallback
    return text


def load_report_context(docx_path: Path = REPORT_DOCX_PATH) -> dict[str, Any]:
    """Read project report context from Major_Project_Report.docx with safe defaults."""
    context: dict[str, Any] = dict(MACHINE_SPECS)
    context["source_path"] = str(docx_path)
    context["source_loaded"] = False

    if not docx_path.exists():
        return context

    try:
        import docx

        document = docx.Document(str(docx_path))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        table_cells: list[str] = []
        for table in document.tables:
            for row in table.rows:
                row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_vals:
                    table_cells.append(" | ".join(row_vals))

        full_text = "\n".join(paragraphs + table_cells)
        lower_text = full_text.lower()

        if "ss09 slim" in lower_text:
            context["machine_model"] = "Sunshine Industries SS09 SLIM"
        if "1,000" in full_text or "1000" in full_text:
            context["rated_capacity_chapatis_per_hr"] = 1000
        if "800" in full_text:
            context["observed_capacity_chapatis_per_hr"] = 800
        if "227" in full_text and "243" in full_text:
            context["observed_supply_voltage_range_V"] = "227 V - 243 V"
        if "max6675" in lower_text:
            context["adc_converter"] = "MAX6675 (0-1024 C range, 0.25 C resolution)"
        if "esp32" in lower_text:
            context["controller"] = "ESP32 DevKit V1 (Wi-Fi, 5 s sampling interval)"
        if "k-type" in lower_text or "type-k" in lower_text or "type k" in lower_text:
            context["thermocouple_type"] = "Type-K"
        if "3,035" in full_text or "3035" in full_text:
            context["prototype_core_cost_inr"] = 3035

        title_match = re.search(
            r"(IoT[- ]Based Temperature Monitoring[^\n]+)", full_text, flags=re.IGNORECASE
        )
        if title_match:
            context["project_title"] = title_match.group(1).strip()

        context["paragraph_count"] = len(paragraphs)
        context["table_count"] = len(document.tables)
        context["source_loaded"] = True
    except Exception:
        context["source_loaded"] = False

    return context


def load_session_csv(
    source: str | Path | IO[str] | IO[bytes],
    fallback_session_id: str = "uploaded_session",
) -> pd.DataFrame:
    """Ingest and validate an ESP32/operating session CSV, computing grouped rates."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"Session CSV file not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Session CSV file is empty: {path}")
        read_target: Any = path
    else:
        if hasattr(source, "seek"):
            source.seek(0)
        read_target = source

    try:
        df = pd.read_csv(read_target)
    except EmptyDataError as exc:
        raise ValueError("Session CSV is empty.") from exc
    except (ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Malformed session CSV: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Unable to read session CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Session CSV contains headers only and zero data rows.")

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_required = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing_required:
        raise ValueError(
            "Session CSV missing required column(s): "
            + ", ".join(missing_required)
        )

    if "zone3_temp_C" not in df.columns:
        df["zone3_temp_C"] = np.nan

    if "session_id" not in df.columns:
        df["session_id"] = fallback_session_id
    else:
        df["session_id"] = df["session_id"].apply(
            lambda v: _normalize_session_id(v, fallback_session_id)
        )

    if "status_flags" not in df.columns:
        df["status_flags"] = "OK"
    else:
        df["status_flags"] = df["status_flags"].apply(_normalize_status_flag)

    raw_ts = df["timestamp"].astype(str).str.strip()
    try:
        parsed_ts = pd.to_datetime(raw_ts, format="ISO8601", errors="coerce")
        if parsed_ts.dtype == object:
            parsed_ts = pd.to_datetime(raw_ts, format="ISO8601", utc=True, errors="coerce")
    except ValueError:
        parsed_ts = pd.to_datetime(raw_ts, format="ISO8601", utc=True, errors="coerce")

    df["timestamp"] = parsed_ts
    df = df.loc[df["timestamp"].notna()].copy()
    if df.empty:
        raise ValueError("Session CSV contains zero valid ISO8601 timestamp rows.")

    for col in ("zone1_temp_C", "zone2_temp_C", "zone3_temp_C"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    for opt_col in OPTIONAL_NUMERIC_COLUMNS:
        if opt_col in df.columns:
            df[opt_col] = pd.to_numeric(df[opt_col], errors="coerce").astype("float64")

    df = df.sort_values(["session_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    elapsed_series = pd.Series(np.zeros(len(df), dtype="float64"), index=df.index)
    rate_arrays: dict[str, pd.Series] = {
        "zone1_rate_C_per_min": pd.Series(np.full(len(df), np.nan, dtype="float64"), index=df.index),
        "zone2_rate_C_per_min": pd.Series(np.full(len(df), np.nan, dtype="float64"), index=df.index),
        "zone3_rate_C_per_min": pd.Series(np.full(len(df), np.nan, dtype="float64"), index=df.index),
    }

    for _, group in df.groupby("session_id", sort=False):
        idx = group.index
        ts = group["timestamp"]
        elapsed_vals = (ts - ts.iloc[0]).dt.total_seconds().to_numpy(dtype="float64")
        elapsed_series.loc[idx] = elapsed_vals

        dt_s = ts.diff().dt.total_seconds().to_numpy(dtype="float64")
        dt_min = dt_s / 60.0

        for zone_col, rate_col in (
            ("zone1_temp_C", "zone1_rate_C_per_min"),
            ("zone2_temp_C", "zone2_rate_C_per_min"),
            ("zone3_temp_C", "zone3_rate_C_per_min"),
        ):
            temps = group[zone_col].to_numpy(dtype="float64")
            dtemp = group[zone_col].diff().to_numpy(dtype="float64")
            valid_rate = (dt_s > 0.0) & np.isfinite(dtemp) & np.isfinite(temps)
            rates = np.where(
                np.isnan(temps),
                np.nan,
                np.where(valid_rate, dtemp / np.where(dt_min > 0.0, dt_min, 1.0), 0.0),
            )
            rate_arrays[rate_col].loc[idx] = rates

    df["elapsed_s"] = elapsed_series
    for rate_col, series in rate_arrays.items():
        df[rate_col] = series

    return df


def compute_session_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics (min, max, mean, std, duration) for a loaded session."""
    if df.empty:
        empty_zone = {
            "available": False,
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
        }
        return {
            "row_count": 0,
            "session_id": "",
            "start_time": None,
            "end_time": None,
            "duration_s": 0.0,
            "median_dt_s": 0.0,
            "zone1_temp_C": dict(empty_zone),
            "zone2_temp_C": dict(empty_zone),
            "zone3_temp_C": dict(empty_zone),
        }

    session_ids = df["session_id"].dropna().astype(str).unique().tolist()
    session_label = session_ids[0] if len(session_ids) == 1 else ", ".join(session_ids)

    start_ts = df["timestamp"].min()
    end_ts = df["timestamp"].max()
    duration_s = float((end_ts - start_ts).total_seconds())

    dt_list: list[float] = []
    for _, group in df.groupby("session_id", sort=False):
        diffs = group["timestamp"].diff().dt.total_seconds().dropna()
        positive = diffs[diffs > 0]
        if not positive.empty:
            dt_list.extend(positive.tolist())
    median_dt_s = float(np.median(dt_list)) if dt_list else 0.0

    zone_stats: dict[str, dict[str, Any]] = {}
    for col in ("zone1_temp_C", "zone2_temp_C", "zone3_temp_C"):
        if col not in df.columns:
            zone_stats[col] = {
                "available": False,
                "count": 0,
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
            }
            continue
        valid = pd.to_numeric(df[col], errors="coerce").dropna()
        count = int(len(valid))
        if count == 0:
            zone_stats[col] = {
                "available": False,
                "count": 0,
                "min": None,
                "max": None,
                "mean": None,
                "std": None,
            }
        else:
            zone_stats[col] = {
                "available": True,
                "count": count,
                "min": float(valid.min()),
                "max": float(valid.max()),
                "mean": float(valid.mean()),
                "std": float(valid.std(ddof=1)) if count > 1 else 0.0,
            }

    return {
        "row_count": int(len(df)),
        "session_id": session_label,
        "start_time": start_ts.isoformat() if pd.notna(start_ts) else None,
        "end_time": end_ts.isoformat() if pd.notna(end_ts) else None,
        "duration_s": duration_s,
        "median_dt_s": median_dt_s,
        "zone1_temp_C": zone_stats["zone1_temp_C"],
        "zone2_temp_C": zone_stats["zone2_temp_C"],
        "zone3_temp_C": zone_stats["zone3_temp_C"],
    }


def _humanize_session_name(stem: str) -> str:
    parts = stem.split("_")
    if len(parts) >= 2 and parts[0] == "session":
        sid = f"Session {parts[1]}"
        desc = " ".join(p.capitalize() for p in parts[2:])
        return f"{sid} — {desc}" if desc else sid
    return stem.replace("_", " ").title()


def list_available_sessions(project_root: Path | None = None) -> list[SessionCatalogEntry]:
    """Return selectable sessions starting with primary field log session_04 (1).csv."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    real_path = root / REAL_SESSION_PATH.name if project_root is not None else REAL_SESSION_PATH
    sessions_dir = root / "data" / "sessions" if project_root is not None else SESSIONS_DIR

    catalog: list[SessionCatalogEntry] = []
    if real_path.exists():
        catalog.append(
            SessionCatalogEntry(
                key="session_04",
                label="Session 04 — Recorded ESP32 Field Log (Primary)",
                description=(
                    "165-reading ESP32 field recording (Zones 1 & 2 populated, "
                    "Zone 3 unrecorded, Zone 2 burning excursion)."
                ),
                path=real_path,
                is_primary_field_log=True,
            )
        )

    if sessions_dir.exists():
        for csv_path in sorted(sessions_dir.glob("*.csv")):
            stem = csv_path.stem
            parts = stem.split("_")
            key = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 and parts[0] == "session" else stem
            catalog.append(
                SessionCatalogEntry(
                    key=key,
                    label=_humanize_session_name(stem),
                    description=f"SS09 SLIM operating log ({csv_path.name}).",
                    path=csv_path,
                    is_primary_field_log=False,
                )
            )

    return catalog
