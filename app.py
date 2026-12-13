"""Streamlit Monitoring Dashboard for the Sunshine Industries SS09 SLIM Chapati Machine."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chapati_monitor.cpu_limit import MAX_CPU_CORES, enforce_cpu_limit  # noqa: E402

# Enforce strict <= 2 CPU core cap before importing scientific, plotting, or UI libraries.
enforce_cpu_limit(MAX_CPU_CORES)

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from chapati_monitor.alerts import build_alert_history, summarize_session_alerts  # noqa: E402
from chapati_monitor.config import (  # noqa: E402
    DEFAULT_OPERATING_CONTEXT,
    KNOB_BOUNDS,
    QUALITY_CLASSES,
    REPORTS_DIR,
    SUPPLY_VOLTAGE_BOUNDS,
    ZONE_LIMITS,
    ZONE3_DISPLAY_NAME,
)
from chapati_monitor.data_loader import (  # noqa: E402
    compute_session_statistics,
    list_available_sessions,
    load_report_context,
    load_session_csv,
)
from chapati_monitor.ml_pipeline import predict_anomalies, predict_quality  # noqa: E402

st.set_page_config(page_title="SS09 SLIM Temperature Monitoring", layout="wide")


@st.cache_data(show_spinner=False)
def _cached_report_context() -> dict[str, Any]:
    return load_report_context()


@st.cache_data(show_spinner=False)
def _cached_evaluation_metrics() -> dict[str, Any] | None:
    metrics_path = REPORTS_DIR / "evaluation_metrics.json"
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _cached_load_session_file(path_str: str) -> pd.DataFrame:
    return load_session_csv(Path(path_str))


def _format_duration(seconds: float) -> str:
    total_s = max(0, int(round(seconds)))
    mins, secs = divmod(total_s, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"


def _build_zone_timeseries_figure(
    df_view: pd.DataFrame,
    if_results: pd.DataFrame,
    zone_col: str,
    zone_title: str,
    normal_min: float | None = None,
    normal_max: float | None = None,
    burning_threshold: float | None = None,
    line_color: str = "#1d4ed8",
) -> go.Figure:
    fig = go.Figure()

    if normal_min is not None and normal_max is not None:
        fig.add_hrect(
            y0=normal_min,
            y1=normal_max,
            fillcolor="rgba(34, 197, 94, 0.14)",
            line_width=0,
            annotation_text=f"Normal Range ({normal_min:.1f}–{normal_max:.1f}°C)",
            annotation_position="top left",
        )

    if burning_threshold is not None:
        fig.add_hline(
            y=burning_threshold,
            line_dash="dash",
            line_color="#dc2626",
            line_width=2,
            annotation_text=f"Burning Threshold ({burning_threshold:.1f}°C)",
            annotation_position="top right",
        )

    fig.add_trace(
        go.Scatter(
            x=df_view["timestamp"],
            y=df_view[zone_col],
            mode="lines+markers",
            name="Temperature (°C)",
            line={"color": line_color, "width": 2},
            marker={"size": 4},
        )
    )

    if not if_results.empty and "is_anomaly" in if_results.columns:
        anomaly_mask = if_results["is_anomaly"].to_numpy(dtype=bool) & df_view[zone_col].notna().to_numpy()
        if anomaly_mask.any():
            anom_df = df_view.loc[anomaly_mask]
            fig.add_trace(
                go.Scatter(
                    x=anom_df["timestamp"],
                    y=anom_df[zone_col],
                    mode="markers",
                    name="IF Anomaly Flag",
                    marker={
                        "color": "#f97316",
                        "size": 9,
                        "symbol": "diamond-open",
                        "line": {"width": 2, "color": "#c2410c"},
                    },
                )
            )

    fig.update_layout(
        title=zone_title,
        xaxis_title="Timestamp",
        yaxis_title="Temperature (°C)",
        height=340,
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        hovermode="x unified",
    )
    return fig


def _build_quality_probability_figure(probabilities: dict[str, float]) -> go.Figure:
    classes = list(QUALITY_CLASSES)
    values = [float(probabilities.get(cls, 0.0)) * 100.0 for cls in classes]
    color_map = {
        "Good": "#16a34a",
        "Pale": "#eab308",
        "Slightly burnt": "#f97316",
        "Burnt": "#dc2626",
        "Dropped": "#64748b",
    }
    colors = [color_map.get(cls, "#2563eb") for cls in classes]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=classes,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Chapati Quality Class Probabilities",
        xaxis_title="Probability (%)",
        yaxis_title="Quality Class",
        xaxis={"range": [0, 112]},
        yaxis={"categoryorder": "array", "categoryarray": list(reversed(classes))},
        height=260,
        margin={"l": 10, "r": 25, "t": 42, "b": 20},
    )
    return fig


def _render_severity_callout(
    overall_severity: str,
    z1_eval: dict[str, Any],
    z2_eval: dict[str, Any],
    sensor_flags: str,
) -> None:
    details = (
        f"**Zone 1:** {z1_eval['message']}  \n"
        f"**Zone 2:** {z2_eval['message']}  \n"
        f"**Sensor Status Flag:** `{sensor_flags}`"
    )
    if overall_severity == "Burning Alert":
        st.error(f"**BURNING ALERT ACTIVE**  \n{details}")
    elif overall_severity == "Warning":
        st.warning(f"**TEMPERATURE / SENSOR WARNING**  \n{details}")
    elif overall_severity == "Normal":
        st.success(f"**NORMAL OPERATING BAND**  \n{details}")
    else:
        st.info(f"**NO TEMPERATURE DATA**  \n{details}")


def main() -> None:
    report_context = _cached_report_context()
    eval_metrics = _cached_evaluation_metrics()

    st.title("SS09 SLIM IoT Temperature Monitoring Dashboard")
    st.caption(
        f"{report_context.get('machine_model', 'Sunshine Industries SS09 SLIM')} — "
        f"{report_context.get('institution', 'NIT Jalandhar')}"
    )
    st.info(
        "**Monitoring-Only Architecture:** This system monitors thermocouple temperatures, "
        "records rule-based alerts, and predicts thermal anomalies and chapati quality in an "
        "advisory capacity only. It does **not** control LPG gas valves, heaters, electrical "
        "circuits, or conveyor speed."
    )

    sessions = list_available_sessions(PROJECT_ROOT)
    if not sessions:
        st.error("No machine operating sessions were found in the workspace.")
        st.stop()

    default_idx = next(
        (idx for idx, entry in enumerate(sessions) if entry.key == "session_04"),
        0,
    )

    with st.sidebar:
        st.header("Session & Operating Controls")
        selected_idx = st.selectbox(
            "Select Machine Operating Session",
            options=list(range(len(sessions))),
            index=default_idx,
            format_func=lambda idx: sessions[idx].label,
            key="session_selector",
        )
        selected_entry = sessions[selected_idx]
        st.caption(selected_entry.description)

        uploaded_file = st.file_uploader("Upload Session CSV", type=["csv"])

        st.divider()
        st.subheader("Manual Operating Context")
        st.caption(
            "Applied automatically when viewing raw ESP32 logs that omit manual gas valve "
            "or supply voltage columns."
        )
        supply_voltage = st.slider(
            "Supply Voltage (V)",
            min_value=float(SUPPLY_VOLTAGE_BOUNDS[0]),
            max_value=float(SUPPLY_VOLTAGE_BOUNDS[1]),
            value=float(DEFAULT_OPERATING_CONTEXT["supply_voltage_V"]),
            step=1.0,
            key="supply_voltage_slider",
        )
        knob_upper = st.slider(
            "Upper Gas Valve",
            min_value=float(KNOB_BOUNDS[0]),
            max_value=float(KNOB_BOUNDS[1]),
            value=float(DEFAULT_OPERATING_CONTEXT["knob_upper"]),
            step=0.05,
            key="knob_upper_slider",
        )
        knob_middle = st.slider(
            "Middle Gas Valve",
            min_value=float(KNOB_BOUNDS[0]),
            max_value=float(KNOB_BOUNDS[1]),
            value=float(DEFAULT_OPERATING_CONTEXT["knob_middle"]),
            step=0.05,
            key="knob_middle_slider",
        )
        knob_lower = st.slider(
            "Lower Gas Valve",
            min_value=float(KNOB_BOUNDS[0]),
            max_value=float(KNOB_BOUNDS[1]),
            value=float(DEFAULT_OPERATING_CONTEXT["knob_lower"]),
            step=0.05,
            key="knob_lower_slider",
        )

    operating_context = {
        "supply_voltage_V": float(supply_voltage),
        "knob_upper": float(knob_upper),
        "knob_middle": float(knob_middle),
        "knob_lower": float(knob_lower),
    }

    df: pd.DataFrame | None = None
    active_source_label = selected_entry.label
    active_session_key = selected_entry.key
    upload_error_msg: str | None = None

    if uploaded_file is not None:
        try:
            df = load_session_csv(uploaded_file, fallback_session_id="uploaded_session")
            active_source_label = f"Uploaded CSV ({uploaded_file.name})"
            active_session_key = f"uploaded_{uploaded_file.name}"
        except Exception as exc:
            upload_error_msg = f"Invalid uploaded CSV ({uploaded_file.name}): {exc}"

    if upload_error_msg is not None:
        st.error(upload_error_msg)

    if df is None:
        try:
            df = _cached_load_session_file(str(selected_entry.path))
        except Exception as exc:
            st.error(f"Failed to load session CSV ({selected_entry.path.name}): {exc}")
            st.stop()

    n_rows = len(df)
    session_marker = f"{active_session_key}:{n_rows}"
    if st.session_state.get("_active_session_marker") != session_marker:
        st.session_state["_active_session_marker"] = session_marker
        if n_rows > 1:
            st.session_state["obs_idx"] = n_rows - 1

    with st.sidebar:
        st.divider()
        st.subheader("Observation Playback Window")
        if n_rows <= 1:
            obs_idx = 0
            st.caption(f"Showing observation 1 of {n_rows} (single-reading session).")
        else:
            if "obs_idx" not in st.session_state or int(st.session_state["obs_idx"]) >= n_rows:
                st.session_state["obs_idx"] = n_rows - 1
            elif int(st.session_state["obs_idx"]) < 0:
                st.session_state["obs_idx"] = 0
            obs_idx = st.slider(
                "Observation Index",
                min_value=0,
                max_value=n_rows - 1,
                step=1,
                key="obs_idx",
            )
            obs_idx = max(0, min(int(obs_idx), n_rows - 1))
            st.caption(f"Showing readings 1 to {obs_idx + 1} of {n_rows}.")

    df_view = df.iloc[: obs_idx + 1].copy()

    alert_summary = summarize_session_alerts(df_view)
    stats = compute_session_statistics(df_view)
    if_results = predict_anomalies(df_view)
    rf_results = predict_quality(df_view, operating_context=operating_context)
    alert_history_df = build_alert_history(df_view)

    latest_row = df_view.iloc[-1]
    latest_ts = latest_row["timestamp"]
    latest_ts_str = latest_ts.isoformat() if pd.notna(latest_ts) else "N/A"
    latest_state = (
        str(latest_row["machine_state"])
        if "machine_state" in df_view.columns and pd.notna(latest_row.get("machine_state"))
        else "recorded"
    )

    st.caption(
        f"**Active Session:** {active_source_label} (`{stats['session_id']}`) | "
        f"**Window:** {obs_idx + 1}/{n_rows} readings | "
        f"**Latest Timestamp:** `{latest_ts_str}` | **State:** `{latest_state}`"
    )

    # 1. Current Zone Metrics & Rule-Based Status
    st.subheader("Current Zone Temperatures & Rule-Based Alert Status")
    z1_eval = alert_summary["latest_zone1"]
    z2_eval = alert_summary["latest_zone2"]

    z1_val = f"{z1_eval['temperature_C']:.2f} °C" if z1_eval["temperature_C"] is not None else "No Data"
    z2_val = f"{z2_eval['temperature_C']:.2f} °C" if z2_eval["temperature_C"] is not None else "No Data"

    z3_latest_raw = latest_row.get("zone3_temp_C")
    if z3_latest_raw is not None and pd.notna(z3_latest_raw):
        z3_val = f"{float(z3_latest_raw):.2f} °C"
        z3_delta = "Lower wire-mesh sensor active"
    else:
        z3_val = "Not recorded"
        z3_delta = "Zone 3 channel absent in log"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Zone 1 (Upper Conveyor)",
        z1_val,
        f"{z1_eval['severity']} (39.5–135.5°C)",
    )
    col2.metric(
        "Zone 2 (Middle Conveyor)",
        z2_val,
        f"{z2_eval['severity']} (25.0–56.5°C)",
    )
    col3.metric(
        "Zone 3 (Lower Wire-Mesh)",
        z3_val,
        z3_delta,
    )
    col4.metric(
        "Overall Alert Status",
        alert_summary["latest_overall_severity"],
        f"Peak: {alert_summary['peak_severity']} | Events: {alert_summary['total_alert_events']}",
    )

    _render_severity_callout(
        overall_severity=alert_summary["latest_overall_severity"],
        z1_eval=z1_eval,
        z2_eval=z2_eval,
        sensor_flags=alert_summary["latest_status_flags"],
    )

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Normal Readings", str(alert_summary["normal_count"]))
    b2.metric("Warning Readings", str(alert_summary["warning_count"]))
    b3.metric("Burning Alert Readings", str(alert_summary["burning_alert_count"]))
    b4.metric("Sensor Fault Flags", str(alert_summary["sensor_fault_count"]))

    # 2. Time-Series Temperature Graphs (Plotly)
    st.subheader("Time-Series Temperature Trends & Provisional Limit Bands")
    z1_limit = ZONE_LIMITS["zone1"]
    z2_limit = ZONE_LIMITS["zone2"]

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_z1 = _build_zone_timeseries_figure(
            df_view=df_view,
            if_results=if_results,
            zone_col=z1_limit.column,
            zone_title=f"{z1_limit.display_name} — Temperature vs Time",
            normal_min=z1_limit.normal_min,
            normal_max=z1_limit.normal_max,
            burning_threshold=z1_limit.burning_threshold,
            line_color="#1d4ed8",
        )
        st.plotly_chart(fig_z1, width="stretch")

    with chart_col2:
        fig_z2 = _build_zone_timeseries_figure(
            df_view=df_view,
            if_results=if_results,
            zone_col=z2_limit.column,
            zone_title=f"{z2_limit.display_name} — Temperature vs Time",
            normal_min=z2_limit.normal_min,
            normal_max=z2_limit.normal_max,
            burning_threshold=z2_limit.burning_threshold,
            line_color="#0f766e",
        )
        st.plotly_chart(fig_z2, width="stretch")

    if stats["zone3_temp_C"]["available"]:
        fig_z3 = _build_zone_timeseries_figure(
            df_view=df_view,
            if_results=if_results,
            zone_col="zone3_temp_C",
            zone_title=f"{ZONE3_DISPLAY_NAME} — Temperature vs Time",
            normal_min=None,
            normal_max=None,
            burning_threshold=None,
            line_color="#7c3aed",
        )
        st.plotly_chart(fig_z3, width="stretch")
    else:
        st.info(
            f"{ZONE3_DISPLAY_NAME} readings were not recorded in this session; "
            "Zone 1 and Zone 2 monitoring, rule alerts, and ML predictions remain active."
        )

    # 3. ML Anomaly Detection & Chapati-Quality Prediction
    st.subheader("Machine Learning Diagnostics & Chapati-Quality Prediction")
    ml_col1, ml_col2 = st.columns(2)

    with ml_col1:
        st.markdown("#### Isolation Forest — Thermal Pattern Anomaly Detection")
        latest_is_anom = bool(if_results["is_anomaly"].iloc[-1])
        latest_if_score = float(if_results["if_score"].iloc[-1])
        flagged_count = int(if_results["is_anomaly"].sum())
        flagged_pct = (100.0 * flagged_count / len(if_results)) if len(if_results) > 0 else 0.0
        mean_if_score = float(if_results["if_score"].mean())

        if latest_is_anom:
            st.warning("**Latest ML Status:** Anomaly Detected")
        else:
            st.success("**Latest ML Status:** Normal Pattern")

        if_m1, if_m2, if_m3 = st.columns(3)
        if_m1.metric("Latest Anomaly Score", f"{latest_if_score:.4f}")
        if_m2.metric("Flagged Readings", f"{flagged_count} / {len(if_results)}")
        if_m3.metric("Flagged Rate", f"{flagged_pct:.1f}%")
        st.caption(
            f"Mean window decision score: `{mean_if_score:.4f}` "
            "(scores below 0 indicate unusual thermal dynamics relative to calibrated normal runs)."
        )

    with ml_col2:
        st.markdown("#### Random Forest — Chapati Quality Prediction")
        latest_quality = rf_results["latest_prediction"]
        latest_probs = rf_results["latest_probabilities"]
        latest_conf = float(latest_probs.get(latest_quality, 0.0)) * 100.0

        rf_m1, rf_m2 = st.columns(2)
        rf_m1.metric("Predicted Chapati Quality", latest_quality)
        rf_m2.metric("Prediction Confidence", f"{latest_conf:.1f}%")

        fig_prob = _build_quality_probability_figure(latest_probs)
        st.plotly_chart(fig_prob, width="stretch")

        prob_summary = " | ".join(
            f"{cls}: {latest_probs.get(cls, 0.0) * 100:.1f}%" for cls in QUALITY_CLASSES
        )
        st.caption(f"**Class Probabilities:** {prob_summary}")

        imputed = rf_results.get("imputed_features", [])
        if imputed:
            st.info(
                "Operating context values applied for unrecorded log columns "
                f"(`{', '.join(imputed)}`) using sidebar controls and calibration medians."
            )

    # 4. Session Statistics
    st.subheader("Session Statistics")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Readings", str(stats["row_count"]))
    s2.metric("Elapsed Duration", _format_duration(stats["duration_s"]))
    s3.metric("Median Interval", f"{stats['median_dt_s']:.1f} s")
    s4.metric("Session ID", stats["session_id"] or "N/A")

    zone_stat_rows = []
    for col_key, label in (
        ("zone1_temp_C", ZONE_LIMITS["zone1"].display_name),
        ("zone2_temp_C", ZONE_LIMITS["zone2"].display_name),
        ("zone3_temp_C", ZONE3_DISPLAY_NAME),
    ):
        zs = stats[col_key]
        if zs["available"]:
            zone_stat_rows.append(
                {
                    "Zone": label,
                    "Valid Readings": str(zs["count"]),
                    "Minimum (°C)": f"{zs['min']:.2f}",
                    "Maximum (°C)": f"{zs['max']:.2f}",
                    "Average (°C)": f"{zs['mean']:.2f}",
                    "Std Dev (°C)": f"{zs['std']:.2f}",
                }
            )
        else:
            zone_stat_rows.append(
                {
                    "Zone": label,
                    "Valid Readings": "0",
                    "Minimum (°C)": "Not recorded",
                    "Maximum (°C)": "Not recorded",
                    "Average (°C)": "Not recorded",
                    "Std Dev (°C)": "Not recorded",
                }
            )
    st.dataframe(pd.DataFrame(zone_stat_rows), width="stretch", hide_index=True)

    # 5. Alert History Log & Export
    st.subheader("Alert History Log & Data Export")
    dl_col1, dl_col2 = st.columns([3, 1])
    with dl_col1:
        severity_filter = st.multiselect(
            "Filter Alert Severities",
            options=["Burning Alert", "Warning"],
            default=["Burning Alert", "Warning"],
            key="alert_severity_filter",
        )
    with dl_col2:
        csv_bytes = df_view.to_csv(index=False).encode("utf-8")
        safe_sid = (stats["session_id"] or "session").replace(" ", "_")
        st.download_button(
            label="Download Session CSV",
            data=csv_bytes,
            file_name=f"{safe_sid}_monitoring_log.csv",
            mime="text/csv",
            width="stretch",
        )

    if alert_history_df.empty:
        st.success("No Warning or Burning Alert events recorded in the current observation window.")
    else:
        filtered_alerts = alert_history_df.loc[
            alert_history_df["severity"].isin(severity_filter)
        ].copy()
        if filtered_alerts.empty:
            st.info("No alert events match the selected severity filter.")
        else:
            display_cols = ["timestamp", "zone", "temperature_C", "severity", "message"]
            st.dataframe(
                filtered_alerts[display_cols],
                width="stretch",
                hide_index=True,
            )

    # 6. Model Performance & Machine Reference Section
    st.subheader("Model Evaluation Summary & SS09 SLIM Reference")
    ref_col1, ref_col2 = st.columns(2)

    with ref_col1:
        st.markdown("#### Held-Out Model Evaluation Metrics")
        if eval_metrics is None:
            st.info("Model evaluation metrics file was not found in `reports/evaluation_metrics.json`.")
        else:
            if_m = eval_metrics["isolation_forest"]
            rf_m = eval_metrics["random_forest"]
            cpu_m = eval_metrics["cpu_limit"]

            m_c1, m_c2, m_c3 = st.columns(3)
            m_c1.metric("IF ROC-AUC", f"{if_m['roc_auc']:.4f}")
            m_c2.metric("RF Accuracy", f"{rf_m['accuracy'] * 100:.2f}%")
            m_c3.metric("RF Macro-F1", f"{rf_m['macro_f1']:.4f}")

            st.caption(
                f"CPU Core Cap: `{cpu_m['max_cores']}` cores | "
                f"IF Normal Flag Rate: `{if_m['normal_flagged_rate'] * 100:.2f}%` vs "
                f"Anomaly Flag Rate: `{if_m['anomaly_flagged_rate'] * 100:.2f}%` | "
                f"Majority-Class Baseline Accuracy: `{rf_m['baseline_accuracy'] * 100:.1f}%`"
            )

            per_class_rows = []
            for cls in QUALITY_CLASSES:
                cls_stats = rf_m["per_class_metrics"].get(cls, {})
                per_class_rows.append(
                    {
                        "Quality Class": cls,
                        "Precision": round(float(cls_stats.get("precision", 0.0)), 4),
                        "Recall": round(float(cls_stats.get("recall", 0.0)), 4),
                        "F1-Score": round(float(cls_stats.get("f1", 0.0)), 4),
                        "Support": int(cls_stats.get("support", 0)),
                    }
                )
            st.dataframe(pd.DataFrame(per_class_rows), width="stretch", hide_index=True)

    with ref_col2:
        st.markdown("#### Sunshine Industries SS09 SLIM Specifications")
        spec_rows = [
            {"Parameter": "Machine Model", "Specification": str(report_context.get("machine_model"))},
            {
                "Parameter": "Rated / Observed Throughput",
                "Specification": (
                    f"{report_context.get('rated_capacity_chapatis_per_hr')} rated / "
                    f"{report_context.get('observed_capacity_chapatis_per_hr')} observed chapatis/hr"
                ),
            },
            {
                "Parameter": "Energy Ratings",
                "Specification": (
                    f"LPG {report_context.get('rated_lpg_kg_per_hr')}, "
                    f"Electricity {report_context.get('rated_electricity_kw')} kW"
                ),
            },
            {
                "Parameter": "Observed Supply Voltage",
                "Specification": str(report_context.get("observed_supply_voltage_range_V")),
            },
            {
                "Parameter": "Sensors & ADC",
                "Specification": (
                    f"{report_context.get('thermocouple_type')} thermocouples + "
                    f"{report_context.get('adc_converter')}"
                ),
            },
            {
                "Parameter": "IoT Controller",
                "Specification": str(report_context.get("controller")),
            },
            {
                "Parameter": "Zone 1 Provisional Limits",
                "Specification": "Normal 39.5–135.5°C | Burning >= 173.0°C",
            },
            {
                "Parameter": "Zone 2 Provisional Limits",
                "Specification": "Normal 25.0–56.5°C | Burning >= 158.0°C",
            },
            {
                "Parameter": "Core Prototype Cost",
                "Specification": (
                    f"Rs {report_context.get('prototype_core_cost_inr')} "
                    f"(Rs {report_context.get('prototype_contingency_cost_inr')} with 10% contingency)"
                ),
            },
        ]
        st.dataframe(pd.DataFrame(spec_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
