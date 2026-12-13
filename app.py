"""Dark SCADA Monitoring Dashboard for the Sunshine Industries SS09 SLIM Chapati Machine."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chapati_monitor.cpu_limit import MAX_CPU_CORES, enforce_cpu_limit  # noqa: E402

# Enforce strict <= 2 CPU core cap before importing scientific, plotting, or UI libraries.
enforce_cpu_limit(MAX_CPU_CORES)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from chapati_monitor.alerts import (  # noqa: E402
    build_alert_history,
    evaluate_row_alerts,
    summarize_session_alerts,
)
from chapati_monitor.config import (  # noqa: E402
    DEFAULT_OPERATING_CONTEXT,
    KNOB_BOUNDS,
    QUALITY_CLASSES,
    REPORTS_DIR,
    SUPPLY_VOLTAGE_BOUNDS,
    ZONE_LIMITS,
)
from chapati_monitor.data_loader import (  # noqa: E402
    compute_session_statistics,
    list_available_sessions,
    load_report_context,
    load_session_csv,
)
from chapati_monitor.ml_pipeline import predict_anomalies, predict_quality  # noqa: E402
from chapati_monitor.scada_widgets import (  # noqa: E402
    SCADA_DARK_CSS,
    compact_html,
    compute_stability_percent,
    plain_english_quality_advice,
    quality_palette,
    render_alert_feed,
    render_circular_gauge_card,
    render_led_status_bar,
    render_thermometer_card,
    severity_palette,
)

st.set_page_config(
    page_title="SS09 SLIM — Chapati Machine Monitor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

IST = timezone(timedelta(hours=5, minutes=30))

GAS_LEVEL_PRESETS: dict[str, dict[str, float]] = {
    "Low Heat": {"knob_upper": 0.28, "knob_middle": 0.28, "knob_lower": 0.30},
    "Normal Heat": {"knob_upper": 0.50, "knob_middle": 0.50, "knob_lower": 0.50},
    "High Heat": {"knob_upper": 0.72, "knob_middle": 0.70, "knob_lower": 0.66},
    "Maximum Heat": {"knob_upper": 0.88, "knob_middle": 0.86, "knob_lower": 0.82},
}

DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "Normal": {
        "z1": 114.0,
        "z2": 45.0,
        "z3": 74.0,
        "z3_on": True,
        "gas": "Normal Heat",
        "voltage": 235.0,
        "ku": 0.50,
        "km": 0.50,
        "kl": 0.50,
    },
    "Too Cool (Pale)": {
        "z1": 62.0,
        "z2": 27.0,
        "z3": 48.0,
        "z3_on": True,
        "gas": "Low Heat",
        "voltage": 225.0,
        "ku": 0.28,
        "km": 0.28,
        "kl": 0.30,
    },
    "Getting Too Hot": {
        "z1": 152.0,
        "z2": 102.0,
        "z3": 101.0,
        "z3_on": True,
        "gas": "High Heat",
        "voltage": 240.0,
        "ku": 0.72,
        "km": 0.70,
        "kl": 0.66,
    },
    "Burning Risk": {
        "z1": 182.0,
        "z2": 164.0,
        "z3": 128.0,
        "z3_on": True,
        "gas": "Maximum Heat",
        "voltage": 244.0,
        "ku": 0.88,
        "km": 0.86,
        "kl": 0.82,
    },
}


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


def _initial_live_rows() -> list[dict[str, Any]]:
    base_ts = datetime(2026, 12, 13, 12, 0, 0, tzinfo=IST)
    return [
        {
            "timestamp": base_ts - timedelta(seconds=10),
            "session_id": "live_check",
            "zone1_temp_C": 110.5,
            "zone2_temp_C": 43.5,
            "zone3_temp_C": 73.0,
            "status_flags": "OK",
            "knob_upper": 0.50,
            "knob_middle": 0.50,
            "knob_lower": 0.50,
            "supply_voltage_V": 235.0,
            "machine_state": "production",
        },
        {
            "timestamp": base_ts - timedelta(seconds=5),
            "session_id": "live_check",
            "zone1_temp_C": 111.5,
            "zone2_temp_C": 44.0,
            "zone3_temp_C": 73.5,
            "status_flags": "OK",
            "knob_upper": 0.50,
            "knob_middle": 0.50,
            "knob_lower": 0.50,
            "supply_voltage_V": 235.0,
            "machine_state": "production",
        },
        {
            "timestamp": base_ts,
            "session_id": "live_check",
            "zone1_temp_C": 112.0,
            "zone2_temp_C": 44.5,
            "zone3_temp_C": 74.0,
            "status_flags": "OK",
            "knob_upper": 0.50,
            "knob_middle": 0.50,
            "knob_lower": 0.50,
            "supply_voltage_V": 235.0,
            "machine_state": "production",
        },
    ]


def _ensure_live_state() -> None:
    if "live_history" not in st.session_state or not st.session_state["live_history"]:
        st.session_state["live_history"] = _initial_live_rows()

    defaults: dict[str, Any] = {
        "in_z1": 114.0,
        "in_z2": 45.0,
        "in_z3": 74.0,
        "in_z3_on": True,
        "in_gas": "Normal Heat",
        "in_voltage": float(DEFAULT_OPERATING_CONTEXT["supply_voltage_V"]),
        "in_ku": float(DEFAULT_OPERATING_CONTEXT["knob_upper"]),
        "in_km": float(DEFAULT_OPERATING_CONTEXT["knob_middle"]),
        "in_kl": float(DEFAULT_OPERATING_CONTEXT["knob_lower"]),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_preset_callback(preset_name: str) -> None:
    preset = DEMO_PRESETS[preset_name]
    st.session_state["in_z1"] = float(preset["z1"])
    st.session_state["in_z2"] = float(preset["z2"])
    st.session_state["in_z3"] = float(preset["z3"])
    st.session_state["in_z3_on"] = bool(preset["z3_on"])
    st.session_state["in_gas"] = str(preset["gas"])
    st.session_state["in_voltage"] = float(preset["voltage"])
    st.session_state["in_ku"] = float(preset["ku"])
    st.session_state["in_km"] = float(preset["km"])
    st.session_state["in_kl"] = float(preset["kl"])


def _on_gas_preset_change() -> None:
    gas_name = st.session_state.get("in_gas", "Normal Heat")
    vals = GAS_LEVEL_PRESETS.get(gas_name, GAS_LEVEL_PRESETS["Normal Heat"])
    st.session_state["in_ku"] = float(vals["knob_upper"])
    st.session_state["in_km"] = float(vals["knob_middle"])
    st.session_state["in_kl"] = float(vals["knob_lower"])


def _reset_live_history_callback() -> None:
    st.session_state["live_history"] = _initial_live_rows()
    _apply_preset_callback("Normal")


def _build_dataframe_with_rates(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False)
    for col in (
        "zone1_temp_C",
        "zone2_temp_C",
        "zone3_temp_C",
        "knob_upper",
        "knob_middle",
        "knob_lower",
        "supply_voltage_V",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    ts = df["timestamp"]
    df["elapsed_s"] = (ts - ts.iloc[0]).dt.total_seconds().astype("float64")
    dt_s = ts.diff().dt.total_seconds().to_numpy(dtype="float64")
    dt_min = dt_s / 60.0

    for z_col, r_col in (
        ("zone1_temp_C", "zone1_rate_C_per_min"),
        ("zone2_temp_C", "zone2_rate_C_per_min"),
        ("zone3_temp_C", "zone3_rate_C_per_min"),
    ):
        temps = df[z_col].to_numpy(dtype="float64")
        dtemp = df[z_col].diff().to_numpy(dtype="float64")
        valid_rate = (dt_s > 0.0) & np.isfinite(dtemp) & np.isfinite(temps)
        df[r_col] = np.where(
            np.isnan(temps),
            np.nan,
            np.where(valid_rate, dtemp / np.where(dt_min > 0.0, dt_min, 1.0), 0.0),
        )
    return df


def _build_scada_chart(
    df_view: pd.DataFrame,
    if_results: pd.DataFrame,
    zone_col: str,
    title: str,
    normal_min: float | None,
    normal_max: float | None,
    burning_threshold: float | None,
    line_color: str,
) -> go.Figure:
    fig = go.Figure()

    if normal_min is not None and normal_max is not None:
        fig.add_hrect(
            y0=normal_min,
            y1=normal_max,
            fillcolor="rgba(34, 197, 94, 0.14)",
            line_width=0,
            annotation_text=f"Safe Band ({normal_min:.1f}–{normal_max:.1f}°C)",
            annotation_position="top left",
            annotation_font={"color": "#86efac", "size": 10},
        )

    if burning_threshold is not None:
        fig.add_hline(
            y=burning_threshold,
            line_dash="dash",
            line_color="#ef4444",
            line_width=1.8,
            annotation_text=f"Burn Limit ({burning_threshold:.0f}°C)",
            annotation_position="top right",
            annotation_font={"color": "#fca5a5", "size": 10},
        )

    fig.add_trace(
        go.Scatter(
            x=df_view["timestamp"],
            y=df_view[zone_col],
            mode="lines+markers",
            name="Temperature (°C)",
            line={"color": line_color, "width": 2.4},
            marker={"size": 5, "color": line_color},
        )
    )

    if not if_results.empty and "is_anomaly" in if_results.columns:
        anom_mask = (
            if_results["is_anomaly"].to_numpy(dtype=bool)
            & df_view[zone_col].notna().to_numpy()
        )
        if anom_mask.any():
            anom_df = df_view.loc[anom_mask]
            fig.add_trace(
                go.Scatter(
                    x=anom_df["timestamp"],
                    y=anom_df[zone_col],
                    mode="markers",
                    name="Unusual Pattern",
                    marker={
                        "color": "#f97316",
                        "size": 10,
                        "symbol": "diamond-open",
                        "line": {"width": 2, "color": "#fb923c"},
                    },
                )
            )

    fig.update_layout(
        title={"text": title, "font": {"color": "#bae6fd", "size": 13}},
        paper_bgcolor="#09172e",
        plot_bgcolor="#061224",
        font={"color": "#cbd5e1", "size": 11},
        xaxis={
            "gridcolor": "#142c52",
            "zerolinecolor": "#1d3d70",
            "title": "Time",
            "tickformat": "%H:%M:%S",
        },
        yaxis={"gridcolor": "#142c52", "zerolinecolor": "#1d3d70", "title": "Temp (°C)"},
        height=275,
        margin={"l": 40, "r": 16, "t": 42, "b": 30},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {"size": 10},
        },
        hovermode="x unified",
    )
    return fig


def _build_quality_bars_figure(probabilities: dict[str, float]) -> go.Figure:
    classes = list(QUALITY_CLASSES)
    values = [float(probabilities.get(cls, 0.0)) * 100.0 for cls in classes]
    colors = [quality_palette(cls) for cls in classes]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=classes,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont={"color": "#e2e8f0", "size": 11},
        )
    )
    fig.update_layout(
        title={"text": "Chapati Quality Likelihood", "font": {"color": "#bae6fd", "size": 13}},
        paper_bgcolor="#09172e",
        plot_bgcolor="#061224",
        font={"color": "#cbd5e1", "size": 11},
        xaxis={
            "range": [0, 118],
            "gridcolor": "#142c52",
            "title": "Chance (%)",
        },
        yaxis={"categoryorder": "array", "categoryarray": list(reversed(classes))},
        height=230,
        margin={"l": 10, "r": 24, "t": 38, "b": 26},
    )
    return fig


def _build_led_indicators(
    z1_eval: dict[str, Any],
    z2_eval: dict[str, Any],
    overall_severity: str,
    is_anomaly: bool,
    quality_class: str,
) -> list[tuple[str, str, str]]:
    z1_pal = severity_palette(z1_eval["severity"], z1_eval.get("condition", ""))
    z2_pal = severity_palette(z2_eval["severity"], z2_eval.get("condition", ""))

    burn_active = overall_severity == "Burning Alert"
    burn_state = "ALERT" if burn_active else "SAFE"
    burn_color = "#ef4444" if burn_active else "#22c55e"

    ml_state = "UNUSUAL" if is_anomaly else "STEADY"
    ml_color = "#f59e0b" if is_anomaly else "#22c55e"

    q_color = quality_palette(quality_class)
    return [
        ("Zone 1", z1_pal["label"], z1_pal["color"]),
        ("Zone 2", z2_pal["label"], z2_pal["color"]),
        ("Burn Guard", burn_state, burn_color),
        ("ML Pattern", ml_state, ml_color),
        ("Chapati", quality_class, q_color),
    ]


def _render_scada_workspace(
    df_timeline: pd.DataFrame,
    operating_context: dict[str, float],
    latest_eval_override: dict[str, Any] | None = None,
    latest_if_override: dict[str, Any] | None = None,
    latest_rf_override: dict[str, Any] | None = None,
) -> None:
    """Render the unified dark SCADA layout (gauges + charts + alerts + table)."""
    alert_summary = summarize_session_alerts(df_timeline)
    stats = compute_session_statistics(df_timeline)
    if_results = predict_anomalies(df_timeline)
    rf_results = predict_quality(df_timeline, operating_context=operating_context)
    alert_history_df = build_alert_history(df_timeline)

    if latest_eval_override is not None:
        z1_eval = latest_eval_override["zone1"]
        z2_eval = latest_eval_override["zone2"]
        overall_sev = latest_eval_override["overall_severity"]
    else:
        z1_eval = alert_summary["latest_zone1"]
        z2_eval = alert_summary["latest_zone2"]
        overall_sev = alert_summary["latest_overall_severity"]

    if latest_if_override is not None:
        latest_is_anom = bool(latest_if_override["is_anomaly"])
        latest_if_score = float(latest_if_override["if_score"])
    else:
        latest_is_anom = bool(if_results["is_anomaly"].iloc[-1])
        latest_if_score = float(if_results["if_score"].iloc[-1])

    if latest_rf_override is not None:
        latest_quality = str(latest_rf_override["latest_prediction"])
        latest_probs = dict(latest_rf_override["latest_probabilities"])
    else:
        latest_quality = str(rf_results["latest_prediction"])
        latest_probs = dict(rf_results["latest_probabilities"])

    latest_conf = float(latest_probs.get(latest_quality, 0.0)) * 100.0
    stability_pct = compute_stability_percent(latest_if_score)
    q_color = quality_palette(latest_quality)
    ml_color = "#f59e0b" if latest_is_anom else "#22c55e"
    ml_label = "Unusual" if latest_is_anom else "Steady"
    ml_sub = f"{stability_pct}% Stability"
    ml_foot = (
        "ML Isolation Forest: Unusual temperature behaviour detected."
        if latest_is_anom
        else "ML Isolation Forest: Heating matches normal operating pattern."
    )
    rf_foot = (
        f"ML Random Forest predicts {latest_quality} chapati quality "
        f"({latest_conf:.0f}% confidence)."
    )

    advice = plain_english_quality_advice(latest_quality, z1_eval, z2_eval, latest_is_anom)

    left_col, right_col = st.columns([1.05, 1.45], gap="medium")

    with left_col:
        z1_limit = ZONE_LIMITS["zone1"]
        z2_limit = ZONE_LIMITS["zone2"]

        g_top1, g_top2 = st.columns(2)
        with g_top1:
            st.markdown(
                render_thermometer_card(
                    title="Zone 1 Temperature",
                    subtitle="Upper Conveyor",
                    temp_c=z1_eval["temperature_C"],
                    severity=z1_eval["severity"],
                    condition=z1_eval.get("condition", ""),
                    normal_min=z1_limit.normal_min,
                    normal_max=z1_limit.normal_max,
                    burning_threshold=z1_limit.burning_threshold,
                ),
                unsafe_allow_html=True,
            )
        with g_top2:
            st.markdown(
                render_circular_gauge_card(
                    title="Chapati Quality",
                    subtitle="Random Forest",
                    center_primary=latest_quality,
                    center_secondary=f"{latest_conf:.0f}% Likely",
                    pct=latest_conf,
                    ring_color=q_color,
                    footer_text=rf_foot,
                ),
                unsafe_allow_html=True,
            )

        g_bot1, g_bot2 = st.columns(2)
        with g_bot1:
            st.markdown(
                render_thermometer_card(
                    title="Zone 2 Temperature",
                    subtitle="Middle Conveyor",
                    temp_c=z2_eval["temperature_C"],
                    severity=z2_eval["severity"],
                    condition=z2_eval.get("condition", ""),
                    normal_min=z2_limit.normal_min,
                    normal_max=z2_limit.normal_max,
                    burning_threshold=z2_limit.burning_threshold,
                ),
                unsafe_allow_html=True,
            )
        with g_bot2:
            st.markdown(
                render_circular_gauge_card(
                    title="Pattern Check",
                    subtitle="Isolation Forest",
                    center_primary=ml_label,
                    center_secondary=ml_sub,
                    pct=stability_pct,
                    ring_color=ml_color,
                    footer_text=ml_foot,
                ),
                unsafe_allow_html=True,
            )

        indicators = _build_led_indicators(
            z1_eval=z1_eval,
            z2_eval=z2_eval,
            overall_severity=overall_sev,
            is_anomaly=latest_is_anom,
            quality_class=latest_quality,
        )
        st.markdown(render_led_status_bar(indicators), unsafe_allow_html=True)

        if overall_sev == "Burning Alert":
            st.error(f"**Operator Action:** {advice}")
        elif overall_sev == "Warning" or latest_is_anom:
            st.warning(f"**Operator Action:** {advice}")
        else:
            st.success(f"**Operator Action:** {advice}")

    with right_col:
        z1_limit = ZONE_LIMITS["zone1"]
        z2_limit = ZONE_LIMITS["zone2"]

        c1, c2 = st.columns(2)
        with c1:
            fig_z1 = _build_scada_chart(
                df_view=df_timeline,
                if_results=if_results,
                zone_col=z1_limit.column,
                title="Zone 1 Temp Over Time",
                normal_min=z1_limit.normal_min,
                normal_max=z1_limit.normal_max,
                burning_threshold=z1_limit.burning_threshold,
                line_color="#4ade80",
            )
            st.plotly_chart(fig_z1, width="stretch")

        with c2:
            fig_z2 = _build_scada_chart(
                df_view=df_timeline,
                if_results=if_results,
                zone_col=z2_limit.column,
                title="Zone 2 Temp Over Time",
                normal_min=z2_limit.normal_min,
                normal_max=z2_limit.normal_max,
                burning_threshold=z2_limit.burning_threshold,
                line_color="#38bdf8",
            )
            st.plotly_chart(fig_z2, width="stretch")

        m1, m2 = st.columns(2)
        with m1:
            recent_alerts: list[dict[str, Any]] = []
            if not alert_history_df.empty:
                tail_alerts = alert_history_df.iloc[::-1].head(4)
                for _, a_row in tail_alerts.iterrows():
                    ts_val = a_row["timestamp"]
                    ts_str = (
                        pd.Timestamp(ts_val).strftime("%H:%M:%S")
                        if pd.notna(ts_val)
                        else "--:--:--"
                    )
                    recent_alerts.append(
                        {
                            "severity": a_row["severity"],
                            "zone": a_row["zone"],
                            "message": a_row["message"],
                            "time_label": ts_str,
                        }
                    )
            st.markdown(render_alert_feed(recent_alerts), unsafe_allow_html=True)

        with m2:
            st.plotly_chart(_build_quality_bars_figure(latest_probs), width="stretch")

        # Compact stats bar (Min / Max / Average)
        z1_s = stats["zone1_temp_C"]
        z2_s = stats["zone2_temp_C"]
        z1_avg_str = f"{z1_s['mean']:.1f}°C" if z1_s["available"] else "--"
        z1_mm_str = (
            f"{z1_s['min']:.1f}–{z1_s['max']:.1f}°C" if z1_s["available"] else "--"
        )
        z2_avg_str = f"{z2_s['mean']:.1f}°C" if z2_s["available"] else "--"
        z2_mm_str = (
            f"{z2_s['min']:.1f}–{z2_s['max']:.1f}°C" if z2_s["available"] else "--"
        )

        stat_strip_html = compact_html(
            f"""
            <div class="scada-stat-strip">
              <div class="scada-stat-box">
                <div class="scada-stat-label">Zone 1 Avg (Min–Max)</div>
                <div class="scada-stat-num">{z1_avg_str} ({z1_mm_str})</div>
              </div>
              <div class="scada-stat-box">
                <div class="scada-stat-label">Zone 2 Avg (Min–Max)</div>
                <div class="scada-stat-num">{z2_avg_str} ({z2_mm_str})</div>
              </div>
              <div class="scada-stat-box">
                <div class="scada-stat-label">Readings Shown</div>
                <div class="scada-stat-num">{stats['row_count']}</div>
              </div>
              <div class="scada-stat-box">
                <div class="scada-stat-label">Warnings / Burning</div>
                <div class="scada-stat-num">{alert_summary['warning_count']} / {alert_summary['burning_alert_count']}</div>
              </div>
            </div>
            """
        )
        st.markdown(stat_strip_html, unsafe_allow_html=True)

        # Clean Recent Readings & Predictions Table
        recent_rows: list[dict[str, Any]] = []
        rf_all = rf_results["per_row_predictions"]
        for pos in range(len(df_timeline) - 1, max(-1, len(df_timeline) - 9), -1):
            row = df_timeline.iloc[pos]
            ev = evaluate_row_alerts(row.to_dict())
            is_anom = bool(if_results["is_anomaly"].iloc[pos])
            z3_val = row.get("zone3_temp_C")
            ts_val = row.get("timestamp")
            recent_rows.append(
                {
                    "Time": (
                        pd.Timestamp(ts_val).strftime("%H:%M:%S")
                        if pd.notna(ts_val)
                        else "--"
                    ),
                    "Zone 1 (°C)": (
                        f"{float(row['zone1_temp_C']):.1f}"
                        if pd.notna(row.get("zone1_temp_C"))
                        else "--"
                    ),
                    "Zone 2 (°C)": (
                        f"{float(row['zone2_temp_C']):.1f}"
                        if pd.notna(row.get("zone2_temp_C"))
                        else "--"
                    ),
                    "Zone 3 (°C)": (
                        f"{float(z3_val):.1f}" if pd.notna(z3_val) else "Not recorded"
                    ),
                    "Alert Status": ev["overall_severity"],
                    "ML Pattern": "Unusual" if is_anom else "Steady",
                    "Predicted Quality": rf_all[pos] if pos < len(rf_all) else latest_quality,
                }
            )
        st.dataframe(pd.DataFrame(recent_rows), width="stretch", hide_index=True)


def _render_live_single_reading_view() -> None:
    _ensure_live_state()

    with st.container(border=True):
        st.markdown("##### Enter One Machine Reading (Instant ML & Safety Check)")
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.button(
            "Normal",
            width="stretch",
            on_click=_apply_preset_callback,
            args=("Normal",),
        )
        p2.button(
            "Too Cool (Pale)",
            width="stretch",
            on_click=_apply_preset_callback,
            args=("Too Cool (Pale)",),
        )
        p3.button(
            "Getting Too Hot",
            width="stretch",
            on_click=_apply_preset_callback,
            args=("Getting Too Hot",),
        )
        p4.button(
            "Burning Risk",
            width="stretch",
            on_click=_apply_preset_callback,
            args=("Burning Risk",),
        )
        p5.button(
            "Reset Log",
            width="stretch",
            on_click=_reset_live_history_callback,
        )

        i1, i2, i3, i4, i5 = st.columns([1.0, 1.0, 1.15, 1.15, 1.1])
        with i1:
            z1_in = st.number_input(
                "Zone 1 Temp (°C)",
                min_value=0.0,
                max_value=250.0,
                step=0.5,
                key="in_z1",
                help="Safe: 39.5–135.5°C | Burning: >= 173°C",
            )
        with i2:
            z2_in = st.number_input(
                "Zone 2 Temp (°C)",
                min_value=0.0,
                max_value=250.0,
                step=0.5,
                key="in_z2",
                help="Safe: 25.0–56.5°C | Burning: >= 158°C",
            )
        with i3:
            z3_in = st.number_input(
                "Zone 3 Temp (°C)",
                min_value=0.0,
                max_value=250.0,
                step=0.5,
                key="in_z3",
                disabled=not st.session_state.get("in_z3_on", True),
            )
            z3_on = st.checkbox("Zone 3 sensor connected", key="in_z3_on")
        with i4:
            st.selectbox(
                "Gas Burner Level",
                options=list(GAS_LEVEL_PRESETS.keys()),
                key="in_gas",
                on_change=_on_gas_preset_change,
            )
        with i5:
            st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
            add_clicked = st.button(
                "Add & Record Reading",
                type="primary",
                width="stretch",
            )

        with st.expander("Optional: Fine-tune Gas Valves & Supply Voltage", expanded=False):
            v1, v2, v3, v4 = st.columns(4)
            v1.slider(
                "Supply Voltage (V)",
                min_value=float(SUPPLY_VOLTAGE_BOUNDS[0]),
                max_value=float(SUPPLY_VOLTAGE_BOUNDS[1]),
                step=1.0,
                key="in_voltage",
            )
            v2.slider(
                "Upper Gas Valve",
                min_value=float(KNOB_BOUNDS[0]),
                max_value=float(KNOB_BOUNDS[1]),
                step=0.02,
                key="in_ku",
            )
            v3.slider(
                "Middle Gas Valve",
                min_value=float(KNOB_BOUNDS[0]),
                max_value=float(KNOB_BOUNDS[1]),
                step=0.02,
                key="in_km",
            )
            v4.slider(
                "Lower Gas Valve",
                min_value=float(KNOB_BOUNDS[0]),
                max_value=float(KNOB_BOUNDS[1]),
                step=0.02,
                key="in_kl",
            )

    history: list[dict[str, Any]] = list(st.session_state["live_history"])
    last_ts = pd.Timestamp(history[-1]["timestamp"]).to_pydatetime()

    candidate_row: dict[str, Any] = {
        "timestamp": last_ts + timedelta(seconds=5),
        "session_id": "live_check",
        "zone1_temp_C": float(z1_in),
        "zone2_temp_C": float(z2_in),
        "zone3_temp_C": float(z3_in) if z3_on else np.nan,
        "status_flags": "OK",
        "knob_upper": float(st.session_state["in_ku"]),
        "knob_middle": float(st.session_state["in_km"]),
        "knob_lower": float(st.session_state["in_kl"]),
        "supply_voltage_V": float(st.session_state["in_voltage"]),
        "machine_state": "production",
    }

    if add_clicked:
        history.append(candidate_row)
        st.session_state["live_history"] = history
        df_timeline = _build_dataframe_with_rates(history)
        eval_override = None
        if_override = None
        rf_override = None
    else:
        last_row = history[-1]
        z3_same = (pd.isna(last_row["zone3_temp_C"]) and not z3_on) or (
            pd.notna(last_row["zone3_temp_C"])
            and z3_on
            and abs(float(last_row["zone3_temp_C"]) - float(z3_in)) < 1e-6
        )
        matches_last = (
            abs(float(last_row["zone1_temp_C"]) - float(z1_in)) < 1e-6
            and abs(float(last_row["zone2_temp_C"]) - float(z2_in)) < 1e-6
            and z3_same
            and abs(float(last_row["knob_upper"]) - float(candidate_row["knob_upper"])) < 1e-6
            and abs(float(last_row["knob_middle"]) - float(candidate_row["knob_middle"])) < 1e-6
            and abs(float(last_row["knob_lower"]) - float(candidate_row["knob_lower"])) < 1e-6
            and abs(float(last_row["supply_voltage_V"]) - float(candidate_row["supply_voltage_V"])) < 1e-6
        )
        df_timeline = _build_dataframe_with_rates(history)
        if matches_last:
            eval_override = None
            if_override = None
            rf_override = None
        else:
            df_preview = _build_dataframe_with_rates(history + [candidate_row])
            eval_override = evaluate_row_alerts(candidate_row)
            if_override = predict_anomalies(df_preview).iloc[-1].to_dict()
            rf_override = predict_quality(
                df_preview,
                operating_context={
                    "knob_upper": candidate_row["knob_upper"],
                    "knob_middle": candidate_row["knob_middle"],
                    "knob_lower": candidate_row["knob_lower"],
                    "supply_voltage_V": candidate_row["supply_voltage_V"],
                },
            )

    operating_ctx = {
        "knob_upper": candidate_row["knob_upper"],
        "knob_middle": candidate_row["knob_middle"],
        "knob_lower": candidate_row["knob_lower"],
        "supply_voltage_V": candidate_row["supply_voltage_V"],
    }
    _render_scada_workspace(
        df_timeline=df_timeline,
        operating_context=operating_ctx,
        latest_eval_override=eval_override,
        latest_if_override=if_override,
        latest_rf_override=rf_override,
    )


def _render_recorded_sessions_view() -> None:
    sessions = list_available_sessions(PROJECT_ROOT)
    if not sessions:
        st.error("No machine operating sessions were found in the workspace.")
        return

    default_idx = next(
        (idx for idx, entry in enumerate(sessions) if entry.key == "session_04"),
        0,
    )

    c_sel, c_prev, c_next, c_dl = st.columns([2.6, 0.7, 0.7, 1.0])
    with c_sel:
        selected_idx = st.selectbox(
            "Select Recorded Machine Session",
            options=list(range(len(sessions))),
            index=default_idx,
            format_func=lambda idx: sessions[idx].label,
            key="recorded_session_selector",
        )
    selected_entry = sessions[selected_idx]
    df = _cached_load_session_file(str(selected_entry.path))
    n_rows = len(df)

    marker = f"{selected_entry.key}:{n_rows}"
    if st.session_state.get("_rec_marker") != marker:
        st.session_state["_rec_marker"] = marker
        st.session_state["rec_obs_idx"] = n_rows - 1

    if "rec_obs_idx" not in st.session_state:
        st.session_state["rec_obs_idx"] = n_rows - 1
    st.session_state["rec_obs_idx"] = max(0, min(int(st.session_state["rec_obs_idx"]), n_rows - 1))

    with c_prev:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        if st.button("< Prev", width="stretch", key="rec_prev_btn"):
            st.session_state["rec_obs_idx"] = max(0, int(st.session_state["rec_obs_idx"]) - 1)
    with c_next:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        if st.button("Next >", width="stretch", key="rec_next_btn"):
            st.session_state["rec_obs_idx"] = min(
                n_rows - 1, int(st.session_state["rec_obs_idx"]) + 1
            )

    if n_rows > 1:
        obs_idx = st.slider(
            "Step Through One Reading at a Time",
            min_value=0,
            max_value=n_rows - 1,
            step=1,
            key="rec_obs_idx",
        )
    else:
        obs_idx = 0

    df_view = df.iloc[: obs_idx + 1].copy()

    with c_dl:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Export CSV",
            data=df_view.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_entry.key}_readings.csv",
            mime="text/csv",
            width="stretch",
        )

    st.caption(
        f"**Session:** {selected_entry.label} · Showing reading **{obs_idx + 1} of {n_rows}** · "
        f"{selected_entry.description}"
    )

    operating_ctx = {
        "knob_upper": float(DEFAULT_OPERATING_CONTEXT["knob_upper"]),
        "knob_middle": float(DEFAULT_OPERATING_CONTEXT["knob_middle"]),
        "knob_lower": float(DEFAULT_OPERATING_CONTEXT["knob_lower"]),
        "supply_voltage_V": float(DEFAULT_OPERATING_CONTEXT["supply_voltage_V"]),
    }
    _render_scada_workspace(df_timeline=df_view, operating_context=operating_ctx)


def _render_model_report_view(report_context: dict[str, Any], eval_metrics: dict[str, Any] | None) -> None:
    st.markdown("#### Held-Out Machine Learning Evaluation & Machine Specifications")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("##### Model Evaluation Metrics")
        if eval_metrics is None:
            st.info("Evaluation metrics file not found in `reports/evaluation_metrics.json`.")
        else:
            if_m = eval_metrics["isolation_forest"]
            rf_m = eval_metrics["random_forest"]
            cpu_m = eval_metrics["cpu_limit"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Isolation Forest ROC-AUC", f"{if_m['roc_auc']:.4f}")
            m2.metric("Random Forest Accuracy", f"{rf_m['accuracy'] * 100:.2f}%")
            m3.metric("Random Forest Macro-F1", f"{rf_m['macro_f1']:.4f}")

            st.caption(
                f"Training & Inference Cap: `{cpu_m['max_cores']}` CPU cores | "
                f"IF Normal Flagged Rate: `{if_m['normal_flagged_rate'] * 100:.2f}%` vs "
                f"Anomaly Flagged Rate: `{if_m['anomaly_flagged_rate'] * 100:.2f}%` | "
                f"Baseline Accuracy: `{rf_m['baseline_accuracy'] * 100:.1f}%`"
            )

            per_class_rows = []
            for cls in QUALITY_CLASSES:
                cs = rf_m["per_class_metrics"].get(cls, {})
                per_class_rows.append(
                    {
                        "Chapati Quality Class": cls,
                        "Precision": round(float(cs.get("precision", 0.0)), 4),
                        "Recall": round(float(cs.get("recall", 0.0)), 4),
                        "F1-Score": round(float(cs.get("f1", 0.0)), 4),
                        "Support": int(cs.get("support", 0)),
                    }
                )
            st.dataframe(pd.DataFrame(per_class_rows), width="stretch", hide_index=True)

    with col_b:
        st.markdown("##### Sunshine Industries SS09 SLIM Specifications")
        spec_rows = [
            {"Parameter": "Machine Model", "Details": str(report_context.get("machine_model"))},
            {
                "Parameter": "Rated / Observed Output",
                "Details": (
                    f"{report_context.get('rated_capacity_chapatis_per_hr')} rated / "
                    f"{report_context.get('observed_capacity_chapatis_per_hr')} observed chapatis/hr"
                ),
            },
            {
                "Parameter": "Energy Ratings",
                "Details": (
                    f"LPG {report_context.get('rated_lpg_kg_per_hr')} · "
                    f"Electricity {report_context.get('rated_electricity_kw')} kW"
                ),
            },
            {
                "Parameter": "Observed Supply Voltage",
                "Details": str(report_context.get("observed_supply_voltage_range_V")),
            },
            {
                "Parameter": "Sensors & Controller",
                "Details": (
                    f"{report_context.get('thermocouple_type')} + "
                    f"{report_context.get('adc_converter')} + "
                    f"{report_context.get('controller')}"
                ),
            },
            {
                "Parameter": "Zone 1 Provisional Limits",
                "Details": "Normal 39.5–135.5°C | Burning >= 173.0°C",
            },
            {
                "Parameter": "Zone 2 Provisional Limits",
                "Details": "Normal 25.0–56.5°C | Burning >= 158.0°C",
            },
            {
                "Parameter": "Control Mode",
                "Details": str(report_context.get("architecture_mode")),
            },
        ]
        st.dataframe(pd.DataFrame(spec_rows), width="stretch", hide_index=True)


def main() -> None:
    st.markdown(SCADA_DARK_CSS, unsafe_allow_html=True)
    report_context = _cached_report_context()
    eval_metrics = _cached_evaluation_metrics()

    topbar_html = compact_html(
        f"""
        <div class="scada-topbar">
          <div>
            <div class="scada-topbar-title">SS09 SLIM — Chapati Machine Live Monitor</div>
            <div class="scada-topbar-sub">
              {report_context.get('machine_model', 'Sunshine Industries SS09 SLIM')} ·
              Monitoring-Only Interface (Alerts + ML Quality Check, No Auto Valve Control)
            </div>
          </div>
          <div class="scada-pill">
            <span class="scada-pill-dot"></span>
            <span>Monitoring Active</span>
          </div>
        </div>
        """
    )
    st.markdown(topbar_html, unsafe_allow_html=True)

    active_mode = st.radio(
        "Dashboard Mode",
        options=[
            "Live Single Reading",
            "Recorded Machine Sessions",
            "Model Report & Machine Specs",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="dashboard_mode",
    )

    if active_mode == "Live Single Reading":
        _render_live_single_reading_view()
    elif active_mode == "Recorded Machine Sessions":
        _render_recorded_sessions_view()
    else:
        _render_model_report_view(report_context, eval_metrics)


if __name__ == "__main__":
    main()
