"""Dark SCADA visual widgets (thermometers, circular dials, status LEDs, alert cards)."""

from __future__ import annotations

import html
from typing import Any

SCADA_DARK_CSS: str = """
<style>
:root {
    --scada-bg: #061121;
    --scada-panel: #0b1c36;
    --scada-panel-header: #0f274a;
    --scada-border: #1b3b6f;
    --scada-cyan: #38bdf8;
    --scada-text: #f1f5f9;
    --scada-muted: #94a3b8;
    --scada-green: #22c55e;
    --scada-amber: #f59e0b;
    --scada-red: #ef4444;
}

.stApp, [data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at top right, #0d2242 0%, #061121 55%, #040b17 100%);
    color: var(--scada-text);
}

[data-testid="stHeader"] {
    background: rgba(6, 17, 33, 0.85);
    backdrop-filter: blur(6px);
}

.block-container {
    padding-top: 3.4rem;
    padding-bottom: 1.5rem;
    max-width: 1460px;
}

.scada-topbar {
    background: linear-gradient(90deg, #0b1f3d 0%, #102d56 50%, #0b1f3d 100%);
    border: 1px solid #245194;
    border-top: 2px solid #38bdf8;
    border-radius: 10px;
    padding: 12px 18px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    box-shadow: 0 6px 24px rgba(2, 12, 27, 0.55);
}

.scada-topbar-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: 0.02em;
    margin: 0;
}

.scada-topbar-sub {
    font-size: 0.82rem;
    color: #93c5fd;
    margin-top: 2px;
}

.scada-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: rgba(15, 39, 74, 0.9);
    border: 1px solid #2563eb;
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #bae6fd;
}

.scada-pill-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #22c55e;
    box-shadow: 0 0 8px #22c55e;
}

.scada-card {
    background: linear-gradient(180deg, #0d213f 0%, #09172e 100%);
    border: 1px solid #1d447d;
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 12px;
    box-shadow: inset 0 1px 0 rgba(125, 211, 252, 0.14), 0 6px 18px rgba(0, 0, 0, 0.38);
}

.scada-card-header {
    background: linear-gradient(90deg, #102a52 0%, #0c2142 100%);
    border-bottom: 1px solid #1d447d;
    padding: 7px 12px;
    font-size: 0.79rem;
    font-weight: 600;
    color: #bae6fd;
    letter-spacing: 0.01em;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
}

.scada-card-body {
    padding: 12px 14px;
}

.scada-thermo-wrap {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}

.scada-temp-value {
    font-size: 2.05rem;
    font-weight: 700;
    line-height: 1.05;
    font-variant-numeric: tabular-nums;
}

.scada-status-badge {
    display: inline-block;
    margin-top: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.02em;
}

.scada-limit-note {
    margin-top: 8px;
    font-size: 0.74rem;
    color: #94a3b8;
    line-height: 1.35;
}

.scada-dial-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
}

.scada-dial-foot {
    margin-top: 6px;
    font-size: 0.75rem;
    color: #cbd5e1;
    line-height: 1.35;
    min-height: 2.1em;
}

.scada-led-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
    padding: 4px 2px;
}

.scada-led-item {
    background: #08152b;
    border: 1px solid #193868;
    border-radius: 8px;
    padding: 8px 4px;
    text-align: center;
}

.scada-led-bulb {
    width: 14px;
    height: 14px;
    border-radius: 50%;
    margin: 0 auto 5px auto;
}

.scada-led-name {
    font-size: 0.71rem;
    color: #94a3b8;
    font-weight: 600;
}

.scada-led-state {
    font-size: 0.72rem;
    font-weight: 700;
    margin-top: 2px;
}

.scada-alert-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
    background: #08162c;
    border-left: 4px solid #ef4444;
    border-radius: 6px;
    padding: 8px 10px;
    margin-bottom: 7px;
}

.scada-alert-row-warn {
    border-left-color: #f59e0b;
}

.scada-alert-row-ok {
    border-left-color: #22c55e;
}

.scada-alert-title {
    font-size: 0.80rem;
    font-weight: 700;
    color: #f8fafc;
}

.scada-alert-msg {
    font-size: 0.76rem;
    color: #cbd5e1;
    margin-top: 2px;
}

.scada-alert-time {
    font-size: 0.71rem;
    color: #94a3b8;
    white-space: nowrap;
}

.scada-stat-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 10px;
}

.scada-stat-box {
    background: #08162c;
    border: 1px solid #183663;
    border-radius: 8px;
    padding: 8px 10px;
}

.scada-stat-label {
    font-size: 0.71rem;
    color: #94a3b8;
}

.scada-stat-num {
    font-size: 0.96rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-top: 2px;
}

div[data-testid="stMetric"] {
    background: #0b1c36;
    border: 1px solid #1b3b6f;
    border-radius: 8px;
    padding: 10px 12px;
}

div[data-testid="stMetric"] label {
    color: #93c5fd !important;
}

div[data-testid="stMetricValue"] {
    color: #f8fafc !important;
}

.stButton > button {
    border-radius: 8px;
    border: 1px solid #2563eb;
    background: #0f2950;
    color: #f8fafc;
    font-weight: 600;
}

.stButton > button:hover {
    border-color: #38bdf8;
    background: #163a70;
    color: #ffffff;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #0284c7 0%, #2563eb 100%);
    border-color: #38bdf8;
    color: #ffffff;
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #08162c !important;
    border-color: #1f4785 !important;
    color: #f8fafc !important;
}

input, textarea {
    color: #f8fafc !important;
}

label, .stMarkdown p, .stCaption {
    color: #e2e8f0;
}

@media (max-width: 900px) {
    .scada-led-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
    .scada-stat-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""


def compact_html(markup: str) -> str:
    """Remove leading indentation so Streamlit Markdown never renders HTML as a code block."""
    return "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())


def severity_palette(severity: str, condition: str = "") -> dict[str, str]:
    """Map severity and condition into consistent SCADA colors and plain-English labels."""
    if severity == "Burning Alert":
        return {
            "color": "#ef4444",
            "bg": "rgba(239, 68, 68, 0.16)",
            "border": "rgba(239, 68, 68, 0.45)",
            "label": "Burning Danger!",
        }
    if severity == "Warning":
        label = "Too Cold" if condition == "low" else "Too Hot"
        return {
            "color": "#f59e0b",
            "bg": "rgba(245, 158, 11, 0.16)",
            "border": "rgba(245, 158, 11, 0.45)",
            "label": label,
        }
    if severity == "Normal":
        return {
            "color": "#22c55e",
            "bg": "rgba(34, 197, 94, 0.16)",
            "border": "rgba(34, 197, 94, 0.45)",
            "label": "Normal",
        }
    return {
        "color": "#94a3b8",
        "bg": "rgba(148, 163, 184, 0.14)",
        "border": "rgba(148, 163, 184, 0.35)",
        "label": "No Reading",
    }


def quality_palette(quality_class: str) -> str:
    """Return display color for a chapati quality class."""
    return {
        "Good": "#22c55e",
        "Pale": "#f59e0b",
        "Slightly burnt": "#fb923c",
        "Burnt": "#ef4444",
        "Dropped": "#ef4444",
    }.get(quality_class, "#38bdf8")


def plain_english_quality_advice(
    quality_class: str,
    z1_eval: dict[str, Any],
    z2_eval: dict[str, Any],
    is_anomaly: bool,
) -> str:
    """Produce concise non-technical operator advice based on current readings and ML."""
    if z1_eval.get("severity") == "Burning Alert" or z2_eval.get("severity") == "Burning Alert":
        return "Temperature has reached the burning limit — turn down the gas valve right away."
    if quality_class == "Good" and not is_anomaly:
        return "Temperatures are steady inside the safe band — chapatis should bake evenly."
    if quality_class == "Good" and is_anomaly:
        return "Quality looks acceptable right now, though heat changed faster than usual — keep an eye on the valves."
    if quality_class == "Pale":
        return "Heaters are running cool — chapatis may turn out pale or undercooked. Open the gas valve slightly."
    if quality_class == "Slightly burnt":
        return "Heaters are running warm — reduce gas slightly to avoid dark spots or scorching."
    if quality_class == "Burnt":
        return "Heat is too high for safe baking — lower the gas valves immediately to avoid burnt chapatis."
    if quality_class == "Dropped":
        return "Unstable heating or power drop detected — check gas flame steadiness and supply voltage."
    return "Monitor zone temperatures and adjust manual gas valves if readings leave the green band."


def compute_stability_percent(if_score: float) -> int:
    """Convert Isolation Forest decision score into an intuitive 0-100% stability index."""
    scaled = ((float(if_score) + 0.20) / 0.40) * 100.0
    return int(round(max(0.0, min(100.0, scaled))))


def render_thermometer_card(
    title: str,
    subtitle: str,
    temp_c: float | None,
    severity: str,
    condition: str,
    normal_min: float,
    normal_max: float,
    burning_threshold: float,
) -> str:
    """Render an Advantech-style dark SCADA card with an SVG vertical thermometer."""
    pal = severity_palette(severity, condition)
    color = pal["color"]
    status_text = pal["label"]

    scale_max = 200.0
    tube_top = 14.0
    tube_bottom = 114.0
    tube_height = tube_bottom - tube_top

    def temp_to_y(val: float) -> float:
        clamped = max(0.0, min(scale_max, float(val)))
        return tube_bottom - (clamped / scale_max) * tube_height

    fill_y = temp_to_y(temp_c if temp_c is not None else 0.0)
    fill_h = max(4.0, tube_bottom - fill_y) if temp_c is not None else 0.0

    norm_top_y = temp_to_y(normal_max)
    norm_bot_y = temp_to_y(normal_min)
    burn_y = temp_to_y(burning_threshold)

    temp_display = f"{temp_c:.1f} °C" if temp_c is not None else "-- °C"

    ticks_svg = ""
    for tick in (0, 50, 100, 150, 200):
        ty = temp_to_y(tick)
        ticks_svg += (
            f'<line x1="25" y1="{ty:.1f}" x2="32" y2="{ty:.1f}" stroke="#475569" stroke-width="1"/>'
            f'<text x="22" y="{ty + 3:.1f}" text-anchor="end" fill="#94a3b8" font-size="8.5">{tick}°</text>'
        )

    markup = f"""
    <div class="scada-card">
      <div class="scada-card-header">
        <span>{html.escape(title)}</span>
        <span style="color:#7dd3fc;font-weight:500;font-size:0.74rem;">{html.escape(subtitle)}</span>
      </div>
      <div class="scada-card-body">
        <div class="scada-thermo-wrap">
          <svg width="76" height="145" viewBox="0 0 76 145" aria-label="{html.escape(title)} thermometer">
            {ticks_svg}
            <rect x="35" y="{tube_top:.1f}" width="14" height="{tube_height:.1f}" rx="7" fill="#081427" stroke="#294c82" stroke-width="1.5"/>
            <rect x="52" y="{norm_top_y:.1f}" width="4" height="{max(2.0, norm_bot_y - norm_top_y):.1f}" rx="2" fill="rgba(34, 197, 94, 0.7)"/>
            <line x1="33" y1="{burn_y:.1f}" x2="57" y2="{burn_y:.1f}" stroke="#ef4444" stroke-width="1.6" stroke-dasharray="2,2"/>
            <rect x="38" y="{fill_y:.1f}" width="8" height="{fill_h:.1f}" rx="4" fill="{color}"/>
            <circle cx="42" cy="124" r="13" fill="#081427" stroke="#294c82" stroke-width="1.6"/>
            <circle cx="42" cy="124" r="9.5" fill="{color}"/>
          </svg>
          <div style="flex:1;min-width:0;">
            <div class="scada-temp-value" style="color:{color};">{html.escape(temp_display)}</div>
            <div class="scada-status-badge" style="color:{color};background:{pal['bg']};border:1px solid {pal['border']};">
              {html.escape(status_text)}
            </div>
            <div class="scada-limit-note">
              Safe: {normal_min:.1f}–{normal_max:.1f} °C<br/>
              Burn limit: {burning_threshold:.0f} °C
            </div>
          </div>
        </div>
      </div>
    </div>
    """
    return compact_html(markup)


def render_circular_gauge_card(
    title: str,
    subtitle: str,
    center_primary: str,
    center_secondary: str,
    pct: float,
    ring_color: str,
    footer_text: str,
) -> str:
    """Render an Advantech-style dark SCADA card with a glowing SVG circular gauge."""
    clamped_pct = max(0.0, min(100.0, float(pct)))
    radius = 46.0
    circumference = 2.0 * 3.14159265 * radius
    dash_offset = circumference * (1.0 - clamped_pct / 100.0)

    # Liquid fill height inside inner circle (radius 39, center y=60 -> y ranges 21..99)
    water_y = 99.0 - (clamped_pct / 100.0) * 78.0
    clip_id = f"clip_{abs(hash(title)) % 100000}"

    markup = f"""
    <div class="scada-card">
      <div class="scada-card-header">
        <span>{html.escape(title)}</span>
        <span style="color:#7dd3fc;font-weight:500;font-size:0.74rem;">{html.escape(subtitle)}</span>
      </div>
      <div class="scada-card-body">
        <div class="scada-dial-wrap">
          <svg width="132" height="122" viewBox="0 0 120 120" aria-label="{html.escape(title)} gauge">
            <defs>
              <clipPath id="{clip_id}">
                <circle cx="60" cy="60" r="39"/>
              </clipPath>
            </defs>
            <circle cx="60" cy="60" r="46" fill="none" stroke="#132c52" stroke-width="8"/>
            <circle cx="60" cy="60" r="39" fill="#071427" stroke="#1d4278" stroke-width="1"/>
            <g clip-path="url(#{clip_id})">
              <rect x="18" y="{water_y:.1f}" width="84" height="90" fill="{ring_color}" fill-opacity="0.22"/>
            </g>
            <circle cx="60" cy="60" r="46" fill="none" stroke="{ring_color}" stroke-width="8"
              stroke-linecap="round"
              stroke-dasharray="{circumference:.2f}"
              stroke-dashoffset="{dash_offset:.2f}"
              transform="rotate(-90 60 60)"/>
            <text x="60" y="56" text-anchor="middle" fill="#f8fafc" font-size="13.5" font-weight="700">{html.escape(center_primary)}</text>
            <text x="60" y="74" text-anchor="middle" fill="{ring_color}" font-size="11.5" font-weight="600">{html.escape(center_secondary)}</text>
          </svg>
          <div class="scada-dial-foot">{html.escape(footer_text)}</div>
        </div>
      </div>
    </div>
    """
    return compact_html(markup)


def render_led_status_bar(indicators: list[tuple[str, str, str]]) -> str:
    """Render 5 glowing indicator bulbs for overall machine health at a glance."""
    items_html = ""
    for name, state_text, color in indicators:
        items_html += f"""
        <div class="scada-led-item">
          <div class="scada-led-bulb" style="background:{color};box-shadow:0 0 10px {color};"></div>
          <div class="scada-led-name">{html.escape(name)}</div>
          <div class="scada-led-state" style="color:{color};">{html.escape(state_text)}</div>
        </div>
        """

    markup = f"""
    <div class="scada-card">
      <div class="scada-card-header">
        <span>Machine Status Indicators</span>
        <span style="color:#7dd3fc;font-weight:500;font-size:0.74rem;">Live Health Lights</span>
      </div>
      <div class="scada-card-body">
        <div class="scada-led-grid">{items_html}</div>
      </div>
    </div>
    """
    return compact_html(markup)


def render_alert_feed(alert_items: list[dict[str, Any]]) -> str:
    """Render recent alert cards in plain English."""
    if not alert_items:
        rows_html = """
        <div class="scada-alert-row scada-alert-row-ok">
          <div>
            <div class="scada-alert-title" style="color:#4ade80;">All Zones Inside Safe Limits</div>
            <div class="scada-alert-msg">No warnings or burning alerts triggered in this view.</div>
          </div>
          <div class="scada-alert-time">OK</div>
        </div>
        """
    else:
        rows_html = ""
        for item in alert_items[:4]:
            sev = str(item.get("severity", "Warning"))
            is_burn = sev == "Burning Alert"
            row_cls = "scada-alert-row" if is_burn else "scada-alert-row scada-alert-row-warn"
            title_color = "#f87171" if is_burn else "#fbbf24"
            ts_str = str(item.get("time_label", ""))
            msg_str = str(item.get("message", ""))
            zone_str = str(item.get("zone", "Alert"))
            rows_html += f"""
            <div class="{row_cls}">
              <div>
                <div class="scada-alert-title" style="color:{title_color};">{html.escape(sev)} · {html.escape(zone_str)}</div>
                <div class="scada-alert-msg">{html.escape(msg_str)}</div>
              </div>
              <div class="scada-alert-time">{html.escape(ts_str)}</div>
            </div>
            """

    markup = f"""
    <div class="scada-card">
      <div class="scada-card-header">
        <span>Warning & Burning Alert Feed</span>
        <span style="color:#7dd3fc;font-weight:500;font-size:0.74rem;">Latest Events</span>
      </div>
      <div class="scada-card-body">{rows_html}</div>
    </div>
    """
    return compact_html(markup)
