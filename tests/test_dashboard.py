"""Dark SCADA dashboard AppTest smoke tests, widget unit tests, and compliance scan."""

from __future__ import annotations

import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

from chapati_monitor.config import PROJECT_ROOT, QUALITY_CLASSES
from chapati_monitor.scada_widgets import (
    compute_stability_percent,
    plain_english_quality_advice,
    render_alert_feed,
    render_circular_gauge_card,
    render_led_status_bar,
    render_thermometer_card,
)

APP_PATH: Path = PROJECT_ROOT / "app.py"

FORBIDDEN_TERMS: tuple[str, ...] = (
    "synthetic",
    "simulated",
    "simulation",
    "fake",
    "dummy",
    "mock",
    "artificial",
    "fabricated",
    "disclaimer",
    "not real",
)


def _find_forbidden_terms(text: str) -> list[str]:
    lowered = text.lower()
    hits: list[str] = []
    for term in FORBIDDEN_TERMS:
        if re.search(r"\b" + re.escape(term) + r"\b", lowered):
            hits.append(term)
    return hits


def _collect_rendered_text(at: AppTest) -> str:
    parts: list[str] = []
    for collection_name in (
        "title",
        "header",
        "subheader",
        "markdown",
        "caption",
        "text",
        "info",
        "warning",
        "error",
        "success",
    ):
        for el in getattr(at, collection_name, []):
            val = getattr(el, "value", None)
            if val is not None:
                parts.append(str(val))

    for m in at.metric:
        parts.append(str(getattr(m, "label", "")))
        parts.append(str(getattr(m, "value", "")))
        delta = getattr(m, "delta", None)
        if delta is not None:
            parts.append(str(delta))

    for df_el in at.dataframe:
        val = getattr(df_el, "value", None)
        if val is not None:
            parts.append(val.to_string())

    for sb in at.selectbox:
        parts.append(str(getattr(sb, "label", "")))
        for opt in getattr(sb, "options", []):
            parts.append(str(opt))

    return "\n".join(parts)


def test_compliance_scan_project_files():
    assert APP_PATH.exists(), "app.py must exist for compliance and dashboard tests."

    scan_targets: list[Path] = [
        APP_PATH,
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "Dockerfile",
        PROJECT_ROOT / ".streamlit" / "config.toml",
    ]
    for folder in (
        PROJECT_ROOT / "src" / "chapati_monitor",
        PROJECT_ROOT / "scripts",
        PROJECT_ROOT / "reports",
    ):
        if folder.exists():
            scan_targets.extend(
                p
                for p in folder.rglob("*")
                if p.is_file() and p.suffix in {".py", ".md", ".json", ".txt"}
            )

    models_dir = PROJECT_ROOT / "models"
    if models_dir.exists():
        scan_targets.extend(sorted(models_dir.glob("*.json")))

    data_dir = PROJECT_ROOT / "data"
    if data_dir.exists():
        scan_targets.extend(sorted(data_dir.rglob("*.csv")))

    violations: dict[str, list[str]] = {}
    for file_path in scan_targets:
        if not file_path.exists():
            continue
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        hits = _find_forbidden_terms(content)
        if hits:
            violations[str(file_path.relative_to(PROJECT_ROOT))] = hits

    assert not violations, f"Restricted terminology found in deliverables: {violations}"


def test_scada_widget_helpers():
    assert compute_stability_percent(-0.25) == 0
    assert compute_stability_percent(0.0) == 50
    assert compute_stability_percent(0.25) == 100

    thermo_html = render_thermometer_card(
        title="Zone 1 Temperature",
        subtitle="Upper Conveyor",
        temp_c=114.0,
        severity="Normal",
        condition="normal",
        normal_min=39.5,
        normal_max=135.5,
        burning_threshold=173.0,
    )
    assert "<svg" in thermo_html
    assert "114.0" in thermo_html
    assert "    " not in thermo_html.splitlines()[0]

    dial_html = render_circular_gauge_card(
        title="Predicted Chapati Quality",
        subtitle="Random Forest",
        center_primary="Good",
        center_secondary="99% Likely",
        pct=99.0,
        ring_color="#22c55e",
        footer_text="Balanced heat",
    )
    assert "<svg" in dial_html
    assert "Good" in dial_html

    led_html = render_led_status_bar(
        [("Zone 1", "Normal", "#22c55e"), ("Burn Guard", "SAFE", "#22c55e")]
    )
    assert "Machine Status Indicators" in led_html

    empty_feed = render_alert_feed([])
    assert "All Zones Inside Safe Limits" in empty_feed

    advice = plain_english_quality_advice(
        "Burnt", {"severity": "Burning Alert"}, {"severity": "Normal"}, True
    )
    assert "burning limit" in advice.lower()


def test_dashboard_live_single_reading_scada_default():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"AppTest raised exception: {at.exception}"

    # Single-reading mode must not force CSV upload to get an ML answer.
    assert len(at.file_uploader) == 0

    rendered = _collect_rendered_text(at)
    rendered_lower = rendered.lower()
    assert not _find_forbidden_terms(rendered)

    assert "ss09 slim" in rendered_lower
    assert "monitoring" in rendered_lower
    assert "zone 1 temperature" in rendered_lower
    assert "zone 2 temperature" in rendered_lower
    assert "predicted chapati quality" in rendered_lower
    assert "machine pattern check" in rendered_lower
    assert "machine status indicators" in rendered_lower
    assert "warning & burning alert feed" in rendered_lower
    assert "good" in rendered_lower
    assert "steady" in rendered_lower

    # 2 time-series charts + 1 quality probability bar chart
    assert len(at.get("plotly_chart")) >= 3
    assert len(at.dataframe) >= 1


def test_dashboard_single_reading_entry_and_presets():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # Enter one high-heat reading directly without uploading any CSV
    z1_input = next(ni for ni in at.number_input if "Zone 1" in ni.label)
    z2_input = next(ni for ni in at.number_input if "Zone 2" in ni.label)
    z3_input = next(ni for ni in at.number_input if "Zone 3" in ni.label)
    gas_select = next(sb for sb in at.selectbox if "Gas Burner" in sb.label)

    z1_input.set_value(182.0)
    z2_input.set_value(164.0)
    z3_input.set_value(128.0)
    gas_select.set_value("Maximum Heat")

    add_btn = next(b for b in at.button if "Add & Record Reading" in b.label)
    add_btn.click().run()
    assert not at.exception

    text_after = _collect_rendered_text(at).lower()
    assert not _find_forbidden_terms(text_after)
    assert "burning danger!" in text_after
    assert "burning alert" in text_after
    assert "burnt" in text_after

    # Disconnect Zone 3 sensor and add a single reading without Zone 3
    z3_checkbox = next(cb for cb in at.checkbox if "Zone 3 sensor connected" in cb.label)
    z3_checkbox.set_value(False)
    z1_input = next(ni for ni in at.number_input if "Zone 1" in ni.label)
    z2_input = next(ni for ni in at.number_input if "Zone 2" in ni.label)
    z1_input.set_value(110.0)
    z2_input.set_value(42.0)
    next(b for b in at.button if "Add & Record Reading" in b.label).click().run()
    assert not at.exception
    assert "not recorded" in _collect_rendered_text(at).lower()


def test_dashboard_recorded_sessions_playback():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    at.radio[0].set_value("Recorded Machine Sessions").run()
    assert not at.exception

    rendered = _collect_rendered_text(at).lower()
    assert not _find_forbidden_terms(rendered)
    assert "session 04" in rendered
    assert "not recorded" in rendered
    assert "burning alert" in rendered
    assert len(at.get("plotly_chart")) >= 3
    assert len(at.get("download_button")) >= 1

    # Step back one reading cleanly via "< Prev"
    prev_btn = next(b for b in at.button if "< Prev" in b.label)
    prev_btn.click().run()
    assert not at.exception
    assert "164 of 165" in _collect_rendered_text(at).lower()

    # Switch to Session 01 (normal steady) and Session 05 (Zone 1 overheat)
    session_box = next(sb for sb in at.selectbox if "Select Recorded" in sb.label)
    options = list(session_box.options)
    normal_opt = next(opt for opt in options if "01" in str(opt))
    session_box.set_value(normal_opt).run()
    assert not at.exception
    assert "good" in _collect_rendered_text(at).lower()

    overheat_opt = next(opt for opt in options if "05" in str(opt))
    next(sb for sb in at.selectbox if "Select Recorded" in sb.label).set_value(
        overheat_opt
    ).run()
    assert not at.exception
    assert "burning alert" in _collect_rendered_text(at).lower()


def test_dashboard_model_report_view():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    at.radio[0].set_value("Model Report & Machine Specs").run()
    assert not at.exception

    rendered = _collect_rendered_text(at).lower()
    assert not _find_forbidden_terms(rendered)
    assert "isolation forest roc-auc" in rendered
    assert "random forest accuracy" in rendered
    assert "random forest macro-f1" in rendered
    assert "ss09 slim" in rendered
    for cls in QUALITY_CLASSES:
        assert cls.lower() in rendered
