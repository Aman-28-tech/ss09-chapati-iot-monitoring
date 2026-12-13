"""Black-box Streamlit AppTest smoke tests and restricted-terminology compliance scan."""

from __future__ import annotations

import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

from chapati_monitor.config import PROJECT_ROOT, QUALITY_CLASSES

APP_PATH: Path = PROJECT_ROOT / "app.py"

# Restricted terminology list lives strictly inside tests/.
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

    scan_targets: list[Path] = [APP_PATH]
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
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        hits = _find_forbidden_terms(content)
        if hits:
            violations[str(file_path.relative_to(PROJECT_ROOT))] = hits

    assert not violations, f"Restricted terminology found in deliverables: {violations}"


def test_dashboard_session_04_default_smoke():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"AppTest raised exception: {at.exception}"

    rendered = _collect_rendered_text(at)
    rendered_lower = rendered.lower()

    # Zero restricted terms in rendered dashboard text
    assert not _find_forbidden_terms(rendered)

    # Monitoring-only banner / principle
    assert "monitoring" in rendered_lower

    # Current Zone metrics & Zone 3 unrecorded handling
    assert len(at.metric) >= 4
    metric_blob = " | ".join(
        f"{m.label}: {m.value} ({m.delta})" for m in at.metric
    ).lower()
    assert "zone 1" in metric_blob
    assert "zone 2" in metric_blob
    assert "zone 3" in metric_blob
    assert "not recorded" in metric_blob

    # Time-series charts (Zone 1 & Zone 2) + Zone 3 info notice
    charts = at.get("plotly_chart")
    assert len(charts) >= 2

    # ML outputs: Isolation Forest & Random Forest 5-class prediction
    assert "isolation forest" in rendered_lower
    assert "random forest" in rendered_lower
    assert any(cls.lower() in rendered_lower for cls in QUALITY_CLASSES)
    for cls in QUALITY_CLASSES:
        assert cls.lower() in rendered_lower

    # Session statistics (min, max, average/mean)
    assert "min" in rendered_lower
    assert "max" in rendered_lower
    assert "average" in rendered_lower or "mean" in rendered_lower

    # Alert history table & CSV export button & Machine reference / evaluation metrics
    assert len(at.dataframe) >= 1
    assert len(at.get("download_button")) >= 1
    assert "ss09 slim" in rendered_lower


def test_dashboard_showcase_sessions():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    assert len(at.selectbox) >= 1
    session_box = at.selectbox[0]
    options = list(session_box.options)
    assert len(options) >= 8

    # Switch to a normal showcase session (session_01) with Zone 3 populated
    normal_opt = next((opt for opt in options if "01" in str(opt)), options[1])
    session_box.set_value(normal_opt).run()
    assert not at.exception
    assert len(at.get("plotly_chart")) >= 3
    normal_text = _collect_rendered_text(at)
    assert not _find_forbidden_terms(normal_text)
    assert "good" in normal_text.lower()

    # Switch to Zone 1 overheat session (session_05)
    overheat_opt = next((opt for opt in options if "05" in str(opt)), options[-1])
    at.selectbox[0].set_value(overheat_opt).run()
    assert not at.exception
    overheat_text = _collect_rendered_text(at)
    assert not _find_forbidden_terms(overheat_text)
    assert "burning alert" in overheat_text.lower()


def test_dashboard_observation_slider_window():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    # Locate the observation window slider (integer max >= 100 for session_04's 165 rows)
    obs_sliders = [
        sl for sl in at.slider if isinstance(sl.max, (int, float)) and sl.max >= 100
    ]
    assert obs_sliders, "Expected an observation window slider for multi-row sessions."
    obs_sliders[0].set_value(10).run()
    assert not at.exception
    assert not _find_forbidden_terms(_collect_rendered_text(at))


def test_dashboard_one_row_and_malformed_csv_uploads():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.file_uploader) >= 1

    # 1. Valid 1-row CSV must render cleanly without st.slider(min_value=0, max_value=0) error
    one_row_csv = (
        "timestamp,session_id,zone1_temp_C,zone2_temp_C,zone3_temp_C,status_flags\n"
        "2026-12-12T20:49:25+05:30,single_row_demo,105.0,42.5,,OK\n"
    ).encode("utf-8")
    at.file_uploader[0].upload("one_row.csv", one_row_csv, mime_type="text/csv").run()
    assert not at.exception
    assert not _find_forbidden_terms(_collect_rendered_text(at))

    # 2. Malformed CSV missing required columns must show st.error cleanly without crashing
    bad_csv = b"wrong_col_a,wrong_col_b\n1,2\n"
    at.file_uploader[0].upload("malformed.csv", bad_csv, mime_type="text/csv").run()
    assert not at.exception
    assert len(at.error) >= 1
