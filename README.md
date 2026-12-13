# SS09 SLIM IoT Temperature Monitoring & Chapati Quality Dashboard

Monitoring-only IoT telemetry, rule-based thermal alerting, machine learning diagnostics, and Streamlit visualization showcase for the **Sunshine Industries SS09 SLIM Mess Chapati-Making Machine**.

## System Overview

- **Hardware Telemetry Scope:** Type-K thermocouples + MAX6675 ADC + ESP32 DevKit V1 (5 s sampling interval) across Upper Conveyor (Zone 1), Middle Conveyor (Zone 2), and Lower Wire-Mesh Conveyor (Zone 3).
- **Rule-Based Alerting (Provisional Limits):**
  - **Zone 1 (Upper Conveyor):** Normal `39.5–135.5°C` | Burning threshold `>= 173.0°C`
  - **Zone 2 (Middle Conveyor):** Normal `25.0–56.5°C` | Burning threshold `>= 158.0°C`
- **Machine Learning Models (Strictly Capped at `<= 2` CPU Cores):**
  1. **Isolation Forest:** Unsupervised thermal pattern anomaly detection (`models/isolation_forest.joblib`).
  2. **Random Forest Classifier:** Multi-class chapati quality prediction across `Good`, `Pale`, `Slightly burnt`, `Burnt`, and `Dropped` (`models/random_forest_quality.joblib`).
- **Streamlit Operator Dashboard (`app.py`):** Live zone metrics, Plotly time-series graphs with normal-range bands and burning thresholds, warning/burning callouts, Isolation Forest anomaly overlay, Random Forest quality probability bars, session statistics, and filterable alert history log with CSV export.

## Local Setup & Execution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .

# Run model evaluation & training (<= 2 CPU cores)
python scripts/prepare_datasets_and_models.py

# Run automated test suite
pytest -v tests/

# Launch Streamlit dashboard
streamlit run app.py
```

## Container Deployment

The repository includes a production `Dockerfile` configured with `<= 2` thread caps (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `LOKY_MAX_CPU_COUNT=2`) and binds Streamlit to `0.0.0.0:${PORT:-8501}`.
