# SS09 SLIM IoT Temperature Monitoring & Chapati Quality Dashboard

**Live Operator Dashboard:** https://chapati-dashboard-production.up.railway.app  
**Department:** Industrial and Production Engineering, Dr. B. R. Ambedkar National Institute of Technology, Jalandhar

A non-invasive, **monitoring-only** IoT telemetry, rule-based alerting, Machine Learning (ML), and industrial dark SCADA dashboard system built for the **Sunshine Industries SS09 SLIM** triple-conveyor hostel mess chapati-making machine.

![Live SCADA Dashboard — Normal Steady Heating](docs/figures/dash_live_normal.png)

---

## 1. Problem Context & Engineering Scope

Field observation on the NIT Jalandhar hostel mess **Sunshine Industries SS09 SLIM** chapati machine identified three operational gaps:
- **Throughput Shortfall:** Measured dinner throughput averaged **~800 chapatis/hr** (`4.5 s/chapati`) versus **1,000 chapatis/hr** rated (`3.6 s/chapati`), representing a 20% output gap alongside visible burnt, pale, and dropped waste.
- **Zero Thermal History or Alarms:** The front panel displays live volatile values (`193` / `205`) without data logging or over-temperature warnings, while panel voltage shifts day to day (`227 V` to `243 V` observed) and three LPG valves are adjusted manually by hand.
- **Strictly Monitoring-Only Boundary:** The hardware and software pipeline **never** controls gas valves, burners, electrical relays, mains wiring, or fixed-speed conveyor drives. Three **Type-K thermocouples + MAX6675 SPI modules** clamp flat onto frame metal adjacent to the Upper (Zone 1), Middle (Zone 2), and Lower wire-mesh (Zone 3) baking zones without drilling, sampled every `5 s` by an **ESP32 DevKit V1** (`Rs 3,035` core hardware BOM; `Rs 3,339` with 10% contingency).

---

## 2. Rule-Based Thermal Limits & Alert Hierarchy

Deterministic safety thresholds protect operators even when no chapati quality labels are available:

| Heating Zone | Sensor / Channel | Provisional Safe Band | Warning Trigger | Burning Alert | Good-Quality Target ($T \pm 2S$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Zone 1 (Upper Conveyor)** | MAX6675 #1 (`GPIO5`) | `39.5 – 135.5°C` | `< 39.5°C` or `> 135.5°C` | `>= 173.0°C` | `108.03 ± 14.67°C` (`[78.69, 137.37]°C`) |
| **Zone 2 (Middle Conveyor)** | MAX6675 #2 (`GPIO17`) | `25.0 – 56.5°C` | `< 25.0°C` or `> 56.5°C` | `>= 158.0°C` | `43.00 ± 6.91°C` (`[29.18, 56.82]°C`) |
| **Zone 3 (Lower Wire-Mesh)** | MAX6675 #3 (`GPIO16`) | *Optional / ML-tracked* | *Missing shown cleanly* | *Used in RF when wired* | `73.95 ± 8.65°C` (`[56.64, 91.25]°C`) |

**Severity Precedence:** `Burning Alert` > `Warning` (out-of-band temperature or open-thermocouple `status_flags != OK` fault) > `Normal` / `No Data`. Disconnected probes never collapse into a false `Normal` state.

---

## 3. Machine Learning Training, Feature Engineering & Evaluation

Both models are orchestrated in `src/chapati_monitor/ml_pipeline.py` and executed reproducibly via `scripts/prepare_datasets_and_models.py` using fixed random seeds (`seed=42` / `random_state=42`) and non-overlapping held-out evaluation splits.

### CPU Core Enforcement (`<= 2` Cores)

All dataset preparation, scikit-learn training, and live inference enforce a hard **`MAX_CPU_CORES = 2`** resource cap in `src/chapati_monitor/cpu_limit.py` and `Dockerfile`:
- **Environment thread pins:** `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `LOKY_MAX_CPU_COUNT=2`.
- **Execution wrappers:** `cap_n_jobs(..., max_cores=2)` bounds estimator parallelism (`n_jobs=2`), and `limited_cpu_context(2)` wraps `.fit()` / `.predict()` inside `threadpoolctl.threadpool_limits(limits=2)` and `joblib.parallel_backend("threading", n_jobs=2)`.

### Datasets Used for Training & Evaluation

| Dataset Path | Rows | Structure & Split Purpose |
| :--- | :---: | :--- |
| `session_04 (1).csv` | `165` | Primary ESP32 field log (`840 s`, `5 s` median cadence); Zones 1 & 2 populated, `zone3_temp_C` unrecorded (`NaN`), `status_flags="OK"`. |
| `data/training/normal_calibration_sessions.csv` | `1,080` | Healthy calibrated operation across Zones 1–3; used **exclusively** to fit the Isolation Forest scaler and trees. |
| `data/training/anomaly_eval_sessions.csv` | `840` | Unseen evaluation slice (`240` normal, `600` anomalous across `session_03` and `session_05`–`session_08`) for Isolation Forest scoring. |
| `data/training/quality_operating_logs.csv` | `2,400` | Multi-day quality log (`day_01`–`day_08`, `300` rows/day, `480` per class); split by day (`day_01..05` train, `day_06..08` test) for Random Forest. |
| `data/sessions/session_01..03`, `session_05..08.csv` | `1,200` | Seven operating session CSVs (`180` rows normal runs, `165` rows excursion runs) for replay and verification. |

### Model 1: Isolation Forest (Unsupervised Thermal Anomaly Detection)

- **Artifact:** `models/isolation_forest.joblib` (`StandardScaler` + `IsolationForest`)
- **Hyperparameters:** `n_estimators=150`, `contamination=0.04`, `max_samples="auto"`, `random_state=42`, `n_jobs=2`
- **Why Unsupervised:** Requires zero chapati quality labels and protects operators immediately even when Zone 3 is disconnected (`session_04`).
- **9 Group-Aware Features (`IF_FEATURES` via `extract_if_features()`):**
  Computed **inside each `session_id` group** so cross-session boundary timestamps never trigger false spikes:
  1. `zone1_temp_C`, `zone2_temp_C` (forward/back-filled with training medians on NaNs)
  2. `zone1_rate_C_per_min`, `zone2_rate_C_per_min` ($\Delta T / \Delta t$ computed from valid positive timestamp deltas, `0.0` for 1-row single-entry queries)
  3. `zone1_abs_step_C`, `zone2_abs_step_C` ($|\Delta T|$ between consecutive readings)
  4. `zone1_roll_std_6`, `zone2_roll_std_6` (6-sample / `30 s` rolling standard deviation volatility)
  5. `zone_diff_1_2` ($T_1 - T_2$ inter-zone thermal balance)
- **Scoring & UI Mapping:** Anomalousness is measured via `-pipeline.decision_function(X)` (`ROC-AUC = 0.9482`) and surfaced in the dashboard as an operator-friendly `Stability %` dial.
- **Held-Out Evaluation (`N = 840`):**
  - **ROC-AUC:** **`0.9482`**
  - **Normal Flagged Rate:** `3.75%` (mean score `+0.1629`) vs. **Anomaly Flagged Rate:** `68.83%` (mean score `-0.0242`)
  - **Session Breakdown:** `session_03` (`5.00%`, `+0.1685`), `session_05` (`22.42%`, `+0.0520`), `session_06` (`52.73%`, `+0.0036`), `session_07` (`87.27%`, `-0.0089`), `session_08` (`87.88%`, `-0.0817`), and primary ESP32 field log **`session_04` (`123/165` = `74.55%`, mean score `-0.0343`)**.

### Model 2: Random Forest Classifier (5-Class Chapati Quality Prediction)

- **Artifact:** `models/random_forest_quality.joblib`
- **Target Classes (`QUALITY_CLASSES`):** `Good`, `Pale`, `Slightly burnt`, `Burnt`, `Dropped`
- **Hyperparameters:** `n_estimators=150`, `max_depth=14`, `min_samples_leaf=3`, `class_weight="balanced_subsample"`, `random_state=42`, `n_jobs=2`
- **Temporal Unseen-Day Split:** Trained strictly on `day_01`–`day_05` (`1,500` rows) and evaluated solely on **unseen future operating days** `day_06`–`day_08` (`900` rows, `180` support per class) to eliminate temporal data leakage.
- **10 Input Features (`RF_FEATURES`):**
  `zone1_temp_C`, `zone2_temp_C`, `zone3_temp_C`, `zone1_rate_C_per_min`, `zone2_rate_C_per_min`, `zone3_rate_C_per_min`, `knob_upper`, `knob_middle`, `knob_lower` (`0–1` valve open fraction), `supply_voltage_V`.
- **Missing-Feature Guard (`models/model_metadata.json`):** When `zone3_temp_C` or manual log columns are omitted (as in `session_04 (1).csv` or quick single-reading checks), `predict_quality()` imputes training medians (`zone3_temp_C = 77.25`, `knob_upper = 0.61`, `knob_middle = 0.59`, `knob_lower = 0.53`, `supply_voltage_V = 233.3`) and lists them in `imputed_features`.
- **Held-Out Unseen-Day Results (`N = 900`):**
  - **Overall Accuracy:** **`99.67%`** vs. majority baseline `20.00%`
  - **Macro-F1:** **`0.9967`** vs. majority baseline `0.0667`
  - **Per-Class F1 (`180` support each):** `Good` (`0.9972`), `Pale` (`1.0000`), `Slightly burnt` (`0.9916`), `Burnt` (`0.9944`), `Dropped` (`1.0000`) — only 3 boundary predictions out of 900.
  - **Top Gini Feature Importances:** `zone1_temp_C` (`23.79%`), `zone2_temp_C` (`20.72%`), `zone3_temp_C` (`14.92%`), `knob_middle` (`10.22%`), `supply_voltage_V` (`8.56%`), `knob_upper` (`8.10%`), `zone2_rate_C_per_min` (`3.98%`), `knob_lower` (`3.96%`), `zone1_rate_C_per_min` (`3.80%`), `zone3_rate_C_per_min` (`1.95%`).

### Retraining & Exporting Artifacts Locally

Run the training pipeline script to rebuild all CSVs under `data/`, retrain both models under `<= 2` CPU cores, serialize `.joblib` artifacts + medians, and regenerate `reports/evaluation_metrics.json` and `reports/model_evaluation_report.md`:

```bash
source .venv/bin/activate
python scripts/prepare_datasets_and_models.py
```

Expected output summary:
- `Prepared 10 session and operating-log CSV files.`
- `Isolation Forest -> ROC-AUC: 0.9482, Normal flagged: 0.0375, Anomaly flagged: 0.6883`
- `Session 04 IF Summary -> 123/165 flagged (74.55%), mean score: -0.0343`
- `Random Forest -> Accuracy: 0.9967 (baseline 0.2000), Macro-F1: 0.9967 (baseline 0.0667)`

---

## 4. Operator-Friendly Live SCADA Dashboard

The Streamlit web app (`app.py` + `src/chapati_monitor/scada_widgets.py`) replaces batch CSV friction with an industrial dark SCADA layout tailored for non-technical kitchen staff across three tabs:
1. **Live Single Reading:** Enter one set of temperatures at a time (or test instant scenario buttons: *Normal*, *Too Cool (Pale)*, *Getting Too Hot*, *Burning Risk*) and read vertical thermometers, circular *Chapati Quality* & *Pattern Check* dials, 5 status LEDs (`Zone 1`, `Zone 2`, `Burn Guard`, `ML Pattern`, `Chapati`), plain-language *Operator Action* guidance, and dual Plotly safe-band trend plots.
2. **Recorded Machine Sessions:** Step one reading at a time through `session_04 (1).csv` (`165` ESP32 points; Zone 3 displayed cleanly as `"Not recorded"`) and `session_01..08` with `< Prev` / `Next >` controls and CSV export.
3. **Model Report & Machine Specs:** Displays held-out ROC-AUC, accuracy, macro-F1, per-class metrics, provisional thresholds, and SS09 SLIM specifications.

---

## 5. Project Structure & Academic Documentation

```text
Major_project/
├── app.py                                 # Dark SCADA Streamlit operator dashboard
├── session_04 (1).csv                     # Primary ESP32 field telemetry recording (165 rows)
├── Dockerfile                             # Production container (2-core thread caps, port $PORT)
├── pyproject.toml                         # Package config & pytest settings
├── requirements.txt                       # Runtime dependencies
├── src/chapati_monitor/
│   ├── cpu_limit.py                       # Strict <= 2 CPU core guards & threadpoolctl wrappers
│   ├── config.py                          # SS09 SLIM machine specs & provisional zone limits
│   ├── data_loader.py                     # Session CSV ingestion, validation, NaN Zone-3 stats
│   ├── alerts.py                          # Rule-based severity engine & chronological alert log
│   ├── session_builder.py                 # Reproducible calibration/evaluation/session builder
│   ├── ml_pipeline.py                     # Isolation Forest + Random Forest train/eval/inference
│   └── scada_widgets.py                   # Vertical thermometers, circular dials, LEDs, alert cards
├── scripts/prepare_datasets_and_models.py # End-to-end 2-core training & report export entrypoint
├── data/                                  # Calibration, eval, quality logs & session CSVs
├── models/                                # Serialized .joblib models & model_metadata.json
├── reports/                               # evaluation_metrics.json & model_evaluation_report.md
├── docs/                                  # NITJ LaTeX Report PDF, 16:9 Beamer PDF & figures
│   ├── chapati_monitoring_report.pdf      # 37-page B.Tech Major Project Report
│   ├── chapati_monitoring_presentation.pdf# 17-slide 16:9 Beamer Presentation
│   └── figures/                           # Machine photos, wiring plans & live SCADA screenshots
└── tests/                                 # 62 pytest unit, ML, CPU-cap & UI compliance tests
```

---

## 6. Local Setup, Verification & Deployment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .

# 1. Prepare datasets, train IF & RF models (<= 2 cores), and export reports
python scripts/prepare_datasets_and_models.py

# 2. Run the full automated test suite (62 tests)
pytest -v tests/

# 3. Launch the dark SCADA dashboard locally
streamlit run app.py
```

The production `Dockerfile` pins all BLAS/OpenMP/Joblib worker variables (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `LOKY_MAX_CPU_COUNT=2`) and runs headless Streamlit on `0.0.0.0:${PORT:-8501}` (deployed on Railway at https://chapati-dashboard-production.up.railway.app).
