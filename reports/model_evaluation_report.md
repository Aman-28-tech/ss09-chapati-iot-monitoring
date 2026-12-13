# Model Evaluation Report: Sunshine Industries SS09 SLIM IoT Monitoring

## 1. Execution Environment & CPU Resource Governance

- **Maximum Configured CPU Cores:** `2`
- **Applied Thread Controls:** `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `LOKY_MAX_CPU_COUNT=2`
- **Parallelism Backend:** `joblib` threading backend capped at `n_jobs=2` with `threadpoolctl` limit `2`.

## 2. Isolation Forest — Unsupervised Thermal Anomaly Detection

The Isolation Forest pipeline (`StandardScaler` + `IsolationForest`, `n_estimators=150`, `contamination=0.04`) was calibrated exclusively on normal production operating sessions (`data/training/normal_calibration_sessions.csv`) and evaluated on held-out operating sessions (`data/training/anomaly_eval_sessions.csv`) plus the primary ESP32 field recording (`session_04 (1).csv`).

| Evaluation Metric | Value |
| --- | ---: |
| Held-out ROC-AUC | 0.9482 |
| Normal Session Flagged Rate (`session_03`) | 3.75% |
| Anomalous Regimes Flagged Rate (`session_05`–`session_08`) | 68.83% |
| Normal Mean Decision Score | 0.1629 |
| Anomalous Mean Decision Score | -0.0242 |

### Per-Session Held-Out Breakdown

| Session ID | Rows | Flagged Anomalies | Flagged Rate | Mean Score |
| --- | ---: | ---: | ---: | ---: |
| `session_03` | 180 | 9 | 5.00% | 0.1685 |
| `session_05` | 165 | 37 | 22.42% | 0.0520 |
| `session_06` | 165 | 87 | 52.73% | 0.0036 |
| `session_07` | 165 | 144 | 87.27% | -0.0089 |
| `session_08` | 165 | 145 | 87.88% | -0.0817 |

### Primary ESP32 Field Recording (`session_04 (1).csv`)

- **Total Readings:** 165
- **Flagged Anomalies:** 123 (74.55%)
- **Mean Decision Score:** -0.0343

## 3. Random Forest — Multi-Class Chapati Quality Prediction

The Random Forest classifier (`n_estimators=150`, `max_depth=14`, `min_samples_leaf=3`, `class_weight='balanced_subsample'`) was trained on 5 operating days (`day_01, day_02, day_03, day_04, day_05`) and evaluated on 3 unseen operating days (`day_06, day_07, day_08`).

| Metric | Random Forest | Majority-Class Baseline |
| --- | ---: | ---: |
| Accuracy | 0.9967 | 0.2000 |
| Macro-F1 | 0.9967 | 0.0667 |
| Weighted-F1 | 0.9967 | — |

### Per-Class Held-Out Performance

| Quality Class | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| Good | 0.9945 | 1.0000 | 0.9972 | 180 |
| Pale | 1.0000 | 1.0000 | 1.0000 | 180 |
| Slightly burnt | 0.9944 | 0.9889 | 0.9916 | 180 |
| Burnt | 0.9944 | 0.9944 | 0.9944 | 180 |
| Dropped | 1.0000 | 1.0000 | 1.0000 | 180 |

### Feature Importances

| Feature | Importance |
| --- | ---: |
| `zone1_temp_C` | 0.2379 |
| `zone2_temp_C` | 0.2072 |
| `zone3_temp_C` | 0.1492 |
| `knob_middle` | 0.1022 |
| `supply_voltage_V` | 0.0856 |
| `knob_upper` | 0.0810 |
| `zone2_rate_C_per_min` | 0.0398 |
| `knob_lower` | 0.0396 |
| `zone1_rate_C_per_min` | 0.0380 |
| `zone3_rate_C_per_min` | 0.0195 |

## 4. Monitoring-Only Operational Principle

Both models operate strictly in a read-only advisory capacity alongside the provisional rule-based thresholds (Zone 1 normal `39.5–135.5°C`, burning `>= 173.0°C`; Zone 2 normal `25.0–56.5°C`, burning `>= 158.0°C`). No automated actuation of gas valves, heaters, or conveyor drive circuits is performed.
