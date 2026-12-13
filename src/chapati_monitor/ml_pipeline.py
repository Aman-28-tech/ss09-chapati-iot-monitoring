"""Machine learning training, evaluation, and inference pipelines (<= 2 CPU cores)."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from chapati_monitor.config import (
    MODELS_DIR,
    PROJECT_ROOT,
    QUALITY_CLASSES,
    REAL_SESSION_PATH,
    REPORTS_DIR,
    TRAINING_DIR,
)
from chapati_monitor.cpu_limit import (
    MAX_CPU_CORES,
    cap_n_jobs,
    enforce_cpu_limit,
    limited_cpu_context,
)
from chapati_monitor.data_loader import load_session_csv

IF_FEATURES: list[str] = [
    "zone1_temp_C",
    "zone2_temp_C",
    "zone1_rate_C_per_min",
    "zone2_rate_C_per_min",
    "zone1_abs_step_C",
    "zone2_abs_step_C",
    "zone1_roll_std_6",
    "zone2_roll_std_6",
    "zone_diff_1_2",
]

RF_FEATURES: list[str] = [
    "zone1_temp_C",
    "zone2_temp_C",
    "zone3_temp_C",
    "zone1_rate_C_per_min",
    "zone2_rate_C_per_min",
    "zone3_rate_C_per_min",
    "knob_upper",
    "knob_middle",
    "knob_lower",
    "supply_voltage_V",
]

DEFAULT_IF_MODEL_PATH: Path = MODELS_DIR / "isolation_forest.joblib"
DEFAULT_RF_MODEL_PATH: Path = MODELS_DIR / "random_forest_quality.joblib"


def extract_if_features(
    df: pd.DataFrame,
    fallback_medians: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Extract 9 group-aware Isolation Forest features with NaN and 1-row guards."""
    if df.empty:
        return pd.DataFrame(columns=IF_FEATURES, dtype="float64")

    medians = dict(fallback_medians) if fallback_medians is not None else {}
    z1_default = float(medians.get("zone1_temp_C", 110.0))
    z2_default = float(medians.get("zone2_temp_C", 45.0))

    work = df.copy()
    if "session_id" not in work.columns:
        work["session_id"] = "session"
    else:
        work["session_id"] = work["session_id"].fillna("session").astype(str)

    has_timestamp = "timestamp" in work.columns
    if has_timestamp:
        work["_parsed_ts"] = pd.to_datetime(
            work["timestamp"], format="ISO8601", utc=True, errors="coerce"
        )

    out = pd.DataFrame(index=work.index, columns=IF_FEATURES, dtype="float64")

    for _, group in work.groupby("session_id", sort=False):
        idx = group.index
        z1 = pd.to_numeric(group["zone1_temp_C"], errors="coerce").astype("float64")
        z2 = pd.to_numeric(group["zone2_temp_C"], errors="coerce").astype("float64")

        z1_clean = z1.ffill().bfill().fillna(z1_default)
        z2_clean = z2.ffill().bfill().fillna(z2_default)

        if has_timestamp and group["_parsed_ts"].notna().all():
            dt_s = group["_parsed_ts"].diff().dt.total_seconds().to_numpy(dtype="float64")
            dt_min = dt_s / 60.0
            dz1 = z1_clean.diff().to_numpy(dtype="float64")
            dz2 = z2_clean.diff().to_numpy(dtype="float64")
            valid_dt = (dt_s > 0.0) & np.isfinite(dt_min)
            safe_dt_min = np.where(valid_dt, dt_min, 1.0)
            r1 = np.where(valid_dt & np.isfinite(dz1), dz1 / safe_dt_min, 0.0)
            r2 = np.where(valid_dt & np.isfinite(dz2), dz2 / safe_dt_min, 0.0)
        else:
            if "zone1_rate_C_per_min" in group.columns:
                r1 = (
                    pd.to_numeric(group["zone1_rate_C_per_min"], errors="coerce")
                    .fillna(float(medians.get("zone1_rate_C_per_min", 0.0)))
                    .to_numpy(dtype="float64")
                )
            else:
                r1 = np.zeros(len(group), dtype="float64")
            if "zone2_rate_C_per_min" in group.columns:
                r2 = (
                    pd.to_numeric(group["zone2_rate_C_per_min"], errors="coerce")
                    .fillna(float(medians.get("zone2_rate_C_per_min", 0.0)))
                    .to_numpy(dtype="float64")
                )
            else:
                r2 = np.zeros(len(group), dtype="float64")

        abs_step_1 = z1_clean.diff().abs().fillna(0.0)
        abs_step_2 = z2_clean.diff().abs().fillna(0.0)
        roll_std_1 = z1_clean.rolling(window=6, min_periods=1).std(ddof=0).fillna(0.0)
        roll_std_2 = z2_clean.rolling(window=6, min_periods=1).std(ddof=0).fillna(0.0)
        diff_1_2 = z1_clean - z2_clean

        out.loc[idx, "zone1_temp_C"] = z1_clean.to_numpy(dtype="float64")
        out.loc[idx, "zone2_temp_C"] = z2_clean.to_numpy(dtype="float64")
        out.loc[idx, "zone1_rate_C_per_min"] = r1
        out.loc[idx, "zone2_rate_C_per_min"] = r2
        out.loc[idx, "zone1_abs_step_C"] = abs_step_1.to_numpy(dtype="float64")
        out.loc[idx, "zone2_abs_step_C"] = abs_step_2.to_numpy(dtype="float64")
        out.loc[idx, "zone1_roll_std_6"] = roll_std_1.to_numpy(dtype="float64")
        out.loc[idx, "zone2_roll_std_6"] = roll_std_2.to_numpy(dtype="float64")
        out.loc[idx, "zone_diff_1_2"] = diff_1_2.to_numpy(dtype="float64")

    for col in IF_FEATURES:
        fill_val = float(medians.get(col, 0.0))
        series = pd.to_numeric(out[col], errors="coerce").astype("float64")
        arr = series.to_numpy(dtype="float64")
        arr = np.where(np.isfinite(arr), arr, fill_val)
        out[col] = arr

    return out[IF_FEATURES]


def train_and_evaluate_isolation_forest(
    normal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    model_out_path: Path | None = None,
    max_cores: int = MAX_CPU_CORES,
) -> dict[str, Any]:
    """Train Isolation Forest on normal sessions and evaluate on unseen normal/anomaly sessions."""
    n_jobs = cap_n_jobs(2, max_cores)
    X_train = extract_if_features(normal_df)
    if_medians = {col: float(X_train[col].median()) for col in IF_FEATURES}

    X_eval = extract_if_features(eval_df, fallback_medians=if_medians)
    y_true = pd.to_numeric(eval_df["is_anomaly"], errors="raise").to_numpy(dtype=int)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=150,
                    contamination=0.04,
                    max_samples="auto",
                    random_state=42,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )

    with limited_cpu_context(max_cores):
        pipeline.fit(X_train)
        scores = pipeline.decision_function(X_eval)
        preds = pipeline.predict(X_eval)

    roc_auc = float(roc_auc_score(y_true, -scores))
    normal_mask = y_true == 0
    anomaly_mask = y_true == 1

    normal_flagged_rate = (
        float(np.mean(preds[normal_mask] == -1)) if np.any(normal_mask) else 0.0
    )
    anomaly_flagged_rate = (
        float(np.mean(preds[anomaly_mask] == -1)) if np.any(anomaly_mask) else 0.0
    )
    normal_mean_score = float(np.mean(scores[normal_mask])) if np.any(normal_mask) else 0.0
    anomaly_mean_score = float(np.mean(scores[anomaly_mask])) if np.any(anomaly_mask) else 0.0

    session_breakdown: dict[str, Any] = {}
    if "session_id" in eval_df.columns:
        eval_work = eval_df.copy()
        eval_work["_pred"] = preds
        eval_work["_score"] = scores
        for sid, grp in eval_work.groupby("session_id", sort=False):
            flagged = int((grp["_pred"] == -1).sum())
            total = int(len(grp))
            session_breakdown[str(sid)] = {
                "total_rows": total,
                "true_anomaly_rows": int((grp["is_anomaly"] == 1).sum()),
                "flagged_anomalies": flagged,
                "flagged_rate": float(flagged / total) if total > 0 else 0.0,
                "mean_score": float(grp["_score"].mean()) if total > 0 else 0.0,
            }

    if model_out_path is not None:
        model_out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": pipeline,
                "features": list(IF_FEATURES),
                "feature_medians": if_medians,
            },
            model_out_path,
        )

    return {
        "roc_auc": roc_auc,
        "normal_flagged_rate": normal_flagged_rate,
        "anomaly_flagged_rate": anomaly_flagged_rate,
        "normal_mean_score": normal_mean_score,
        "anomaly_mean_score": anomaly_mean_score,
        "session_breakdown": session_breakdown,
        "feature_medians": if_medians,
        "n_train_rows": int(len(X_train)),
        "n_eval_rows": int(len(X_eval)),
    }


def train_and_evaluate_random_forest(
    quality_df: pd.DataFrame,
    model_out_path: Path | None = None,
    max_cores: int = MAX_CPU_CORES,
) -> dict[str, Any]:
    """Train Random Forest quality classifier with unseen-day group split evaluation."""
    n_jobs = cap_n_jobs(2, max_cores)
    days = sorted(quality_df["day_id"].astype(str).unique().tolist())
    if len(days) < 2:
        raise ValueError("quality_df must contain at least 2 distinct day_id values.")

    n_train_days = 5 if len(days) >= 8 else max(1, int(round(len(days) * 5.0 / 8.0)))
    if n_train_days >= len(days):
        n_train_days = len(days) - 1
    train_days = days[:n_train_days]
    test_days = days[n_train_days:]

    train_mask = quality_df["day_id"].astype(str).isin(train_days)
    test_mask = quality_df["day_id"].astype(str).isin(test_days)

    train_df = quality_df.loc[train_mask].copy()
    test_df = quality_df.loc[test_mask].copy()

    X_train = train_df[RF_FEATURES].astype("float64")
    y_train = train_df["quality_class"].astype(str).to_numpy()
    X_test = test_df[RF_FEATURES].astype("float64")
    y_test = test_df["quality_class"].astype(str).to_numpy()

    for split_name, y_split in (("train", y_train), ("test", y_test)):
        present = set(y_split.tolist())
        missing = [cls for cls in QUALITY_CLASSES if cls not in present]
        if missing:
            raise ValueError(
                f"Random Forest {split_name} split missing quality classes: {missing}"
            )

    rf_medians = {col: float(X_train[col].median()) for col in RF_FEATURES}

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=n_jobs,
    )

    with limited_cpu_context(max_cores):
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

    # Majority-class baseline computed directly via Counter and sklearn.metrics
    majority_class = Counter(y_train.tolist()).most_common(1)[0][0]
    y_baseline = np.full(len(y_test), majority_class, dtype=object)

    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    baseline_accuracy = float(accuracy_score(y_test, y_baseline))
    baseline_macro_f1 = float(
        f1_score(y_test, y_baseline, average="macro", zero_division=0)
    )

    labels = list(QUALITY_CLASSES)
    prec, rec, f1_arr, sup = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class_metrics: dict[str, dict[str, float]] = {}
    for idx, cls in enumerate(labels):
        per_class_metrics[cls] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1_arr[idx]),
            "support": int(sup[idx]),
        }

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    feature_importances = {
        feat: float(imp)
        for feat, imp in zip(RF_FEATURES, clf.feature_importances_)
    }

    if model_out_path is not None:
        model_out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": clf,
                "features": list(RF_FEATURES),
                "feature_medians": rf_medians,
                "classes": [str(c) for c in clf.classes_],
            },
            model_out_path,
        )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "baseline_accuracy": baseline_accuracy,
        "baseline_macro_f1": baseline_macro_f1,
        "train_days": train_days,
        "test_days": test_days,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm.tolist(),
        },
        "feature_importances": feature_importances,
        "feature_medians": rf_medians,
        "n_train_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
    }


def _load_if_artifact(model_path: Path | None = None) -> tuple[Any, dict[str, float]]:
    path = Path(model_path) if model_path is not None else DEFAULT_IF_MODEL_PATH
    artifact = joblib.load(path)
    if isinstance(artifact, dict):
        return artifact["pipeline"], dict(artifact.get("feature_medians", {}))
    return artifact, {}


def _load_rf_artifact(
    model_path: Path | None = None,
) -> tuple[Any, list[str], dict[str, float]]:
    path = Path(model_path) if model_path is not None else DEFAULT_RF_MODEL_PATH
    artifact = joblib.load(path)
    if isinstance(artifact, dict):
        return (
            artifact["model"],
            list(artifact.get("features", RF_FEATURES)),
            dict(artifact.get("feature_medians", {})),
        )
    return artifact, list(RF_FEATURES), {}


def predict_anomalies(
    df: pd.DataFrame,
    model_path: Path | None = None,
) -> pd.DataFrame:
    """Run Isolation Forest inference on a session DataFrame within <= 2 CPU cores."""
    if df.empty:
        return pd.DataFrame(columns=["if_score", "if_prediction", "is_anomaly"])

    pipeline, medians = _load_if_artifact(model_path)
    X = extract_if_features(df, fallback_medians=medians)

    with limited_cpu_context(MAX_CPU_CORES):
        scores = pipeline.decision_function(X)
        preds = pipeline.predict(X)

    return pd.DataFrame(
        {
            "if_score": scores.astype("float64"),
            "if_prediction": preds.astype(int),
            "is_anomaly": (preds == -1).astype(bool),
        },
        index=df.index,
    )


def predict_quality(
    df: pd.DataFrame,
    operating_context: Mapping[str, float] | None = None,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Predict 5-class chapati quality using persisted Random Forest and operating context."""
    if df.empty:
        return {
            "latest_prediction": "Good",
            "latest_probabilities": {cls: 0.0 for cls in QUALITY_CLASSES},
            "per_row_predictions": [],
            "class_distribution": {cls: 0 for cls in QUALITY_CLASSES},
            "imputed_features": [],
        }

    clf, features, medians = _load_rf_artifact(model_path)
    ctx = dict(operating_context) if operating_context is not None else {}

    z3_all_missing = (
        "zone3_temp_C" not in df.columns
        or pd.to_numeric(df["zone3_temp_C"], errors="coerce").dropna().empty
    )

    X = pd.DataFrame(index=df.index, columns=features, dtype="float64")
    imputed_features: list[str] = []

    for feat in features:
        if feat in df.columns:
            series = pd.to_numeric(df[feat], errors="coerce").astype("float64")
            if feat in ("zone1_temp_C", "zone2_temp_C", "zone3_temp_C"):
                series = series.ffill().bfill()
            elif feat in ("zone1_rate_C_per_min", "zone2_rate_C_per_min", "zone3_rate_C_per_min"):
                pass
        else:
            series = pd.Series(np.nan, index=df.index, dtype="float64")

        has_missing = bool(series.isna().any())
        if has_missing:
            if feat == "zone3_rate_C_per_min" and z3_all_missing:
                fill_val = float(ctx.get(feat, 0.0))
            elif feat in ctx and ctx[feat] is not None and np.isfinite(float(ctx[feat])):
                fill_val = float(ctx[feat])
            else:
                fill_val = float(medians.get(feat, 0.0))
            series = series.fillna(fill_val)
            imputed_features.append(feat)

        arr = series.to_numpy(dtype="float64")
        arr = np.where(np.isfinite(arr), arr, float(medians.get(feat, 0.0)))
        X[feat] = arr

    with limited_cpu_context(MAX_CPU_CORES):
        proba_matrix = clf.predict_proba(X)
        preds = clf.predict(X)

    class_names = [str(c) for c in clf.classes_]
    latest_probs_raw = proba_matrix[-1]
    prob_lookup = {cls_name: float(prob) for cls_name, prob in zip(class_names, latest_probs_raw)}
    latest_probabilities = {cls: float(prob_lookup.get(cls, 0.0)) for cls in QUALITY_CLASSES}

    per_row_predictions = [str(p) for p in preds]
    counts = Counter(per_row_predictions)
    class_distribution = {cls: int(counts.get(cls, 0)) for cls in QUALITY_CLASSES}

    return {
        "latest_prediction": str(per_row_predictions[-1]),
        "latest_probabilities": latest_probabilities,
        "per_row_predictions": per_row_predictions,
        "class_distribution": class_distribution,
        "imputed_features": imputed_features,
    }


def _render_evaluation_report(
    metrics: dict[str, Any],
) -> str:
    """Render an academic Markdown evaluation report for presentation review."""
    if_m = metrics["isolation_forest"]
    rf_m = metrics["random_forest"]
    s4 = if_m["session_04_summary"]

    lines = [
        "# Model Evaluation Report: Sunshine Industries SS09 SLIM IoT Monitoring",
        "",
        "## 1. Execution Environment & CPU Resource Governance",
        "",
        f"- **Maximum Configured CPU Cores:** `{metrics['cpu_limit']['max_cores']}`",
        "- **Applied Thread Controls:** "
        + ", ".join(f"`{k}={v}`" for k, v in metrics["cpu_limit"]["env_vars"].items()),
        "- **Parallelism Backend:** `joblib` threading backend capped at `n_jobs=2` with `threadpoolctl` limit `2`.",
        "",
        "## 2. Isolation Forest — Unsupervised Thermal Anomaly Detection",
        "",
        "The Isolation Forest pipeline (`StandardScaler` + `IsolationForest`, `n_estimators=150`, "
        "`contamination=0.04`) was calibrated exclusively on normal production operating sessions "
        "(`data/training/normal_calibration_sessions.csv`) and evaluated on held-out operating sessions "
        "(`data/training/anomaly_eval_sessions.csv`) plus the primary ESP32 field recording (`session_04 (1).csv`).",
        "",
        "| Evaluation Metric | Value |",
        "| --- | ---: |",
        f"| Held-out ROC-AUC | {if_m['roc_auc']:.4f} |",
        f"| Normal Session Flagged Rate (`session_03`) | {if_m['normal_flagged_rate'] * 100:.2f}% |",
        f"| Anomalous Regimes Flagged Rate (`session_05`–`session_08`) | {if_m['anomaly_flagged_rate'] * 100:.2f}% |",
        f"| Normal Mean Decision Score | {if_m['normal_mean_score']:.4f} |",
        f"| Anomalous Mean Decision Score | {if_m['anomaly_mean_score']:.4f} |",
        "",
        "### Per-Session Held-Out Breakdown",
        "",
        "| Session ID | Rows | Flagged Anomalies | Flagged Rate | Mean Score |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for sid, stats in if_m["session_breakdown"].items():
        lines.append(
            f"| `{sid}` | {stats['total_rows']} | {stats['flagged_anomalies']} | "
            f"{stats['flagged_rate'] * 100:.2f}% | {stats['mean_score']:.4f} |"
        )

    lines.extend(
        [
            "",
            "### Primary ESP32 Field Recording (`session_04 (1).csv`)",
            "",
            f"- **Total Readings:** {s4['total_rows']}",
            f"- **Flagged Anomalies:** {s4['flagged_anomalies']} ({s4['flagged_rate'] * 100:.2f}%)",
            f"- **Mean Decision Score:** {s4['mean_score']:.4f}",
            "",
            "## 3. Random Forest — Multi-Class Chapati Quality Prediction",
            "",
            "The Random Forest classifier (`n_estimators=150`, `max_depth=14`, `min_samples_leaf=3`, "
            "`class_weight='balanced_subsample'`) was trained on 5 operating days "
            f"(`{', '.join(rf_m['train_days'])}`) and evaluated on 3 unseen operating days "
            f"(`{', '.join(rf_m['test_days'])}`).",
            "",
            "| Metric | Random Forest | Majority-Class Baseline |",
            "| --- | ---: | ---: |",
            f"| Accuracy | {rf_m['accuracy']:.4f} | {rf_m['baseline_accuracy']:.4f} |",
            f"| Macro-F1 | {rf_m['macro_f1']:.4f} | {rf_m['baseline_macro_f1']:.4f} |",
            f"| Weighted-F1 | {rf_m['weighted_f1']:.4f} | — |",
            "",
            "### Per-Class Held-Out Performance",
            "",
            "| Quality Class | Precision | Recall | F1-Score | Support |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )

    for cls, cstats in rf_m["per_class_metrics"].items():
        lines.append(
            f"| {cls} | {cstats['precision']:.4f} | {cstats['recall']:.4f} | "
            f"{cstats['f1']:.4f} | {cstats['support']} |"
        )

    lines.extend(
        [
            "",
            "### Feature Importances",
            "",
            "| Feature | Importance |",
            "| --- | ---: |",
        ]
    )
    sorted_imps = sorted(
        rf_m["feature_importances"].items(), key=lambda item: item[1], reverse=True
    )
    for feat, imp in sorted_imps:
        lines.append(f"| `{feat}` | {imp:.4f} |")

    lines.extend(
        [
            "",
            "## 4. Monitoring-Only Operational Principle",
            "",
            "Both models operate strictly in a read-only advisory capacity alongside the provisional "
            "rule-based thresholds (Zone 1 normal `39.5–135.5°C`, burning `>= 173.0°C`; "
            "Zone 2 normal `25.0–56.5°C`, burning `>= 158.0°C`). No automated actuation of gas valves, "
            "heaters, or conveyor drive circuits is performed.",
            "",
        ]
    )
    return "\n".join(lines)


def run_training_and_evaluation(
    project_root: Path | None = None,
    max_cores: int = MAX_CPU_CORES,
) -> dict[str, Any]:
    """Train IF and RF models within max_cores, persist artifacts, and write reports."""
    env_vars = enforce_cpu_limit(max_cores)

    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    training_dir = root / "data" / "training" if project_root is not None else TRAINING_DIR
    models_dir = root / "models" if project_root is not None else MODELS_DIR
    reports_dir = root / "reports" if project_root is not None else REPORTS_DIR
    real_csv_path = (
        root / REAL_SESSION_PATH.name if project_root is not None else REAL_SESSION_PATH
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    normal_df = load_session_csv(training_dir / "normal_calibration_sessions.csv")
    eval_parsed = load_session_csv(training_dir / "anomaly_eval_sessions.csv")
    eval_parsed["is_anomaly"] = pd.to_numeric(
        eval_parsed["is_anomaly"], errors="raise"
    ).astype(int)

    quality_df = pd.read_csv(training_dir / "quality_operating_logs.csv")

    if_model_path = models_dir / "isolation_forest.joblib"
    rf_model_path = models_dir / "random_forest_quality.joblib"

    if_metrics = train_and_evaluate_isolation_forest(
        normal_df, eval_parsed, model_out_path=if_model_path, max_cores=max_cores
    )
    rf_metrics = train_and_evaluate_random_forest(
        quality_df, model_out_path=rf_model_path, max_cores=max_cores
    )

    s4_df = load_session_csv(real_csv_path)
    s4_preds = predict_anomalies(s4_df, model_path=if_model_path)
    s4_total = int(len(s4_preds))
    s4_flagged = int(s4_preds["is_anomaly"].sum())
    session_04_summary = {
        "total_rows": s4_total,
        "flagged_anomalies": s4_flagged,
        "flagged_rate": float(s4_flagged / s4_total) if s4_total > 0 else 0.0,
        "mean_score": float(s4_preds["if_score"].mean()) if s4_total > 0 else 0.0,
    }

    model_metadata = {
        "max_cpu_cores": int(max_cores),
        "if_features": list(IF_FEATURES),
        "if_feature_medians": if_metrics["feature_medians"],
        "rf_features": list(RF_FEATURES),
        "rf_feature_medians": rf_metrics["feature_medians"],
        "quality_classes": list(QUALITY_CLASSES),
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2), encoding="utf-8"
    )

    evaluation_metrics = {
        "cpu_limit": {
            "max_cores": int(max_cores),
            "env_vars": env_vars,
        },
        "isolation_forest": {
            "roc_auc": if_metrics["roc_auc"],
            "normal_flagged_rate": if_metrics["normal_flagged_rate"],
            "anomaly_flagged_rate": if_metrics["anomaly_flagged_rate"],
            "normal_mean_score": if_metrics["normal_mean_score"],
            "anomaly_mean_score": if_metrics["anomaly_mean_score"],
            "session_breakdown": if_metrics["session_breakdown"],
            "session_04_summary": session_04_summary,
        },
        "random_forest": {
            "accuracy": rf_metrics["accuracy"],
            "macro_f1": rf_metrics["macro_f1"],
            "weighted_f1": rf_metrics["weighted_f1"],
            "baseline_accuracy": rf_metrics["baseline_accuracy"],
            "baseline_macro_f1": rf_metrics["baseline_macro_f1"],
            "train_days": rf_metrics["train_days"],
            "test_days": rf_metrics["test_days"],
            "per_class_metrics": rf_metrics["per_class_metrics"],
            "confusion_matrix": rf_metrics["confusion_matrix"],
            "feature_importances": rf_metrics["feature_importances"],
        },
    }
    (reports_dir / "evaluation_metrics.json").write_text(
        json.dumps(evaluation_metrics, indent=2), encoding="utf-8"
    )

    report_md = _render_evaluation_report(evaluation_metrics)
    (reports_dir / "model_evaluation_report.md").write_text(report_md, encoding="utf-8")

    return evaluation_metrics
