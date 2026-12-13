"""Black-box acceptance tests for Isolation Forest and Random Forest artifacts and inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from chapati_monitor.config import (
    MODELS_DIR,
    QUALITY_CLASSES,
    REPORTS_DIR,
    SESSIONS_DIR,
    TRAINING_DIR,
)
from chapati_monitor.data_loader import load_session_csv
from chapati_monitor.ml_pipeline import (
    IF_FEATURES,
    RF_FEATURES,
    _load_if_artifact,
    _load_rf_artifact,
    extract_if_features,
    predict_anomalies,
    predict_quality,
    train_and_evaluate_random_forest,
)


def test_persisted_artifacts_and_evaluation_metrics():
    if_model_path = MODELS_DIR / "isolation_forest.joblib"
    rf_model_path = MODELS_DIR / "random_forest_quality.joblib"
    metadata_path = MODELS_DIR / "model_metadata.json"
    metrics_path = REPORTS_DIR / "evaluation_metrics.json"
    report_md_path = REPORTS_DIR / "model_evaluation_report.md"

    for artifact in (
        if_model_path,
        rf_model_path,
        metadata_path,
        metrics_path,
        report_md_path,
    ):
        assert artifact.exists(), f"Missing persisted artifact: {artifact}"

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["max_cpu_cores"] == 2
    assert metadata["if_features"] == IF_FEATURES
    assert metadata["rf_features"] == RF_FEATURES
    assert metadata["quality_classes"] == list(QUALITY_CLASSES)
    assert set(metadata["if_feature_medians"].keys()) == set(IF_FEATURES)
    assert set(metadata["rf_feature_medians"].keys()) == set(RF_FEATURES)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["cpu_limit"]["max_cores"] == 2
    assert all(val == "2" for val in metrics["cpu_limit"]["env_vars"].values())

    if_m = metrics["isolation_forest"]
    assert if_m["roc_auc"] >= 0.85
    assert if_m["anomaly_flagged_rate"] > if_m["normal_flagged_rate"] * 3.0
    assert if_m["normal_mean_score"] > if_m["anomaly_mean_score"]
    assert if_m["session_04_summary"]["total_rows"] == 165

    rf_m = metrics["random_forest"]
    assert rf_m["accuracy"] >= 0.80
    assert rf_m["macro_f1"] >= 0.80
    assert rf_m["accuracy"] - rf_m["baseline_accuracy"] >= 0.45
    assert rf_m["macro_f1"] - rf_m["baseline_macro_f1"] >= 0.45
    assert set(rf_m["train_days"]).isdisjoint(set(rf_m["test_days"]))
    assert set(rf_m["per_class_metrics"].keys()) == set(QUALITY_CLASSES)
    for cls in QUALITY_CLASSES:
        cls_metrics = rf_m["per_class_metrics"][cls]
        assert cls_metrics["support"] > 0
        assert cls_metrics["f1"] >= 0.70
    assert rf_m["confusion_matrix"]["labels"] == list(QUALITY_CLASSES)
    assert len(rf_m["confusion_matrix"]["matrix"]) == 5


def test_held_out_evaluation_from_saved_artifacts():
    # Direct verification of saved Isolation Forest artifact against held-out eval dataset
    eval_df = load_session_csv(TRAINING_DIR / "anomaly_eval_sessions.csv")
    if_preds = predict_anomalies(eval_df)
    y_true = eval_df["is_anomaly"].to_numpy(dtype=int)
    roc_auc = roc_auc_score(y_true, -if_preds["if_score"].to_numpy())
    assert roc_auc >= 0.85

    normal_rate = float(if_preds.loc[y_true == 0, "is_anomaly"].mean())
    anomaly_rate = float(if_preds.loc[y_true == 1, "is_anomaly"].mean())
    assert anomaly_rate > normal_rate * 3.0

    # Direct verification of saved Random Forest artifact on unseen test_days
    metrics = json.loads((REPORTS_DIR / "evaluation_metrics.json").read_text(encoding="utf-8"))
    test_days = set(metrics["random_forest"]["test_days"])
    quality_df = pd.read_csv(TRAINING_DIR / "quality_operating_logs.csv")
    test_df = quality_df[quality_df["day_id"].astype(str).isin(test_days)].copy()

    clf, features, _ = _load_rf_artifact()
    y_test = test_df["quality_class"].astype(str).to_numpy()
    y_pred = clf.predict(test_df[features].astype("float64"))
    assert accuracy_score(y_test, y_pred) >= 0.80
    assert f1_score(y_test, y_pred, average="macro") >= 0.80


def test_isolation_forest_inference_on_session_04_and_showcase(real_session_df: pd.DataFrame):
    s4_res = predict_anomalies(real_session_df)
    assert len(s4_res) == 165
    assert list(s4_res.columns) == ["if_score", "if_prediction", "is_anomaly"]
    assert np.isfinite(s4_res["if_score"]).all()
    assert set(s4_res["if_prediction"].unique()).issubset({-1, 1})
    assert (s4_res["is_anomaly"] == (s4_res["if_prediction"] == -1)).all()
    assert s4_res["is_anomaly"].sum() > 0

    normal_s = load_session_csv(SESSIONS_DIR / "session_03_evening_calibrated.csv")
    overheat_s = load_session_csv(SESSIONS_DIR / "session_05_zone1_overheat.csv")
    drift_s = load_session_csv(SESSIONS_DIR / "session_08_probe_drift_instability.csv")

    normal_res = predict_anomalies(normal_s)
    overheat_res = predict_anomalies(overheat_s)
    drift_res = predict_anomalies(drift_s)

    assert normal_res["if_score"].mean() > overheat_res["if_score"].mean()
    assert normal_res["if_score"].mean() > drift_res["if_score"].mean()
    assert drift_res["is_anomaly"].mean() > normal_res["is_anomaly"].mean() * 3.0


def test_isolation_forest_edge_cases_nan_1_row_and_empty():
    empty_res = predict_anomalies(pd.DataFrame())
    assert empty_res.empty
    assert list(empty_res.columns) == ["if_score", "if_prediction", "is_anomaly"]

    # 1-row DataFrame
    one_row = pd.DataFrame(
        [
            {
                "timestamp": "2026-12-12T10:00:00+05:30",
                "session_id": "single_row",
                "zone1_temp_C": 112.0,
                "zone2_temp_C": 46.0,
            }
        ]
    )
    one_res = predict_anomalies(one_row)
    assert len(one_res) == 1
    assert np.isfinite(one_res["if_score"]).all()

    # Isolated NaNs + completely missing zone2 column values fall back cleanly via medians
    _, medians = _load_if_artifact()
    nan_df = pd.DataFrame(
        [
            {
                "timestamp": "2026-12-12T10:00:00+05:30",
                "session_id": "nan_sess",
                "zone1_temp_C": 110.0,
                "zone2_temp_C": np.nan,
            },
            {
                "timestamp": "2026-12-12T10:00:05+05:30",
                "session_id": "nan_sess",
                "zone1_temp_C": np.nan,
                "zone2_temp_C": np.nan,
            },
            {
                "timestamp": "2026-12-12T10:00:10+05:30",
                "session_id": "nan_sess",
                "zone1_temp_C": 111.5,
                "zone2_temp_C": np.nan,
            },
        ]
    )
    feats = extract_if_features(nan_df, fallback_medians=medians)
    assert np.isfinite(feats.to_numpy()).all()
    nan_res = predict_anomalies(nan_df)
    assert len(nan_res) == 3
    assert np.isfinite(nan_res["if_score"]).all()


def test_random_forest_inference_missing_vs_present_zone3(real_session_df: pd.DataFrame):
    # Empty check
    empty_res = predict_quality(pd.DataFrame())
    assert empty_res["per_row_predictions"] == []
    assert set(empty_res["latest_probabilities"].keys()) == set(QUALITY_CLASSES)

    # session_04 (1).csv: zone3_temp_C and manual valve/voltage columns absent
    s4_res = predict_quality(
        real_session_df,
        operating_context={
            "knob_upper": 0.70,
            "knob_middle": 0.85,
            "knob_lower": 0.55,
            "supply_voltage_V": 240.0,
        },
    )
    assert s4_res["latest_prediction"] in QUALITY_CLASSES
    assert len(s4_res["per_row_predictions"]) == 165
    assert sum(s4_res["class_distribution"].values()) == 165
    assert set(s4_res["latest_probabilities"].keys()) == set(QUALITY_CLASSES)
    assert sum(s4_res["latest_probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert "zone3_temp_C" in s4_res["imputed_features"]
    assert "zone3_rate_C_per_min" in s4_res["imputed_features"]
    assert "knob_upper" in s4_res["imputed_features"]
    assert "supply_voltage_V" in s4_res["imputed_features"]

    # Showcase sessions with full features present (zone3_temp_C + knobs + voltage)
    good_df = load_session_csv(SESSIONS_DIR / "session_01_morning_steady.csv")
    good_res = predict_quality(good_df)
    assert good_res["imputed_features"] == []
    assert good_res["latest_prediction"] == "Good"

    overheat_df = load_session_csv(SESSIONS_DIR / "session_05_zone1_overheat.csv")
    overheat_res = predict_quality(overheat_df)
    assert overheat_res["imputed_features"] == []
    assert overheat_res["latest_prediction"] in {"Slightly burnt", "Burnt"}

    low_df = load_session_csv(SESSIONS_DIR / "session_07_low_heat_underbaked.csv")
    low_res = predict_quality(low_df)
    assert low_res["imputed_features"] == []
    assert low_res["latest_prediction"] in {"Pale", "Dropped"}


def test_random_forest_retrain_under_two_cores(tmp_path: Path):
    quality_df = pd.read_csv(TRAINING_DIR / "quality_operating_logs.csv")
    metrics = train_and_evaluate_random_forest(
        quality_df,
        model_out_path=tmp_path / "rf_check.joblib",
        max_cores=2,
    )
    assert (tmp_path / "rf_check.joblib").exists()
    assert metrics["accuracy"] >= 0.80
    assert metrics["macro_f1"] >= 0.80
