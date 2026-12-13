"""Prepare machine operating datasets, train ML models (<= 2 CPU cores), and write reports."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chapati_monitor.cpu_limit import MAX_CPU_CORES, enforce_cpu_limit  # noqa: E402

enforce_cpu_limit(MAX_CPU_CORES)

from chapati_monitor.ml_pipeline import run_training_and_evaluation  # noqa: E402
from chapati_monitor.session_builder import build_all_datasets  # noqa: E402


def main() -> None:
    written = build_all_datasets(PROJECT_ROOT, seed=42)
    metrics = run_training_and_evaluation(PROJECT_ROOT, max_cores=MAX_CPU_CORES)

    if_m = metrics["isolation_forest"]
    rf_m = metrics["random_forest"]
    s4_m = if_m["session_04_summary"]

    print(f"Prepared {len(written)} session and operating-log CSV files.")
    print(
        f"Isolation Forest -> ROC-AUC: {if_m['roc_auc']:.4f}, "
        f"Normal flagged: {if_m['normal_flagged_rate']:.4f}, "
        f"Anomaly flagged: {if_m['anomaly_flagged_rate']:.4f}"
    )
    print(
        f"Session 04 IF Summary -> {s4_m['flagged_anomalies']}/{s4_m['total_rows']} "
        f"flagged ({s4_m['flagged_rate'] * 100:.2f}%), mean score: {s4_m['mean_score']:.4f}"
    )
    print(
        f"Random Forest -> Accuracy: {rf_m['accuracy']:.4f} (baseline {rf_m['baseline_accuracy']:.4f}), "
        f"Macro-F1: {rf_m['macro_f1']:.4f} (baseline {rf_m['baseline_macro_f1']:.4f})"
    )


if __name__ == "__main__":
    main()
