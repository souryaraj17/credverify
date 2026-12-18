"""Train, compare, evaluate, and persist the Feature 1 Document Tamper Detection model."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.tamper_detection.scorer import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    clear_tamper_model_cache,
)
from scripts.prepare_tamper_dataset import (  # noqa: E402
    PROCESSED_CSV,
    extract_features_to_csv,
)

METRICS_PATH = ROOT_DIR / "artifacts" / "tamper_metrics.json"
PLOTS_DIR = ROOT_DIR / "artifacts" / "plots"


def _evaluate_candidate(
    name: str,
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, Any], np.ndarray]:
    """Fit candidate pipeline and compute Precision, Recall, F1, FPR, ROC-AUC, and CM."""
    pipeline.fit(x_train, y_train)
    probs = pipeline.predict_proba(x_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    metrics = {
        "model": name,
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "false_positive_rate": round(fpr, 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }
    return metrics, probs


def _save_plots(
    y_test: pd.Series,
    probs_by_model: dict[str, np.ndarray],
    best_name: str,
    best_cm: dict[str, int],
    plots_dir: Path,
) -> None:
    """Save ROC curve and Confusion Matrix PNG plots for the report and deliverables."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ROC Curve comparing Logistic Regression and Random Forest
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for model_name, probs in probs_by_model.items():
        fpr_arr, tpr_arr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        ax.plot(fpr_arr, tpr_arr, linewidth=2, label=f"{model_name} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Tamper Detection ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(plots_dir / "tamper_roc_curve.png", dpi=150)
    plt.close(fig)

    # Confusion Matrix heatmap for selected best model
    cm_arr = np.array([[best_cm["tn"], best_cm["fp"]], [best_cm["fn"], best_cm["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    labels = ["Genuine (0)", "Tampered (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix ({best_name})")
    for i in range(2):
        for j in range(2):
            val = cm_arr[i, j]
            ax.text(j, i, str(val), ha="center", va="center", color="white" if val > cm_arr.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(plots_dir / "tamper_confusion_matrix.png", dpi=150)
    plt.close(fig)


def train_tamper_model(
    *,
    features_csv: Path = PROCESSED_CSV,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    plots_dir: Path = PLOTS_DIR,
) -> dict[str, Any]:
    """Train Logistic Regression & Random Forest models and save the best artifact."""
    if not features_csv.is_file():
        extract_features_to_csv(features_csv)

    df = pd.read_csv(features_csv)
    x = df[FEATURE_COLUMNS].astype(float)
    y = df["label"].astype(int)
    sources = df["source"].astype(str) if "source" in df.columns else pd.Series(["unknown"] * len(df))

    stratify_key = sources + "_" + y.astype(str)
    if (stratify_key.value_counts() < 2).any():
        stratify_key = y

    x_train, x_test, y_train, y_test, _src_train, src_test = train_test_split(
        x, y, sources, test_size=0.20, stratify=stratify_key, random_state=42
    )

    candidates = {
        "logistic_regression": CalibratedClassifierCV(
            estimator=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced", max_iter=1000, random_state=42
                        ),
                    ),
                ]
            ),
            method="sigmoid",
            cv=5,
        ),
        "random_forest": CalibratedClassifierCV(
            estimator=Pipeline(
                [
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=8,
                            min_samples_leaf=4,
                            class_weight="balanced",
                            random_state=42,
                        ),
                    ),
                ]
            ),
            method="sigmoid",
            cv=5,
        ),
    }

    results: dict[str, dict[str, Any]] = {}
    probs_by_model: dict[str, np.ndarray] = {}
    for name, pipe in candidates.items():
        metrics, probs = _evaluate_candidate(name, pipe, x_train, y_train, x_test, y_test)
        results[name] = metrics
        probs_by_model[name] = probs

    # Prefer highest ROC-AUC, breaking ties by F1 then lower FPR
    best_name = max(
        results.keys(),
        key=lambda k: (
            results[k]["roc_auc"],
            results[k]["f1"],
            -results[k]["false_positive_rate"],
        ),
    )
    best_pipeline = candidates[best_name]
    best_metrics = results[best_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "feature_columns": list(FEATURE_COLUMNS),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "metrics": best_metrics,
    }
    joblib.dump(bundle, model_path)
    clear_tamper_model_cache()

    best_probs = probs_by_model[best_name]
    by_source: dict[str, dict[str, Any]] = {}
    for src_name in sorted(src_test.unique()):
        mask = (src_test == src_name).to_numpy()
        y_sub = y_test.to_numpy()[mask]
        p_sub = best_probs[mask]
        pred_sub = (p_sub >= 0.5).astype(int)
        tn_s, fp_s, fn_s, tp_s = confusion_matrix(y_sub, pred_sub, labels=[0, 1]).ravel()
        fpr_s = float(fp_s / (fp_s + tn_s)) if (fp_s + tn_s) > 0 else 0.0
        auc_s = float(roc_auc_score(y_sub, p_sub)) if len(np.unique(y_sub)) > 1 else None
        by_source[src_name] = {
            "test_rows": int(mask.sum()),
            "precision": round(float(precision_score(y_sub, pred_sub, zero_division=0)), 4),
            "recall": round(float(recall_score(y_sub, pred_sub, zero_division=0)), 4),
            "f1": round(float(f1_score(y_sub, pred_sub, zero_division=0)), 4),
            "false_positive_rate": round(fpr_s, 4),
            "roc_auc": round(auc_s, 4) if auc_s is not None else None,
            "confusion_matrix": {"tn": int(tn_s), "fp": int(fp_s), "fn": int(fn_s), "tp": int(tp_s)},
        }

    metrics_payload = {
        "selected_model": best_name,
        "dataset_rows": int(len(df)),
        "source_counts": {str(k): int(v) for k, v in sources.value_counts().items()},
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "feature_columns": list(FEATURE_COLUMNS),
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1": best_metrics["f1"],
        "false_positive_rate": best_metrics["false_positive_rate"],
        "roc_auc": best_metrics["roc_auc"],
        "confusion_matrix": best_metrics["confusion_matrix"],
        "by_source": by_source,
        "models": results,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    _save_plots(
        y_test,
        probs_by_model,
        best_name,
        best_metrics["confusion_matrix"],
        plots_dir,
    )

    print(
        f"Selected tamper model: {best_name} | "
        f"Precision={best_metrics['precision']} Recall={best_metrics['recall']} "
        f"FPR={best_metrics['false_positive_rate']} ROC-AUC={best_metrics['roc_auc']}"
    )
    return metrics_payload


if __name__ == "__main__":
    train_tamper_model()
