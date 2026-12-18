"""Train and evaluate the CredVerify Document Tampering Detection classifier.

Loads genuine (untampered) and tampered salary slips / ID proofs from:
  1. `data/tamper_dataset/untampered/` and `data/tamper_dataset/tampered/` (primary)
  2. `data/synthetic_docs/untampered data/` and `data/synthetic_docs/tampered data/` (fallback)

Extracts metadata, PDF structural, EXIF/ELA, and font/credential-level features,
compares Logistic Regression and Random Forest with stratified train/test split and
cross-validation, prints full evaluation metrics, and saves `models/tamper_model.joblib`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.tamper_detection.scorer import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    clear_tamper_model_cache,
    extract_document_features,
)

SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
METRICS_PATH = ROOT_DIR / "artifacts" / "tamper_metrics.json"
FEATURES_CSV_PATH = ROOT_DIR / "data" / "processed" / "tamper_features.csv"

DEFAULT_DATASET_CANDIDATES: tuple[tuple[Path, Path], ...] = (
    (ROOT_DIR / "data" / "tamper_dataset" / "untampered", ROOT_DIR / "data" / "tamper_dataset" / "tampered"),
    (ROOT_DIR / "data" / "synthetic_docs" / "untampered data", ROOT_DIR / "data" / "synthetic_docs" / "tampered data"),
)


def resolve_dataset_dirs(
    untampered_dir: Optional[Path] = None,
    tampered_dir: Optional[Path] = None,
) -> tuple[Path, Path]:
    """Locate untampered and tampered document directories."""
    if untampered_dir and tampered_dir:
        return untampered_dir, tampered_dir

    for u_dir, t_dir in DEFAULT_DATASET_CANDIDATES:
        if u_dir.is_dir() and t_dir.is_dir():
            return u_dir, t_dir

    searched = ", ".join(f"({u}, {t})" for u, t in DEFAULT_DATASET_CANDIDATES)
    raise FileNotFoundError(
        f"Could not find untampered/tampered dataset folders. Searched: {searched}"
    )


def load_dataset_dataframe(
    untampered_dir: Path,
    tampered_dir: Path,
) -> pd.DataFrame:
    """Extract the consistent numerical feature vector for every document in both folders."""
    rows: list[dict[str, Any]] = []
    for folder, label, label_name in (
        (untampered_dir, 0, "untampered"),
        (tampered_dir, 1, "tampered"),
    ):
        files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        print(f"Found {len(files)} {label_name} document(s) in {folder}")
        for doc_path in files:
            feats, _meta, _ela, _font, _ocr = extract_document_features(
                doc_path,
                doc_type="salary_slip",
                save_heatmap=False,
            )
            row = {col: float(feats.get(col) or 0.0) for col in FEATURE_COLUMNS}
            row["filename"] = doc_path.name
            row["source"] = label_name
            row["label"] = label
            rows.append(row)

    if not rows:
        raise ValueError("No supported PDF/image files found in the dataset folders.")

    df = pd.DataFrame(rows)
    FEATURES_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CSV_PATH, index=False)
    return df


def train_and_save_model(
    *,
    untampered_dir: Optional[Path] = None,
    tampered_dir: Optional[Path] = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Train Logistic Regression & Random Forest on extracted features and persist best model."""
    u_dir, t_dir = resolve_dataset_dirs(untampered_dir, tampered_dir)
    df = load_dataset_dataframe(u_dir, t_dir)

    x = df[FEATURE_COLUMNS].astype(float)
    y = df["label"].astype(int)

    class_counts = y.value_counts()
    min_class = int(class_counts.min())
    if len(class_counts) < 2 or min_class < 2:
        raise ValueError("Need at least 2 samples in both untampered and tampered classes.")

    test_size = 0.30 if len(df) <= 30 else 0.20
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=42
    )

    cv_splits = max(2, min(5, min_class))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    candidates: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=6,
                        min_samples_leaf=1,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    results: dict[str, dict[str, Any]] = {}
    for name, pipe in candidates.items():
        cv_scores = cross_validate(
            pipe,
            x,
            y,
            cv=cv,
            scoring=("accuracy", "precision", "recall", "f1"),
            error_score="raise",
        )
        pipe.fit(x_train, y_train)
        probs = pipe.predict_proba(x_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
        auc = float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else 1.0

        results[name] = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(auc, 4),
            "cv_folds": cv_splits,
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    # Pick highest CV F1, then holdout ROC-AUC, preferring logistic_regression for calibrated probabilities on ties
    best_name = max(
        results.keys(),
        key=lambda k: (
            results[k]["cv_f1_mean"],
            results[k]["roc_auc"],
            results[k]["f1"],
            1 if k == "logistic_regression" else 0,
        ),
    )

    # Refit selected pipeline on full dataset before saving for production inference
    best_pipeline = candidates[best_name]
    best_pipeline.fit(x, y)
    best_metrics = results[best_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": best_name,
        "pipeline": best_pipeline,
        "feature_columns": list(FEATURE_COLUMNS),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "metrics": best_metrics,
    }
    joblib.dump(bundle, model_path)
    clear_tamper_model_cache()

    payload = {
        "selected_model": best_name,
        "dataset_rows": int(len(df)),
        "class_counts": {"untampered": int(class_counts.get(0, 0)), "tampered": int(class_counts.get(1, 0))},
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "feature_columns": list(FEATURE_COLUMNS),
        "accuracy": best_metrics["accuracy"],
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1": best_metrics["f1"],
        "roc_auc": best_metrics["roc_auc"],
        "cv_folds": best_metrics["cv_folds"],
        "cv_accuracy_mean": best_metrics["cv_accuracy_mean"],
        "cv_f1_mean": best_metrics["cv_f1_mean"],
        "confusion_matrix": best_metrics["confusion_matrix"],
        "models": results,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Tamper Detection Training Summary ===")
    print(f"Dataset: {len(df)} documents ({payload['class_counts']['untampered']} untampered, {payload['class_counts']['tampered']} tampered)")
    print(f"Split: {len(x_train)} train / {len(x_test)} test | {cv_splits}-fold Stratified CV")
    for name, m in results.items():
        cm = m["confusion_matrix"]
        print(
            f"  [{name}] Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f} | "
            f"CV-Acc={m['cv_accuracy_mean']:.4f} | CM(TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']})"
        )
    print(f"\nSelected model: {best_name}")
    print(f"Saved model bundle to: {model_path}")
    print(f"Saved metrics report to: {metrics_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CredVerify document tamper detection model.")
    parser.add_argument("--untampered-dir", type=Path, default=None, help="Folder of genuine documents")
    parser.add_argument("--tampered-dir", type=Path, default=None, help="Folder of tampered documents")
    parser.add_argument("--output-model", type=Path, default=DEFAULT_MODEL_PATH, help="Output joblib model path")
    args = parser.parse_args()
    train_and_save_model(
        untampered_dir=args.untampered_dir,
        tampered_dir=args.tampered_dir,
        model_path=args.output_model,
    )


if __name__ == "__main__":
    main()
