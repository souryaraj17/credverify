"""Train, compare, calibrate and serialise the CredVerify credit-risk model.

Usage (from the repository root):

    python -m app.services.risk_engine.train_risk_model            # synthetic data or data/loan_dataset.csv
    python -m app.services.risk_engine.train_risk_model --data path/to/lending_club.csv
    python scripts/train_risk_model.py                              # thin wrapper

Pipeline: engineered features -> ColumnTransformer (median impute + scale numeric,
most-frequent impute + one-hot categorical) -> classifier with balanced class
weights -> sigmoid calibration (5-fold, preprocessing refit inside every fold so
there is zero leakage). Logistic Regression and Random Forest are compared on a
stratified hold-out split; the winner (ROC-AUC, Brier as tie-breaker) is saved
with metadata and an evaluation report.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.services.risk_engine import config
from app.services.risk_engine.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_FIELDS,
    engineer_features,
)
from app.services.risk_engine.synthetic_data import generate_synthetic_loans

logger = logging.getLogger(__name__)

# Threshold used for the classification metrics in the report: PD >= 0.30 is the
# boundary where pricing moves into the High / Very High bands.
REPORT_THRESHOLD = 0.30
BACKGROUND_ROWS = 100


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
_LC_PURPOSE_MAP = {
    "home_improvement": "Home", "house": "Home", "educational": "Education", "car": "Vehicle",
    "small_business": "Business", "debt_consolidation": "Personal", "credit_card": "Personal",
}


def _adapt_lending_club(df: pd.DataFrame) -> pd.DataFrame:
    """Map common Lending Club columns onto CredVerify's 7 raw applicant fields."""
    status = df["loan_status"].astype(str).str.lower()
    keep = status.str.contains("fully paid|charged off|default")
    df = df.loc[keep].copy()
    status = status.loc[keep]
    emp_len = (
        df.get("emp_length", pd.Series(index=df.index, dtype=object)).astype(str)
        .str.extract(r"(\d+)")[0].astype(float)
    )
    term = df["term"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    return pd.DataFrame(
        {
            "loan_purpose": df.get("purpose", "Personal").map(_LC_PURPOSE_MAP).fillna("Personal"),
            "amount_requested": df["loan_amnt"].astype(float),
            "tenure_months": term,
            "monthly_income": df["annual_inc"].astype(float) / 12.0,
            "employment_type": "Salaried",
            "years_employed": emp_len,
            "age": np.nan,  # not provided by Lending Club; imputed by the pipeline
            "default": status.str.contains("charged off|default").astype(int),
        }
    ).dropna(subset=["amount_requested", "tenure_months", "monthly_income"])


def load_training_data(data_path: Optional[Path] = None, n_rows: int = config.SYNTHETIC_ROWS,
                       seed: int = config.RANDOM_SEED) -> tuple[pd.DataFrame, str]:
    """Return (raw dataframe with `default` label, source description)."""
    candidate = data_path or (config.DATA_DIR / config.DEFAULT_DATASET_FILENAME)
    if candidate and Path(candidate).is_file():
        df = pd.read_csv(candidate, low_memory=False)
        if {"loan_amnt", "annual_inc", "loan_status", "term"}.issubset(df.columns):
            return _adapt_lending_club(df), f"lending_club:{Path(candidate).name}"
        missing = [c for c in (*RAW_FIELDS, "default") if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset {candidate} is missing columns: {missing}")
        return df[[*RAW_FIELDS, "default"]].copy(), f"csv:{Path(candidate).name}"
    return generate_synthetic_loans(n_rows=n_rows, seed=seed), f"synthetic(n={n_rows},seed={seed})"


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)],
        verbose_feature_names_out=False,
    )


def build_candidates(seed: int, fast: bool = False) -> dict[str, Pipeline]:
    n_trees = 60 if fast else 250
    return {
        "logistic_regression": Pipeline(
            [
                ("pre", build_preprocessor()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("pre", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=n_trees,
                        max_depth=8,
                        min_samples_leaf=25,
                        class_weight="balanced_subsample",
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float = REPORT_THRESHOLD) -> dict[str, Any]:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, proba)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6))), 4),
        "threshold": threshold,
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "mean_predicted_pd": round(float(proba.mean()), 4),
        "observed_default_rate": round(float(y_true.mean()), 4),
    }


def _fit_anomaly_detector(X_train: pd.DataFrame, seed: int) -> Pipeline:
    detector = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "iso",
                IsolationForest(
                    n_estimators=200, contamination=config.ISOLATION_CONTAMINATION, random_state=seed
                ),
            ),
        ]
    )
    detector.fit(X_train[NUMERIC_FEATURES])
    return detector


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------
def train(
    output_dir: Path = config.ARTIFACT_DIR,
    data_path: Optional[Path] = None,
    n_rows: int = config.SYNTHETIC_ROWS,
    seed: int = config.RANDOM_SEED,
    fast: bool = False,
) -> dict[str, Any]:
    """Train both candidates, select the best calibrated pipeline and save artifacts."""
    raw, source = load_training_data(data_path, n_rows=n_rows, seed=seed)
    y = raw["default"].astype(int).to_numpy()
    X = engineer_features(raw[list(RAW_FIELDS)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=seed
    )

    results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, tuple[CalibratedClassifierCV, Pipeline]] = {}
    for name, pipeline in build_candidates(seed, fast=fast).items():
        calibrated = CalibratedClassifierCV(estimator=pipeline, method="sigmoid", cv=3 if fast else 5)
        calibrated.fit(X_train, y_train)
        proba = calibrated.predict_proba(X_test)[:, 1]
        results[name] = evaluate(y_test, proba)

        # Uncalibrated twin fitted on the full training split, used only for SHAP attributions.
        explain_pipeline = build_candidates(seed, fast=fast)[name]
        explain_pipeline.fit(X_train, y_train)
        fitted[name] = (calibrated, explain_pipeline)
        logger.info("%s: %s", name, results[name])

    best_name = max(results, key=lambda n: (results[n]["roc_auc"], -results[n]["brier_score"]))
    best_model, explain_pipeline = fitted[best_name]

    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(X_train), size=min(BACKGROUND_ROWS, len(X_train)), replace=False)
    background_raw = X_train.iloc[bg_idx].reset_index(drop=True)
    background_transformed = explain_pipeline.named_steps["pre"].transform(background_raw)
    feature_names_out = list(explain_pipeline.named_steps["pre"].get_feature_names_out())

    # Map the explanation model's output space onto the calibrated PD so SHAP
    # attributions can be expressed as percentage-point changes in default risk.
    calibrated_bg = np.clip(best_model.predict_proba(background_raw)[:, 1], 1e-6, 1 - 1e-6)
    if best_name == "logistic_regression":
        explain_space = "logit"
        explain_out = explain_pipeline.decision_function(background_raw)
        target = np.log(calibrated_bg / (1 - calibrated_bg))
    else:
        explain_space = "probability"
        explain_out = explain_pipeline.predict_proba(background_raw)[:, 1]
        target = calibrated_bg
    slope = float(np.polyfit(explain_out, target, 1)[0]) if np.std(explain_out) > 1e-9 else 1.0

    income = raw["monthly_income"].astype(float)
    p_lo, p_hi = config.ANOMALY_INCOME_PERCENTILES
    trained_at = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version = f"{best_name}-{trained_at}"

    bundle = {
        "version": version,
        "model_type": best_name,
        "model": best_model,
        "explain_pipeline": explain_pipeline,
        "background_raw": background_raw,
        "background_transformed": np.asarray(background_transformed, dtype=float),
        "feature_names_out": feature_names_out,
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "feature_means": {f: float(X_train[f].mean()) for f in NUMERIC_FEATURES},
        "base_pd": float(calibrated_bg.mean()),
        "explain_space": explain_space,
        "calibration_slope": slope,
        "anomaly_detector": _fit_anomaly_detector(X_train, seed),
        "income_percentiles": (float(np.percentile(income, p_lo)), float(np.percentile(income, p_hi))),
        "training_rows": int(len(raw)),
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / config.MODEL_FILENAME, compress=3)

    metadata = {
        "version": version,
        "model_type": best_name,
        "trained_at": trained_at,
        "data_source": source,
        "training_rows": int(len(raw)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "default_rate": round(float(y.mean()), 4),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "calibration": "sigmoid (Platt), CalibratedClassifierCV",
        "class_imbalance": "class_weight=balanced / balanced_subsample",
        "base_pd": round(bundle["base_pd"], 4),
    }
    metrics = {
        "selected_model": best_name,
        "selection_rule": "highest ROC-AUC on stratified hold-out (Brier score tie-breaker)",
        "models": results,
    }
    (output_dir / config.METADATA_FILENAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output_dir / config.METRICS_FILENAME).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"metadata": metadata, "metrics": metrics, "output_dir": str(output_dir)}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train the CredVerify credit-risk model.")
    parser.add_argument("--data", type=Path, default=None, help="Optional CSV (canonical schema or Lending Club).")
    parser.add_argument("--rows", type=int, default=config.SYNTHETIC_ROWS, help="Synthetic rows when no CSV.")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=config.ARTIFACT_DIR)
    parser.add_argument("--fast", action="store_true", help="Smaller forests / fewer CV folds (smoke tests).")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = train(output_dir=args.output, data_path=args.data, n_rows=args.rows, seed=args.seed, fast=args.fast)
    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved model artifacts to {result['output_dir']} (selected: {result['metadata']['model_type']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
