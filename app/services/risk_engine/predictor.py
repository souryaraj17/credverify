"""Singleton ML credit-risk predictor with SHAP explainability and anomaly analysis."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any, Mapping, Optional

import joblib
import numpy as np
import shap

from app.services.risk_engine import config
from app.services.risk_engine.anomalies import (
    build_officer_advisory,
    detect_application_anomalies,
)
from app.services.risk_engine.features import (
    CATEGORICAL_FEATURES,
    FEATURE_PHRASES,
    application_to_frame,
    describe_value,
    engineer_features,
)
from app.services.risk_engine.pricing_engine import assign_risk_band

logger = logging.getLogger(__name__)

_PREDICTOR_CACHE: dict[Path, "RiskPredictor"] = {}
_CACHE_LOCK = threading.Lock()


class RiskPredictor:
    """In-memory credit risk scorer and SHAP explainer loaded once at startup."""

    def __init__(self, bundle: dict[str, Any], artifact_path: Path) -> None:
        self.artifact_path = artifact_path
        self.version: str = str(bundle["version"])
        self.model_type: str = str(bundle["model_type"])
        self._model = bundle["model"]
        self._explain_pipeline = bundle["explain_pipeline"]
        self._pre = self._explain_pipeline.named_steps["pre"]
        self._clf = self._explain_pipeline.named_steps["clf"]
        self._background_transformed = np.asarray(bundle["background_transformed"], dtype=float)
        self._feature_names_out: list[str] = list(bundle["feature_names_out"])
        self._feature_means: dict[str, float] = dict(bundle.get("feature_means", {}))
        self.base_pd: float = float(bundle.get("base_pd", 0.18))
        self._explain_space: str = str(bundle.get("explain_space", "probability"))
        self._calibration_slope: float = float(bundle.get("calibration_slope", 1.0))
        self._anomaly_detector = bundle.get("anomaly_detector")
        self._income_percentiles = bundle.get("income_percentiles")

        if self.model_type == "logistic_regression":
            self._explainer = shap.LinearExplainer(self._clf, self._background_transformed)
        else:
            try:
                self._explainer = shap.TreeExplainer(
                    self._clf,
                    self._background_transformed,
                    model_output="probability",
                )
            except Exception:
                self._explainer = shap.TreeExplainer(self._clf)

    def _compute_raw_shap(self, x_trans: np.ndarray) -> np.ndarray:
        """Compute 1-D positive-class SHAP values for a single transformed row."""
        raw_sv = self._explainer.shap_values(x_trans)
        if isinstance(raw_sv, list):
            return np.asarray(raw_sv[-1], dtype=float).reshape(-1)
        arr = np.asarray(raw_sv, dtype=float)
        if arr.ndim == 3:
            return arr[0, :, -1]
        if arr.ndim == 2:
            return arr[0]
        return arr.reshape(-1)

    def _group_feature_attributions(self, sv_vec: np.ndarray) -> dict[str, float]:
        """Aggregate one-hot dummy SHAP values into their parent feature by additivity."""
        grouped: dict[str, float] = {}
        for col_name, val in zip(self._feature_names_out, sv_vec):
            matched_cat = None
            for cat in CATEGORICAL_FEATURES:
                prefix = f"{cat}_"
                if col_name.startswith(prefix):
                    matched_cat = cat
                    break
            key = matched_cat or col_name
            grouped[key] = grouped.get(key, 0.0) + float(val)
        return grouped

    def _to_probability_delta(self, raw_phi: float, pd_val: float) -> float:
        """Convert explanation-space SHAP value into percentage-point PD contribution."""
        if self._explain_space == "logit":
            p1 = float(np.clip(pd_val, 1e-5, 1.0 - 1e-5))
            p0 = float(np.clip(self.base_pd, 1e-5, 1.0 - 1e-5))
            logit_diff = float(np.log(p1 / (1.0 - p1)) - np.log(p0 / (1.0 - p0)))
            secant = (p1 - p0) / logit_diff if abs(logit_diff) > 1e-5 else p1 * (1.0 - p1)
            return float(secant * self._calibration_slope * raw_phi)
        return float(self._calibration_slope * raw_phi)

    def _format_driver(
        self,
        feature: str,
        prob_delta: float,
        raw_row: Mapping[str, Any],
        eng_row: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Format a single SHAP attribution into a plain-English risk driver."""
        val_text = describe_value(feature, raw_row, eng_row)
        if feature in FEATURE_PHRASES:
            high_phrase, low_phrase = FEATURE_PHRASES[feature]
            mean_val = self._feature_means.get(feature, 0.0)
            phrase = high_phrase if float(eng_row[feature]) >= mean_val else low_phrase
            headline = f"{phrase} ({val_text})" if val_text else phrase
        elif feature == "employment_type":
            phrase = f"{raw_row['employment_type']} employment profile"
            headline = phrase
        elif feature == "loan_purpose":
            phrase = f"{raw_row['loan_purpose']} loan purpose"
            headline = phrase
        else:
            phrase = feature.replace("_", " ").capitalize()
            headline = f"{phrase} ({val_text})" if val_text else phrase

        impact_pct = round(prob_delta * 100.0, 2)
        sign = "+" if impact_pct >= 0 else ""
        direction = "increases_risk" if prob_delta >= 0 else "reduces_risk"
        summary = f"{headline} ({sign}{impact_pct:.1f}% risk)"

        return {
            "feature": feature,
            "label": phrase,
            "value": val_text,
            "shap_value": round(prob_delta, 5),
            "impact_pct": impact_pct,
            "direction": direction,
            "summary": summary,
        }

    def predict(
        self,
        applicant_data: Mapping[str, Any],
        *,
        top_k: int = config.TOP_K_DRIVERS,
    ) -> dict[str, Any]:
        """Predict PD, top SHAP drivers, application anomalies, and officer advisory."""
        raw_df = application_to_frame(applicant_data)
        eng_df = engineer_features(raw_df)

        raw_pd = float(self._model.predict_proba(eng_df)[0, 1])
        pd_val = float(np.clip(raw_pd, 0.0, 1.0))
        band = assign_risk_band(pd_val)

        x_trans = np.asarray(self._pre.transform(eng_df), dtype=float)
        sv_vec = self._compute_raw_shap(x_trans)
        grouped = self._group_feature_attributions(sv_vec)

        eng_dict = eng_df.iloc[0].to_dict()
        drivers_all = [
            self._format_driver(feat, self._to_probability_delta(phi, pd_val), applicant_data, eng_dict)
            for feat, phi in grouped.items()
        ]
        drivers_all.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
        top_drivers = drivers_all[: max(1, int(top_k))]

        anomalies = detect_application_anomalies(
            applicant_data,
            eng_df,
            anomaly_detector=self._anomaly_detector,
            income_percentiles=self._income_percentiles,
        )
        advisory = build_officer_advisory(pd_val, band.key, anomalies)

        return {
            "probability_of_default": round(pd_val, 6),
            "risk_score_100": advisory["risk_score_100"],
            "credit_health_100": advisory["credit_health_100"],
            "risk_band": band.key,
            "risk_band_label": f"{band.label} Risk",
            "base_pd": round(self.base_pd, 4),
            "model_version": self.version,
            "model_type": self.model_type,
            "shap_drivers": top_drivers,
            "reasons": [d["summary"] for d in top_drivers],
            "anomalies": anomalies,
            "advisory": advisory,
        }


def get_risk_predictor(model_dir: Optional[Path] = None) -> RiskPredictor:
    """Return the cached singleton RiskPredictor, training once if artifacts are absent."""
    target_dir = Path(model_dir or config.ARTIFACT_DIR).resolve()
    with _CACHE_LOCK:
        cached = _PREDICTOR_CACHE.get(target_dir)
        if cached is not None:
            return cached

        model_path = target_dir / config.MODEL_FILENAME
        if not model_path.is_file():
            if not config.AUTO_TRAIN_IF_MISSING:
                raise FileNotFoundError(
                    f"Trained risk model artifact not found at {model_path}. "
                    "Run `python scripts/train_risk_model.py` first."
                )
            from app.services.risk_engine.train_risk_model import train

            logger.info("Risk model artifact missing at %s; training initial model...", model_path)
            train(output_dir=target_dir)

        bundle = joblib.load(model_path)
        predictor = RiskPredictor(bundle, model_path)
        _PREDICTOR_CACHE[target_dir] = predictor
        return predictor


def preload_risk_predictor(model_dir: Optional[Path] = None) -> RiskPredictor:
    """Eagerly load the singleton model during FastAPI startup."""
    return get_risk_predictor(model_dir=model_dir)


def clear_predictor_cache() -> None:
    """Clear cached predictors (used in unit tests after re-training)."""
    with _CACHE_LOCK:
        _PREDICTOR_CACHE.clear()
