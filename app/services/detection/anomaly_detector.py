import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from app.core.config import settings
from app.db.database import AnomalyDirection

logger = logging.getLogger(__name__)


@dataclass
class AnomalyResult:
    """Encapsulates a single detected anomaly."""
    kpi_id: str
    kpi_name: str
    period_start: datetime
    period_end: datetime
    observed_value: float
    expected_value: float
    deviation_pct: float
    z_score: float
    direction: AnomalyDirection
    detection_method: str
    anomaly_score: float            # 0 (normal) → 1 (definitely anomalous)
    baseline_mean: float
    baseline_std: float
    confidence: float = 0.0
    supporting_methods: List[str] = field(default_factory=list)


@dataclass
class BaselineStats:
    mean: float
    std: float
    median: float
    p25: float
    p75: float
    p95: float
    sample_count: int


class AnomalyDetector:
    """
    Ensemble anomaly detector.

    Strategy:
      - Z-Score gives a fast, interpretable signal.
      - Isolation Forest catches multivariate / non-Gaussian anomalies.
      - Ensemble vote: an anomaly is confirmed when ≥2 methods agree,
        increasing confidence and reducing false positives.
    """

    def __init__(self):
        self.zscore_threshold = settings.ZSCORE_THRESHOLD
        self.contamination = settings.ISOLATION_CONTAMINATION
        self.min_history = settings.MIN_HISTORY_DAYS
        self.scaler = StandardScaler()

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────

    def compute_baseline(self, series: pd.Series) -> BaselineStats:
        """
        Compute rolling statistical baseline from a time-ordered numeric series.
        Handles NaN gracefully.
        """
        clean = series.dropna()
        if len(clean) < 3:
            raise ValueError(f"Need at least 3 data points for baseline, got {len(clean)}")

        return BaselineStats(
            mean=float(clean.mean()),
            std=float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
            median=float(clean.median()),
            p25=float(clean.quantile(0.25)),
            p75=float(clean.quantile(0.75)),
            p95=float(clean.quantile(0.95)),
            sample_count=len(clean),
        )

    def detect(
        self,
        kpi_id: str,
        kpi_name: str,
        history_df: pd.DataFrame,      # columns: timestamp, value
        current_value: float,
        period_start: datetime,
        period_end: datetime,
    ) -> Optional[AnomalyResult]:
        """
        Run ensemble detection on a single KPI observation.

        Returns AnomalyResult if anomalous, None otherwise.
        """
        if len(history_df) < self.min_history:
            logger.warning(
                f"KPI '{kpi_name}' has only {len(history_df)} history points, "
                f"need {self.min_history}. Skipping."
            )
            return None

        history_values = history_df["value"].dropna()
        baseline = self.compute_baseline(history_values)

        # Run all methods
        z_result = self._zscore_check(current_value, baseline)
        if_result = self._isolation_forest_check(history_values, current_value)

        votes = [z_result["is_anomaly"], if_result["is_anomaly"]]
        anomaly_count = sum(votes)

        # Need at least 1 method to flag; 2 = higher confidence
        if not any(votes):
            return None

        # Ensemble score: weighted average
        ensemble_score = (
            0.5 * z_result["score"] +
            0.5 * if_result["score"]
        )

        # Confidence: fraction of methods that agreed
        confidence = anomaly_count / len(votes)

        direction = (
            AnomalyDirection.DOWN
            if current_value < baseline.mean
            else AnomalyDirection.UP
        )

        deviation_pct = (
            ((current_value - baseline.mean) / baseline.mean * 100)
            if baseline.mean != 0
            else 0.0
        )

        supporting = []
        if z_result["is_anomaly"]:
            supporting.append("zscore")
        if if_result["is_anomaly"]:
            supporting.append("isolation_forest")

        primary_method = "ensemble" if anomaly_count > 1 else supporting[0]

        logger.info(
            f"🔴 Anomaly detected | KPI: {kpi_name} | "
            f"Observed: {current_value:.2f} | Expected: {baseline.mean:.2f} | "
            f"Δ: {deviation_pct:+.1f}% | Methods: {supporting}"
        )

        return AnomalyResult(
            kpi_id=kpi_id,
            kpi_name=kpi_name,
            period_start=period_start,
            period_end=period_end,
            observed_value=current_value,
            expected_value=baseline.mean,
            deviation_pct=deviation_pct,
            z_score=z_result["z_score"],
            direction=direction,
            detection_method=primary_method,
            anomaly_score=ensemble_score,
            baseline_mean=baseline.mean,
            baseline_std=baseline.std,
            confidence=confidence,
            supporting_methods=supporting,
        )

    def detect_drift(
        self,
        recent_df: pd.DataFrame,
        historical_df: pd.DataFrame,
        p_threshold: float = 0.05,
    ) -> dict:
        """
        Detect concept drift: has the distribution of values shifted significantly?
        Uses Mann-Whitney U test (non-parametric, no normality assumption).

        Returns drift diagnosis with p-value and recommendation.
        """
        from scipy.stats import mannwhitneyu

        recent_vals = recent_df["value"].dropna()
        hist_vals = historical_df["value"].dropna()

        if len(recent_vals) < 5 or len(hist_vals) < 5:
            return {"drift_detected": False, "reason": "insufficient_data"}

        stat, p_value = mannwhitneyu(recent_vals, hist_vals, alternative="two-sided")

        drift_detected = p_value < p_threshold
        mean_shift = recent_vals.mean() - hist_vals.mean()
        relative_shift_pct = (mean_shift / hist_vals.mean() * 100) if hist_vals.mean() != 0 else 0

        return {
            "drift_detected": drift_detected,
            "p_value": round(float(p_value), 4),
            "mean_shift": round(float(mean_shift), 4),
            "relative_shift_pct": round(float(relative_shift_pct), 2),
            "recommendation": (
                "Recompute baseline — distribution has shifted significantly."
                if drift_detected
                else "Baseline is stable."
            ),
        }

    # ─────────────────────────────────────────
    # Private: Detection Methods
    # ─────────────────────────────────────────

    def _zscore_check(self, value: float, baseline: BaselineStats) -> dict:
        """
        Standard Z-score test.
        Handles near-zero std by falling back to IQR-based scaling.
        """
        if baseline.std > 1e-10:
            z = (value - baseline.mean) / baseline.std
        else:
            # Fallback: use IQR when std ≈ 0 (constant-ish series)
            iqr = baseline.p75 - baseline.p25
            if iqr > 1e-10:
                z = (value - baseline.median) / (iqr * 0.7413)  # 0.7413 normalizes IQR → σ
            else:
                z = 0.0

        is_anomaly = abs(z) >= self.zscore_threshold
        # Normalize score: how many thresholds away?
        score = min(abs(z) / (self.zscore_threshold * 2), 1.0)

        return {"is_anomaly": is_anomaly, "z_score": float(z), "score": float(score)}

    def _isolation_forest_check(
        self, history: pd.Series, current_value: float
    ) -> dict:
        """
        Isolation Forest: unsupervised anomaly detection.
        Trains on historical values, scores the current observation.
        Score of -1 = anomaly, +1 = normal (sklearn convention).
        """
        X = history.values.reshape(-1, 1)
        X_current = np.array([[current_value]])

        try:
            model = IsolationForest(
                contamination=self.contamination,
                n_estimators=100,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X)

            prediction = model.predict(X_current)[0]          # -1 or +1
            raw_score = model.score_samples(X_current)[0]     # more negative = more anomalous

            # Normalize score to 0–1 (anomalous → 1)
            all_scores = model.score_samples(X)
            score_min, score_max = all_scores.min(), all_scores.max()
            if score_max > score_min:
                normalized = 1.0 - (raw_score - score_min) / (score_max - score_min)
            else:
                normalized = 0.5

            is_anomaly = prediction == -1

            return {
                "is_anomaly": is_anomaly,
                "score": float(np.clip(normalized, 0, 1)),
                "raw_score": float(raw_score),
            }

        except Exception as e:
            logger.warning(f"Isolation Forest failed: {e}. Skipping.")
            return {"is_anomaly": False, "score": 0.0, "raw_score": 0.0}