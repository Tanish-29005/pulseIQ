"""
Unit Tests — Anomaly Detection & Root Cause Analysis
=====================================================
Tests the core ML pipeline without requiring a database.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from app.services.detection.anomaly_detector import AnomalyDetector, BaselineStats
from app.services.analysis.root_cause import RootCauseAnalyzer
from app.services.analysis.simulator import WhatIfSimulator, SimulationScenario


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def detector():
    return AnomalyDetector()


@pytest.fixture
def analyzer():
    return RootCauseAnalyzer()


@pytest.fixture
def simulator():
    return WhatIfSimulator()


def make_history(n_days=60, mean=1000, std=50, seed=42) -> pd.DataFrame:
    """Generate synthetic history DataFrame."""
    np.random.seed(seed)
    dates = [datetime.utcnow() - timedelta(days=n_days - i) for i in range(n_days)]
    values = np.random.normal(mean, std, n_days)
    return pd.DataFrame({"timestamp": dates, "value": values})


def make_dimensional_data(n=200, seed=42) -> pd.DataFrame:
    """Generate synthetic data with dimensions for root cause testing."""
    np.random.seed(seed)
    data = {
        "timestamp": [datetime.utcnow() - timedelta(hours=i) for i in range(n)],
        "value": np.random.normal(500, 50, n),
        "geography": np.random.choice(["Mumbai", "Delhi", "Bangalore"], n, p=[0.4, 0.35, 0.25]),
        "device": np.random.choice(["Android", "iOS", "Web"], n, p=[0.5, 0.3, 0.2]),
        "payment_method": np.random.choice(["UPI", "Card", "NetBanking"], n, p=[0.5, 0.3, 0.2]),
    }
    return pd.DataFrame(data)


# ─────────────────────────────────────────────
# Anomaly Detection Tests
# ─────────────────────────────────────────────

class TestBaselineComputation:
    def test_baseline_with_normal_data(self, detector):
        series = pd.Series(np.random.normal(1000, 100, 50))
        stats = detector.compute_baseline(series)

        assert 900 < stats.mean < 1100, "Mean should be near 1000"
        assert 50 < stats.std < 150, "Std should be near 100"
        assert stats.p25 < stats.median < stats.p75, "Quartiles should be ordered"
        assert stats.sample_count == 50

    def test_baseline_raises_with_insufficient_data(self, detector):
        series = pd.Series([1.0, 2.0])  # Only 2 points
        with pytest.raises(ValueError, match="at least 3"):
            detector.compute_baseline(series)

    def test_baseline_handles_nan(self, detector):
        series = pd.Series([1.0, np.nan, 3.0, np.nan, 5.0])
        stats = detector.compute_baseline(series)
        assert stats.sample_count == 3


class TestAnomalyDetection:
    def test_detects_clear_downward_anomaly(self, detector):
        history = make_history(mean=1000, std=50)
        # Current value is 5 std deviations below baseline — clearly anomalous
        anomaly = detector.detect(
            kpi_id="test-kpi",
            kpi_name="Revenue",
            history_df=history,
            current_value=700,  # 6 std devs below mean of 1000
            period_start=datetime.utcnow() - timedelta(hours=1),
            period_end=datetime.utcnow(),
        )

        assert anomaly is not None, "Should detect anomaly at 700 when baseline is ~1000"
        assert anomaly.direction.value == "down"
        assert anomaly.deviation_pct < -10, "Should show significant negative deviation"
        assert anomaly.z_score < -2.5, "Z-score should exceed threshold"

    def test_detects_clear_upward_anomaly(self, detector):
        history = make_history(mean=1000, std=50)
        anomaly = detector.detect(
            kpi_id="test-kpi",
            kpi_name="Churn",
            history_df=history,
            current_value=1350,  # +7 std devs
            period_start=datetime.utcnow() - timedelta(hours=1),
            period_end=datetime.utcnow(),
        )

        assert anomaly is not None
        assert anomaly.direction.value == "up"
        assert anomaly.deviation_pct > 10

    def test_no_anomaly_for_normal_value(self, detector):
        history = make_history(mean=1000, std=50)
        anomaly = detector.detect(
            kpi_id="test-kpi",
            kpi_name="Revenue",
            history_df=history,
            current_value=1020,  # Well within normal range
            period_start=datetime.utcnow() - timedelta(hours=1),
            period_end=datetime.utcnow(),
        )
        assert anomaly is None, "Should NOT flag normal values as anomalies"

    def test_skips_with_insufficient_history(self, detector):
        short_history = make_history(n_days=5)  # Less than MIN_HISTORY_DAYS
        anomaly = detector.detect(
            kpi_id="test-kpi",
            kpi_name="Revenue",
            history_df=short_history,
            current_value=500,
            period_start=datetime.utcnow() - timedelta(hours=1),
            period_end=datetime.utcnow(),
        )
        assert anomaly is None, "Should skip detection with insufficient history"

    def test_anomaly_score_in_valid_range(self, detector):
        history = make_history(mean=1000, std=50)
        anomaly = detector.detect(
            kpi_id="test-kpi",
            kpi_name="Revenue",
            history_df=history,
            current_value=700,
            period_start=datetime.utcnow() - timedelta(hours=1),
            period_end=datetime.utcnow(),
        )
        if anomaly:
            assert 0 <= anomaly.anomaly_score <= 1, "Score must be in [0, 1]"
            assert 0 <= anomaly.confidence <= 1, "Confidence must be in [0, 1]"


class TestDriftDetection:
    def test_detects_distribution_shift(self, detector):
        # Recent values have shifted significantly higher
        recent = pd.DataFrame({"value": np.random.normal(1500, 50, 50)})
        historical = pd.DataFrame({"value": np.random.normal(1000, 50, 100)})

        result = detector.detect_drift(recent, historical)

        assert result["drift_detected"] is True
        assert result["p_value"] < 0.05
        assert result["relative_shift_pct"] > 30

    def test_no_drift_for_stable_distribution(self, detector):
        np.random.seed(99)
        recent = pd.DataFrame({"value": np.random.normal(1000, 50, 50)})
        historical = pd.DataFrame({"value": np.random.normal(1000, 50, 100)})

        result = detector.detect_drift(recent, historical)
        assert result["drift_detected"] is False

    def test_drift_insufficient_data(self, detector):
        recent = pd.DataFrame({"value": [100.0, 200.0]})  # Only 2 points
        historical = pd.DataFrame({"value": np.random.normal(1000, 50, 50)})

        result = detector.detect_drift(recent, historical)
        assert result["drift_detected"] is False
        assert result["reason"] == "insufficient_data"


# ─────────────────────────────────────────────
# Root Cause Analysis Tests
# ─────────────────────────────────────────────

class TestRootCauseAnalysis:
    def _make_anomaly_data(self, seed=42):
        """Create current/baseline data with a planted root cause."""
        np.random.seed(seed)
        n = 300

        # Baseline: all segments normal
        baseline = pd.DataFrame({
            "timestamp": [datetime.utcnow() - timedelta(hours=i+24) for i in range(n)],
            "value": np.random.normal(500, 30, n),
            "geography": np.random.choice(["Mumbai", "Delhi", "Bangalore"], n, p=[0.4, 0.35, 0.25]),
            "device": np.random.choice(["Android", "iOS"], n, p=[0.6, 0.4]),
            "payment_method": np.random.choice(["UPI", "Card"], n, p=[0.5, 0.5]),
        })

        # Current: Mumbai Android UPI is significantly lower
        current = pd.DataFrame({
            "timestamp": [datetime.utcnow() - timedelta(hours=i) for i in range(n)],
            "value": np.random.normal(500, 30, n),
            "geography": np.random.choice(["Mumbai", "Delhi", "Bangalore"], n, p=[0.4, 0.35, 0.25]),
            "device": np.random.choice(["Android", "iOS"], n, p=[0.6, 0.4]),
            "payment_method": np.random.choice(["UPI", "Card"], n, p=[0.5, 0.5]),
        })

        # Plant the root cause: UPI segment is depressed
        upi_mask = current["payment_method"] == "UPI"
        current.loc[upi_mask, "value"] *= 0.5  # UPI revenue dropped 50%

        return current, baseline

    def test_identifies_planted_root_cause(self, analyzer):
        current, baseline = self._make_anomaly_data()

        total_cur = current["value"].sum()
        total_base = baseline["value"].sum()
        total_dev = total_cur - total_base

        results = analyzer.analyze(
            current_df=current,
            baseline_df=baseline,
            kpi_column="value",
            dimensions=["geography", "device", "payment_method"],
            total_deviation=total_dev,
        )

        assert len(results) > 0, "Should find at least one root cause"

        # UPI should be the top cause
        top = results[0]
        assert top.rank == 1

        # Find UPI in results
        upi_results = [r for r in results if r.dimension_value == "UPI"]
        assert len(upi_results) > 0, "UPI should appear in root causes"
        assert upi_results[0].segment_deviation_pct < -30, "UPI should show large negative deviation"

    def test_returns_empty_for_zero_deviation(self, analyzer):
        current = make_dimensional_data()
        baseline = make_dimensional_data(seed=99)

        results = analyzer.analyze(
            current_df=current,
            baseline_df=baseline,
            kpi_column="value",
            dimensions=["geography"],
            total_deviation=0.0,  # No deviation
        )
        assert results == []

    def test_results_are_ranked(self, analyzer):
        current, baseline = self._make_anomaly_data()
        total_dev = current["value"].sum() - baseline["value"].sum()

        results = analyzer.analyze(
            current_df=current,
            baseline_df=baseline,
            kpi_column="value",
            dimensions=["geography", "device", "payment_method"],
            total_deviation=total_dev,
        )

        if len(results) > 1:
            ranks = [r.rank for r in results]
            assert ranks == sorted(ranks), "Results should be in ascending rank order"
            contributions = [abs(r.contribution_pct) for r in results]
            assert contributions == sorted(contributions, reverse=True), \
                "Higher contribution should mean lower rank number"

    def test_confidence_scores_in_range(self, analyzer):
        current, baseline = self._make_anomaly_data()
        total_dev = current["value"].sum() - baseline["value"].sum()

        results = analyzer.analyze(
            current_df=current,
            baseline_df=baseline,
            kpi_column="value",
            dimensions=["geography", "payment_method"],
            total_deviation=total_dev,
        )

        for r in results:
            assert 0 <= r.confidence_score <= 1, \
                f"Confidence score out of range for {r.dimension}={r.dimension_value}"


# ─────────────────────────────────────────────
# What-If Simulator Tests
# ─────────────────────────────────────────────

class TestWhatIfSimulator:
    def test_restore_to_baseline_scenario(self, simulator):
        np.random.seed(42)
        n = 100

        current = pd.DataFrame({
            "value": np.random.normal(300, 20, n),  # Depressed segment
            "device": ["Android"] * n,
        })
        baseline = pd.DataFrame({
            "value": np.random.normal(500, 20, n),  # Normal baseline
            "device": ["Android"] * n,
        })

        scenarios = [SimulationScenario(
            segment_combination={"device": "Android"},
            fix_type="restore_to_baseline",
        )]

        results = simulator.simulate(
            current_df=current,
            baseline_df=baseline,
            kpi_column="value",
            total_anomaly_deviation=-200 * n,  # Large drop
            scenarios=scenarios,
        )

        assert len(results) == 1
        result = results[0]
        assert result.projected_recovery > 0, "Should project positive recovery"
        assert result.gap_to_close > 0, "Gap should be positive (below baseline)"
        assert 0 <= result.confidence <= 1

    def test_sensitivity_bounds_order(self, simulator):
        np.random.seed(0)
        n = 50
        current = pd.DataFrame({"value": np.random.normal(400, 30, n), "geo": ["Mumbai"] * n})
        baseline = pd.DataFrame({"value": np.random.normal(600, 30, n), "geo": ["Mumbai"] * n})

        scenarios = [SimulationScenario(
            segment_combination={"geo": "Mumbai"},
            fix_type="restore_to_baseline",
        )]

        results = simulator.simulate(current, baseline, "value", -10000, scenarios)

        if results:
            s = results[0].sensitivity
            assert s["pessimistic"] <= s["expected"] <= s["optimistic"], \
                "Sensitivity bounds must be in order: pessimistic ≤ expected ≤ optimistic"

    def test_empty_segment_returns_no_result(self, simulator):
        n = 50
        current = pd.DataFrame({
            "value": np.random.normal(500, 50, n),
            "device": ["iOS"] * n,  # Only iOS data
        })
        baseline = pd.DataFrame({
            "value": np.random.normal(500, 50, n),
            "device": ["iOS"] * n,
        })

        # Simulate Android segment — not present in data
        scenarios = [SimulationScenario(
            segment_combination={"device": "Android"},
            fix_type="restore_to_baseline",
        )]

        results = simulator.simulate(current, baseline, "value", -1000, scenarios)
        assert len(results) == 0, "Should return no results for missing segment"