import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class SimulationScenario:
    """Input: a hypothesis about fixing a segment."""
    segment_combination: Dict[str, str]   # {"device": "Android", "geography": "Mumbai"}
    fix_type: str                         # "restore_to_baseline" | "improve_by_pct" | "custom_value"
    improvement_pct: Optional[float] = None   # used if fix_type = "improve_by_pct"
    custom_value: Optional[float] = None      # used if fix_type = "custom_value"


@dataclass
class SimulationResult:
    """Output: projected impact of the fix scenario."""
    scenario: SimulationScenario
    projected_recovery: float          # estimated value recovery
    projected_recovery_pct: float      # % of total loss recovered
    confidence: float                  # 0–1: how reliable is this projection
    current_segment_value: float
    baseline_segment_value: float
    gap_to_close: float
    assumptions: List[str]
    sensitivity: dict                  # best/worst case bounds
    roi_estimate: Optional[str] = None


class WhatIfSimulator:
    """
    Simulates the revenue/metric impact of fixing identified root causes.

    Methodology:
    - For each scenario, we compute the gap between current and baseline for
      the target segment.
    - Apply the proposed fix (restore/improve/custom) to estimate recovered value.
    - Monte Carlo sampling propagates uncertainty into confidence bounds.
    """

    def simulate(
        self,
        current_df: pd.DataFrame,
        baseline_df: pd.DataFrame,
        kpi_column: str,
        total_anomaly_deviation: float,   # overall gap to fill
        scenarios: List[SimulationScenario],
    ) -> List[SimulationResult]:
        """Run multiple what-if scenarios and return ranked results."""
        results = []
        for scenario in scenarios:
            result = self._simulate_scenario(
                current_df, baseline_df, kpi_column,
                total_anomaly_deviation, scenario
            )
            if result:
                results.append(result)

        # Sort by projected recovery (descending)
        results.sort(key=lambda r: r.projected_recovery, reverse=True)
        return results

    def simulate_all_root_causes(
        self,
        current_df: pd.DataFrame,
        baseline_df: pd.DataFrame,
        kpi_column: str,
        total_anomaly_deviation: float,
        root_causes: List,              # List[RootCauseResult]
    ) -> List[SimulationResult]:
        """
        Auto-generate scenarios for each identified root cause
        (all set to "restore_to_baseline") and run simulations.
        """
        scenarios = [
            SimulationScenario(
                segment_combination=rc.segment_combination,
                fix_type="restore_to_baseline",
            )
            for rc in root_causes
        ]
        return self.simulate(
            current_df, baseline_df, kpi_column,
            total_anomaly_deviation, scenarios
        )

    # ─────────────────────────────────────────
    # Core Simulation Logic
    # ─────────────────────────────────────────

    def _simulate_scenario(
        self,
        current_df: pd.DataFrame,
        baseline_df: pd.DataFrame,
        kpi_col: str,
        total_deviation: float,
        scenario: SimulationScenario,
    ) -> Optional[SimulationResult]:
        """Simulate a single fix scenario."""
        seg_combo = scenario.segment_combination

        # Filter to segment
        cur_seg = self._filter_segment(current_df, seg_combo)[kpi_col]
        base_seg = self._filter_segment(baseline_df, seg_combo)[kpi_col]

        if len(cur_seg) == 0 or len(base_seg) == 0:
            logger.warning(f"No data for segment {seg_combo}. Skipping simulation.")
            return None

        cur_sum = cur_seg.sum()
        base_sum = base_seg.sum()
        gap = base_sum - cur_sum  # positive = we're below baseline

        if abs(gap) < 1e-6:
            return None  # No gap to close

        # Compute projected recovery based on fix type
        if scenario.fix_type == "restore_to_baseline":
            projected_recovery = gap
            assumptions = [
                f"Segment is fully restored to its baseline level of {base_sum:.2f}",
                "No side effects on other segments assumed",
                "Recovery is proportional to gap size",
            ]

        elif scenario.fix_type == "improve_by_pct":
            pct = scenario.improvement_pct or 10.0
            projected_recovery = cur_sum * (pct / 100)
            assumptions = [
                f"Segment improves by {pct:.1f}% from current value of {cur_sum:.2f}",
                f"Partial fix — does not fully restore baseline of {base_sum:.2f}",
            ]

        elif scenario.fix_type == "custom_value":
            target = scenario.custom_value or base_sum
            projected_recovery = target - cur_sum
            assumptions = [
                f"Segment is brought to custom target value of {target:.2f}",
            ]
        else:
            return None

        recovery_pct = (
            (projected_recovery / abs(total_deviation) * 100)
            if total_deviation != 0 else 0
        )

        # Monte Carlo confidence bounds
        sensitivity = self._monte_carlo_bounds(
            cur_seg.values, base_seg.values, projected_recovery
        )

        confidence = self._estimate_confidence(
            gap=gap,
            total_deviation=total_deviation,
            n_current=len(cur_seg),
            n_baseline=len(base_seg),
        )

        return SimulationResult(
            scenario=scenario,
            projected_recovery=round(projected_recovery, 2),
            projected_recovery_pct=round(recovery_pct, 2),
            confidence=round(confidence, 3),
            current_segment_value=round(cur_sum, 2),
            baseline_segment_value=round(base_sum, 2),
            gap_to_close=round(gap, 2),
            assumptions=assumptions,
            sensitivity=sensitivity,
        )

    def _monte_carlo_bounds(
        self,
        current_vals: np.ndarray,
        baseline_vals: np.ndarray,
        point_estimate: float,
        n_simulations: int = 1000,
    ) -> dict:
        """
        Bootstrap Monte Carlo to estimate uncertainty in recovery projection.
        Resamples both current and baseline distributions and recomputes gap.
        """
        recovered_samples = []
        rng = np.random.default_rng(42)

        for _ in range(n_simulations):
            cur_sample = rng.choice(current_vals, size=len(current_vals), replace=True).sum()
            base_sample = rng.choice(baseline_vals, size=len(baseline_vals), replace=True).sum()
            recovered_samples.append(base_sample - cur_sample)

        samples = np.array(recovered_samples)
        return {
            "pessimistic": round(float(np.percentile(samples, 10)), 2),
            "expected": round(float(np.percentile(samples, 50)), 2),
            "optimistic": round(float(np.percentile(samples, 90)), 2),
            "std": round(float(samples.std()), 2),
        }

    def _filter_segment(
        self, df: pd.DataFrame, segment: Dict[str, str]
    ) -> pd.DataFrame:
        """Filter dataframe to rows matching all dimension values in segment."""
        mask = pd.Series([True] * len(df), index=df.index)
        for col, val in segment.items():
            if col in df.columns:
                mask &= df[col].astype(str) == str(val)
        return df[mask]

    def _estimate_confidence(
        self,
        gap: float,
        total_deviation: float,
        n_current: int,
        n_baseline: int,
    ) -> float:
        """Confidence that the projected recovery is achievable."""
        contribution_pct = abs(gap / total_deviation) * 100 if total_deviation != 0 else 0

        # Higher sample size → higher confidence
        sample_confidence = min(min(n_current, n_baseline) / 30, 1.0)

        # Higher contribution → higher confidence (signal is clear)
        contribution_confidence = min(contribution_pct / 30, 1.0)

        return 0.6 * sample_confidence + 0.4 * contribution_confidence