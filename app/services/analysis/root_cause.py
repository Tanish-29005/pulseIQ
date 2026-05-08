import logging
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class RootCauseResult:
    """A single ranked root cause candidate."""
    rank: int
    dimension: str                     # e.g. "payment_method"
    dimension_value: str               # e.g. "UPI"
    segment_combination: Dict          # e.g. {"device": "Android", "geography": "Mumbai"}

    # Contribution metrics
    contribution_pct: float            # % of total deviation this segment explains
    confidence_score: float            # 0–1: statistical reliability
    affected_value: float              # absolute value of deviation caused by this segment
    segment_size_pct: float            # how much of total volume this segment represents

    # Segment-level comparison
    segment_observed: float
    segment_expected: float
    segment_deviation_pct: float

    # Diagnostics
    statistical_test: str              # which test confirmed this
    p_value: Optional[float] = None
    is_multi_dimensional: bool = False
    explanation: str = ""


class RootCauseAnalyzer:
    """
    Multidimensional root cause analysis engine.

    Approach:
    - Additive decomposition: total_deviation = Σ(segment_deviation × segment_size)
    - We find which segments deviate most AND are large enough to matter.
    - Multi-dimensional combinations (up to depth 2) catch interaction effects
      (e.g. "Android × Mumbai" but not Android alone or Mumbai alone).
    - Statistical tests validate that observed differences aren't noise.
    """

    def __init__(self):
        self.min_contribution = settings.MIN_CONTRIBUTION_PCT
        self.max_causes = settings.MAX_ROOT_CAUSES
        self.confidence_threshold = settings.CONFIDENCE_THRESHOLD

    def analyze(
        self,
        current_df: pd.DataFrame,      # recent period data with dimension columns
        baseline_df: pd.DataFrame,     # historical baseline data
        kpi_column: str,               # name of the metric column
        dimensions: List[str],         # list of dimension column names to analyze
        total_deviation: float,        # overall deviation (observed - expected)
    ) -> List[RootCauseResult]:
        """
        Main entrypoint. Returns ranked list of root causes.

        Parameters
        ----------
        current_df : DataFrame with columns [timestamp, <kpi_column>, *dimensions]
        baseline_df : Same schema, historical period
        kpi_column : e.g. "revenue"
        dimensions : e.g. ["geography", "device", "payment_method", "traffic_source"]
        total_deviation : observed_total - expected_total (signed)
        """
        if abs(total_deviation) < 1e-10:
            return []

        results = []

        # 1. Single-dimension analysis
        for dim in dimensions:
            if dim not in current_df.columns:
                logger.warning(f"Dimension '{dim}' not found in data. Skipping.")
                continue

            dim_results = self._analyze_single_dimension(
                current_df, baseline_df, kpi_column, dim, total_deviation
            )
            results.extend(dim_results)

        # 2. Two-dimensional interaction analysis
        for dim_a, dim_b in combinations(dimensions, 2):
            if dim_a not in current_df.columns or dim_b not in current_df.columns:
                continue

            combo_results = self._analyze_combination(
                current_df, baseline_df, kpi_column,
                [dim_a, dim_b], total_deviation
            )
            results.extend(combo_results)

        # 3. Filter, deduplicate, and rank
        ranked = self._rank_and_filter(results)

        logger.info(
            f"Root cause analysis complete: {len(ranked)} causes identified "
            f"from {len(dimensions)} dimensions + {len(list(combinations(dimensions,2)))} combos"
        )

        return ranked

    # ─────────────────────────────────────────
    # Single-Dimension Analysis
    # ─────────────────────────────────────────

    def _analyze_single_dimension(
        self,
        current_df: pd.DataFrame,
        baseline_df: pd.DataFrame,
        kpi_col: str,
        dimension: str,
        total_deviation: float,
    ) -> List[RootCauseResult]:
        results = []
        total_current = current_df[kpi_col].sum()
        dim_values = current_df[dimension].dropna().unique()

        for val in dim_values:
            cur_seg = current_df[current_df[dimension] == val][kpi_col]
            base_seg = baseline_df[baseline_df[dimension] == val][kpi_col]

            if len(cur_seg) == 0 or len(base_seg) == 0:
                continue

            cur_sum = cur_seg.sum()
            base_sum = base_seg.sum()
            seg_deviation = cur_sum - base_sum

            # Only include if deviation goes same direction as total
            if total_deviation * seg_deviation <= 0:
                continue  # This segment is counteracting the main trend

            contribution_pct = (seg_deviation / total_deviation * 100) if total_deviation != 0 else 0
            if abs(contribution_pct) < self.min_contribution:
                continue

            seg_size_pct = (cur_sum / total_current * 100) if total_current != 0 else 0
            seg_dev_pct = ((cur_sum - base_sum) / base_sum * 100) if base_sum != 0 else 0

            # Statistical test: t-test between segment distributions
            stat_result = self._ttest_significance(cur_seg, base_seg)

            confidence = self._compute_confidence(
                contribution_pct=contribution_pct,
                segment_size_pct=seg_size_pct,
                p_value=stat_result["p_value"],
                n_current=len(cur_seg),
                n_baseline=len(base_seg),
            )

            if confidence < self.confidence_threshold:
                continue

            results.append(RootCauseResult(
                rank=0,  # assigned later
                dimension=dimension,
                dimension_value=str(val),
                segment_combination={dimension: str(val)},
                contribution_pct=round(contribution_pct, 2),
                confidence_score=round(confidence, 3),
                affected_value=round(seg_deviation, 4),
                segment_size_pct=round(seg_size_pct, 2),
                segment_observed=round(cur_sum, 4),
                segment_expected=round(base_sum, 4),
                segment_deviation_pct=round(seg_dev_pct, 2),
                statistical_test=stat_result["test"],
                p_value=stat_result["p_value"],
                is_multi_dimensional=False,
                explanation=self._build_explanation(
                    dimension, str(val), seg_dev_pct, contribution_pct, seg_size_pct
                ),
            ))

        return results

    # ─────────────────────────────────────────
    # Multi-Dimension Combination Analysis
    # ─────────────────────────────────────────

    def _analyze_combination(
        self,
        current_df: pd.DataFrame,
        baseline_df: pd.DataFrame,
        kpi_col: str,
        dimensions: List[str],
        total_deviation: float,
    ) -> List[RootCauseResult]:
        """Find synergistic effects in cross-dimensional segments."""
        results = []
        total_current = current_df[kpi_col].sum()

        current_grouped = current_df.groupby(dimensions)[kpi_col].agg(["sum", "count"]).reset_index()
        baseline_grouped = baseline_df.groupby(dimensions)[kpi_col].agg(["sum", "count"]).reset_index()

        merged = current_grouped.merge(
            baseline_grouped, on=dimensions, suffixes=("_cur", "_base"), how="inner"
        )

        for _, row in merged.iterrows():
            cur_sum = row["sum_cur"]
            base_sum = row["sum_base"]
            seg_deviation = cur_sum - base_sum

            if total_deviation * seg_deviation <= 0:
                continue

            contribution_pct = (seg_deviation / total_deviation * 100) if total_deviation != 0 else 0
            if abs(contribution_pct) < self.min_contribution * 0.5:  # lower threshold for combos
                continue

            seg_size_pct = (cur_sum / total_current * 100) if total_current != 0 else 0
            seg_dev_pct = ((cur_sum - base_sum) / base_sum * 100) if base_sum != 0 else 0

            segment_combination = {dim: str(row[dim]) for dim in dimensions}
            dim_label = " × ".join(dimensions)
            val_label = " × ".join(str(row[dim]) for dim in dimensions)

            # Simplified confidence for combinations (less data per cell)
            n_cur = int(row["count_cur"])
            n_base = int(row["count_base"])
            base_confidence = min(n_cur, n_base) / 30  # needs ~30 points to trust
            confidence = min(base_confidence * (abs(contribution_pct) / 10), 0.9)

            if confidence < self.confidence_threshold * 0.8:
                continue

            results.append(RootCauseResult(
                rank=0,
                dimension=dim_label,
                dimension_value=val_label,
                segment_combination=segment_combination,
                contribution_pct=round(contribution_pct, 2),
                confidence_score=round(confidence, 3),
                affected_value=round(seg_deviation, 4),
                segment_size_pct=round(seg_size_pct, 2),
                segment_observed=round(cur_sum, 4),
                segment_expected=round(base_sum, 4),
                segment_deviation_pct=round(seg_dev_pct, 2),
                statistical_test="segment_comparison",
                p_value=None,
                is_multi_dimensional=True,
                explanation=self._build_explanation(
                    dim_label, val_label, seg_dev_pct, contribution_pct, seg_size_pct
                ),
            ))

        return results

    # ─────────────────────────────────────────
    # Scoring & Ranking
    # ─────────────────────────────────────────

    def _rank_and_filter(self, results: List[RootCauseResult]) -> List[RootCauseResult]:
        """
        Sort by composite score: contribution × confidence.
        Remove redundant entries where a multi-dim combo is dominated
        by one of its parent single-dim results.
        """
        if not results:
            return []

        # Composite score
        scored = sorted(
            results,
            key=lambda r: abs(r.contribution_pct) * r.confidence_score,
            reverse=True,
        )

        # Deduplicate: remove multi-dim combos where contribution < either parent
        seen_dims = {}
        final = []
        for r in scored:
            if not r.is_multi_dimensional:
                key = f"{r.dimension}:{r.dimension_value}"
                seen_dims[key] = r.contribution_pct
                final.append(r)
            else:
                # Only include combo if it explains MORE than individual parents
                parent_contributions = [
                    seen_dims.get(f"{dim}:{val}", 0)
                    for dim, val in r.segment_combination.items()
                ]
                max_parent = max(parent_contributions) if parent_contributions else 0
                if abs(r.contribution_pct) > abs(max_parent) * 0.7:
                    final.append(r)

        # Assign ranks
        top = final[: self.max_causes]
        for i, r in enumerate(top):
            r.rank = i + 1

        return top

    # ─────────────────────────────────────────
    # Statistical Tests
    # ─────────────────────────────────────────

    def _ttest_significance(self, current: pd.Series, baseline: pd.Series) -> dict:
        """Welch's t-test: are the two groups significantly different?"""
        try:
            if len(current) < 2 or len(baseline) < 2:
                return {"test": "insufficient_data", "p_value": 1.0}

            _, p_value = ttest_ind(current, baseline, equal_var=False, alternative="two-sided")
            return {"test": "welch_t_test", "p_value": float(p_value)}
        except Exception:
            return {"test": "error", "p_value": 1.0}

    def _compute_confidence(
        self,
        contribution_pct: float,
        segment_size_pct: float,
        p_value: float,
        n_current: int,
        n_baseline: int,
    ) -> float:
        """
        Composite confidence score (0–1) combining:
          - Statistical significance (p-value)
          - Sample size (small segments are unreliable)
          - Contribution magnitude (larger = more trustworthy)
        """
        # Statistical significance component (0–1)
        stat_confidence = max(0, 1 - p_value * 10)  # p=0.05 → 0.5, p=0.01 → 0.9

        # Sample size component (0–1)
        min_n = min(n_current, n_baseline)
        size_confidence = min(min_n / 50, 1.0)  # 50 points = full confidence

        # Contribution magnitude component (0–1)
        magnitude_confidence = min(abs(contribution_pct) / 20, 1.0)  # 20% = full

        # Weighted composite
        confidence = (
            0.4 * stat_confidence +
            0.35 * size_confidence +
            0.25 * magnitude_confidence
        )

        return float(np.clip(confidence, 0, 1))

    def _build_explanation(
        self,
        dimension: str,
        value: str,
        seg_dev_pct: float,
        contribution_pct: float,
        seg_size_pct: float,
    ) -> str:
        direction_word = "dropped" if seg_dev_pct < 0 else "increased"
        return (
            f"The '{value}' segment in '{dimension}' {direction_word} by "
            f"{abs(seg_dev_pct):.1f}%, contributing {abs(contribution_pct):.1f}% "
            f"of the total deviation. This segment represents "
            f"{seg_size_pct:.1f}% of overall volume."
        )