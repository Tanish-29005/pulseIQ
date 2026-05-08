import logging
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import select, desc

from app.core.config import settings
from app.db.session import AsyncSessionLocal
from app.db.database import (
    Alert, AlertSeverity, Anomaly, AnomalyDirection,
    KPI, KPIBaseline, KPIDataPoint, RootCause,
)
from app.services.detection.anomaly_detector import AnomalyDetector
from app.services.analysis.root_cause import RootCauseAnalyzer
from app.services.analysis.simulator import WhatIfSimulator, SimulationScenario
from app.services.reporting.narrative import NarrativeGenerator

logger = logging.getLogger(__name__)

detector = AnomalyDetector()
analyzer = RootCauseAnalyzer()
simulator = WhatIfSimulator()
narrator = NarrativeGenerator()


async def run_kpi_analysis(kpi_id: str) -> None:
    """
    Full analysis pipeline for a single KPI.
    Called by the scheduler or manual trigger.
    """
    async with AsyncSessionLocal() as db:
        # 1. Load KPI definition
        kpi_result = await db.execute(select(KPI).where(KPI.id == kpi_id))
        kpi = kpi_result.scalar_one_or_none()
        if not kpi or not kpi.is_active:
            logger.warning(f"KPI {kpi_id} not found or inactive. Skipping.")
            return

        logger.info(f"🔍 Analysing KPI: {kpi.display_name}")

        # 2. Fetch recent data (current period)
        period_end = datetime.utcnow()
        period_start = period_end - timedelta(hours=24)

        current_rows = await _fetch_data(db, kpi_id, period_start, period_end)
        if current_rows.empty:
            logger.info(f"No data for {kpi.name} in current period. Skipping.")
            return

        # 3. Fetch history for baseline
        history_start = period_end - timedelta(days=settings.BASELINE_WINDOW_DAYS)
        history_rows = await _fetch_data(db, kpi_id, history_start, period_start)

        if len(history_rows) < settings.MIN_HISTORY_DAYS:
            logger.info(f"Insufficient history for {kpi.name} ({len(history_rows)} points). Skipping.")
            return

        # 4. Aggregate current value
        current_value = _aggregate(current_rows, kpi.aggregation)
        history_daily = history_rows.set_index("timestamp").resample("D")["value"].agg(kpi.aggregation).reset_index()

        # 5. Run anomaly detection
        anomaly_result = detector.detect(
            kpi_id=kpi_id,
            kpi_name=kpi.display_name,
            history_df=history_daily,
            current_value=current_value,
            period_start=period_start,
            period_end=period_end,
        )

        if anomaly_result is None:
            logger.info(f"✅ {kpi.display_name}: No anomaly detected")
            return

        # 6. Persist anomaly record
        anomaly_db = Anomaly(
            kpi_id=kpi_id,
            period_start=period_start,
            period_end=period_end,
            observed_value=anomaly_result.observed_value,
            expected_value=anomaly_result.expected_value,
            deviation_pct=anomaly_result.deviation_pct,
            z_score=anomaly_result.z_score,
            direction=anomaly_result.direction,
            detection_method=anomaly_result.detection_method,
            anomaly_score=anomaly_result.anomaly_score,
            is_confirmed=True,
        )
        db.add(anomaly_db)
        await db.flush()  # get anomaly_db.id

        # 7. Root cause analysis (if dimension columns available)
        root_cause_records = []
        if kpi.dimensions:
            history_with_dims = await _fetch_data_with_dims(db, kpi_id, history_start, period_start)
            current_with_dims = await _fetch_data_with_dims(db, kpi_id, period_start, period_end)

            if not current_with_dims.empty and not history_with_dims.empty:
                total_dev = anomaly_result.observed_value - anomaly_result.expected_value

                rc_results = analyzer.analyze(
                    current_df=current_with_dims,
                    baseline_df=history_with_dims,
                    kpi_column="value",
                    dimensions=kpi.dimensions,
                    total_deviation=total_dev,
                )

                for rc in rc_results:
                    rc_db = RootCause(
                        anomaly_id=anomaly_db.id,
                        rank=rc.rank,
                        dimension=rc.dimension,
                        dimension_value=rc.dimension_value,
                        segment_combination=rc.segment_combination,
                        contribution_pct=rc.contribution_pct,
                        confidence_score=rc.confidence_score,
                        affected_value=rc.affected_value,
                        segment_size_pct=rc.segment_size_pct,
                        segment_observed=rc.segment_observed,
                        segment_expected=rc.segment_expected,
                        segment_deviation_pct=rc.segment_deviation_pct,
                    )
                    db.add(rc_db)
                    root_cause_records.append(rc)

        # 8. Determine alert severity
        severity = _compute_severity(anomaly_result.deviation_pct, anomaly_result.anomaly_score)

        # 9. Generate narrative report
        report = await narrator.generate(
            kpi_name=kpi.display_name,
            kpi_unit=kpi.unit or "",
            observed_value=anomaly_result.observed_value,
            expected_value=anomaly_result.expected_value,
            deviation_pct=anomaly_result.deviation_pct,
            direction=anomaly_result.direction.value,
            detection_period=f"{period_start.date()} to {period_end.date()}",
            root_causes=root_cause_records,
        )

        # 10. Create alert
        alert_title = (
            f"{kpi.display_name} {anomaly_result.direction.value.upper()} "
            f"{abs(anomaly_result.deviation_pct):.1f}% from baseline"
        )

        alert_db = Alert(
            anomaly_id=anomaly_db.id,
            severity=severity,
            title=alert_title,
            summary=report.executive_summary,
            estimated_impact=abs(anomaly_result.observed_value - anomaly_result.expected_value),
            impact_unit=kpi.unit or "units",
        )
        db.add(alert_db)
        await db.commit()

        logger.info(
            f"🚨 Alert created | {alert_title} | "
            f"Severity: {severity.value} | "
            f"Root causes: {len(root_cause_records)}"
        )

        # 11. Send notifications
        await _send_notifications(alert_db, anomaly_result, report)


async def recompute_kpi_baseline(kpi_id: str) -> None:
    """Recompute and persist baseline stats for a KPI."""
    async with AsyncSessionLocal() as db:
        kpi_result = await db.execute(select(KPI).where(KPI.id == kpi_id))
        kpi = kpi_result.scalar_one_or_none()
        if not kpi:
            return

        end = datetime.utcnow()
        start = end - timedelta(days=settings.BASELINE_WINDOW_DAYS)

        history = await _fetch_data(db, kpi_id, start, end)
        if len(history) < 3:
            logger.warning(f"Not enough data to recompute baseline for {kpi.name}")
            return

        stats = detector.compute_baseline(history["value"])

        baseline = KPIBaseline(
            kpi_id=kpi_id,
            window_start=start,
            window_end=end,
            mean=stats.mean,
            std_dev=stats.std,
            median=stats.median,
            p25=stats.p25,
            p75=stats.p75,
            p95=stats.p95,
            sample_count=stats.sample_count,
        )
        db.add(baseline)
        await db.commit()
        logger.info(f"📊 Baseline recomputed for {kpi.name}: μ={stats.mean:.2f}, σ={stats.std:.2f}")


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

async def _fetch_data(db, kpi_id: str, start: datetime, end: datetime) -> pd.DataFrame:
    result = await db.execute(
        select(KPIDataPoint).where(
            KPIDataPoint.kpi_id == kpi_id,
            KPIDataPoint.timestamp >= start,
            KPIDataPoint.timestamp <= end,
        ).order_by(KPIDataPoint.timestamp)
    )
    rows = result.scalars().all()
    return pd.DataFrame([{"timestamp": r.timestamp, "value": r.value} for r in rows])


async def _fetch_data_with_dims(db, kpi_id: str, start: datetime, end: datetime) -> pd.DataFrame:
    result = await db.execute(
        select(KPIDataPoint).where(
            KPIDataPoint.kpi_id == kpi_id,
            KPIDataPoint.timestamp >= start,
            KPIDataPoint.timestamp <= end,
        )
    )
    rows = result.scalars().all()
    records = []
    for r in rows:
        record = {"timestamp": r.timestamp, "value": r.value}
        if r.dimensions:
            record.update(r.dimensions)
        records.append(record)
    return pd.DataFrame(records)


def _aggregate(df: pd.DataFrame, method: str) -> float:
    if method == "sum":
        return float(df["value"].sum())
    elif method == "avg":
        return float(df["value"].mean())
    elif method == "count":
        return float(len(df))
    elif method == "p95":
        return float(df["value"].quantile(0.95))
    return float(df["value"].sum())


def _compute_severity(deviation_pct: float, anomaly_score: float) -> AlertSeverity:
    abs_dev = abs(deviation_pct)
    if abs_dev >= 30 or anomaly_score >= 0.9:
        return AlertSeverity.CRITICAL
    elif abs_dev >= 20 or anomaly_score >= 0.75:
        return AlertSeverity.HIGH
    elif abs_dev >= 10 or anomaly_score >= 0.6:
        return AlertSeverity.MEDIUM
    return AlertSeverity.LOW


async def _send_notifications(alert, anomaly_result, report):
    """Fire-and-forget notification dispatch."""
    try:
        from app.services.reporting.notifier import send_slack_alert, send_email_alert
        if settings.SLACK_WEBHOOK_URL:
            await send_slack_alert(alert, anomaly_result, report)
        if settings.ALERT_EMAIL_TO:
            await send_email_alert(alert, anomaly_result, report)
    except Exception as e:
        logger.error(f"Notification failed: {e}")