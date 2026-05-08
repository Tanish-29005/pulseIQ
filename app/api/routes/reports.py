from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from app.db.session import get_db
from app.db.database import Anomaly, RootCause, KPI
from app.services.reporting.narrative import NarrativeGenerator

router = APIRouter()
narrator = NarrativeGenerator()


@router.get("/{anomaly_id}/narrative")
async def get_narrative_report(anomaly_id: str, db: AsyncSession = Depends(get_db)):
    """Generate or retrieve a narrative report for an anomaly."""
    anomaly_result = await db.execute(select(Anomaly).where(Anomaly.id == anomaly_id))
    anomaly = anomaly_result.scalar_one_or_none()
    if not anomaly:
        raise HTTPException(status_code=404, detail="Anomaly not found")

    kpi_result = await db.execute(select(KPI).where(KPI.id == anomaly.kpi_id))
    kpi = kpi_result.scalar_one_or_none()

    rc_result = await db.execute(
        select(RootCause).where(RootCause.anomaly_id == anomaly_id).order_by(RootCause.rank)
    )
    root_causes_db = rc_result.scalars().all()

    # Convert DB models to RootCauseResult-compatible objects
    from app.services.analysis.root_cause import RootCauseResult
    root_causes = [
        RootCauseResult(
            rank=rc.rank,
            dimension=rc.dimension,
            dimension_value=rc.dimension_value,
            segment_combination=rc.segment_combination or {},
            contribution_pct=rc.contribution_pct,
            confidence_score=rc.confidence_score,
            affected_value=rc.affected_value,
            segment_size_pct=rc.segment_size_pct,
            segment_observed=rc.segment_observed,
            segment_expected=rc.segment_expected,
            segment_deviation_pct=rc.segment_deviation_pct,
            statistical_test="db",
            explanation=f"{rc.dimension_value} contributed {rc.contribution_pct:.1f}% of deviation",
        )
        for rc in root_causes_db
    ]

    report = await narrator.generate(
        kpi_name=kpi.display_name if kpi else "Unknown KPI",
        kpi_unit=kpi.unit or "" if kpi else "",
        observed_value=anomaly.observed_value,
        expected_value=anomaly.expected_value,
        deviation_pct=anomaly.deviation_pct,
        direction=anomaly.direction.value,
        detection_period=f"{anomaly.period_start.date()} to {anomaly.period_end.date()}",
        root_causes=root_causes,
    )

    return {
        "anomaly_id": anomaly_id,
        "executive_summary": report.executive_summary,
        "what_happened": report.what_happened,
        "why_it_happened": report.why_it_happened,
        "who_is_affected": report.who_is_affected,
        "recommended_actions": report.recommended_actions,
        "business_impact": report.business_impact,
        "urgency_level": report.urgency_level,
        "confidence_summary": report.confidence_summary,
    }