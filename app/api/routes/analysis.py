from datetime import datetime, timedelta
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.db.database import Anomaly, KPI, KPIDataPoint, KPIBaseline, RootCause
from app.schemas.analysis import (
    AnomalyResponse, AnomalyListResponse, RootCauseResponse,
    DriftCheckRequest, DriftCheckResponse, ManualAnalysisRequest
)
from app.services.detection.anomaly_detector import AnomalyDetector
from app.services.analysis.root_cause import RootCauseAnalyzer
from app.workers.analysis_worker import run_kpi_analysis
import pandas as pd

router = APIRouter()
detector = AnomalyDetector()
analyzer = RootCauseAnalyzer()


@router.get("/anomalies", response_model=AnomalyListResponse)
async def list_anomalies(
    kpi_id: Optional[str] = None,
    severity: Optional[str] = None,
    days: int = Query(default=7, ge=1, le=90),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """List detected anomalies with optional filters."""
    since = datetime.utcnow() - timedelta(days=days)

    query = (
        select(Anomaly)
        .where(Anomaly.detected_at >= since)
        .order_by(desc(Anomaly.detected_at))
        .limit(limit)
    )
    if kpi_id:
        query = query.where(Anomaly.kpi_id == kpi_id)

    result = await db.execute(query)
    anomalies = result.scalars().all()

    return AnomalyListResponse(
        total=len(anomalies),
        anomalies=[AnomalyResponse.from_orm(a) for a in anomalies],
    )


@router.get("/anomalies/{anomaly_id}", response_model=AnomalyResponse)
async def get_anomaly(anomaly_id: str, db: AsyncSession = Depends(get_db)):
    """Get a specific anomaly with its root causes."""
    result = await db.execute(select(Anomaly).where(Anomaly.id == anomaly_id))
    anomaly = result.scalar_one_or_none()

    if not anomaly:
        raise HTTPException(status_code=404, detail="Anomaly not found")

    return AnomalyResponse.from_orm(anomaly)


@router.get("/anomalies/{anomaly_id}/root-causes", response_model=list[RootCauseResponse])
async def get_root_causes(anomaly_id: str, db: AsyncSession = Depends(get_db)):
    """Get ranked root causes for a specific anomaly."""
    result = await db.execute(
        select(RootCause)
        .where(RootCause.anomaly_id == anomaly_id)
        .order_by(RootCause.rank)
    )
    causes = result.scalars().all()

    if not causes:
        raise HTTPException(status_code=404, detail="No root causes found for this anomaly")

    return [RootCauseResponse.from_orm(c) for c in causes]


@router.post("/trigger", status_code=202)
async def trigger_analysis(
    request: ManualAnalysisRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """
    Manually trigger anomaly detection for a specific KPI.
    Runs asynchronously in the background.
    """
    # Verify KPI exists
    result = await db.execute(select(KPI).where(KPI.id == request.kpi_id))
    kpi = result.scalar_one_or_none()

    if not kpi:
        raise HTTPException(status_code=404, detail="KPI not found")

    background_tasks.add_task(run_kpi_analysis, kpi_id=request.kpi_id)

    return {
        "message": f"Analysis triggered for KPI '{kpi.display_name}'",
        "kpi_id": request.kpi_id,
        "status": "queued",
    }


@router.post("/drift-check", response_model=DriftCheckResponse)
async def check_drift(
    request: DriftCheckRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Check if a KPI's recent distribution has drifted significantly
    from its historical baseline. Indicates when baselines need recomputation.
    """
    # Fetch recent data
    recent_since = datetime.utcnow() - timedelta(days=request.recent_window_days)
    historical_until = recent_since
    historical_since = historical_until - timedelta(days=request.historical_window_days)

    async def fetch_period(start: datetime, end: datetime):
        result = await db.execute(
            select(KPIDataPoint)
            .where(
                KPIDataPoint.kpi_id == request.kpi_id,
                KPIDataPoint.timestamp >= start,
                KPIDataPoint.timestamp < end,
            )
        )
        rows = result.scalars().all()
        return pd.DataFrame([{"timestamp": r.timestamp, "value": r.value} for r in rows])

    recent_df = await fetch_period(recent_since, datetime.utcnow())
    historical_df = await fetch_period(historical_since, historical_until)

    if recent_df.empty or historical_df.empty:
        raise HTTPException(
            status_code=400,
            detail="Insufficient data for drift analysis. Need data in both periods."
        )

    drift_result = detector.detect_drift(recent_df, historical_df)

    return DriftCheckResponse(
        kpi_id=request.kpi_id,
        drift_detected=drift_result["drift_detected"],
        p_value=drift_result["p_value"],
        mean_shift=drift_result["mean_shift"],
        relative_shift_pct=drift_result["relative_shift_pct"],
        recommendation=drift_result["recommendation"],
        recent_window_days=request.recent_window_days,
        historical_window_days=request.historical_window_days,
    )


@router.get("/kpis/{kpi_id}/summary")
async def kpi_summary(
    kpi_id: str,
    days: int = Query(default=30, ge=7, le=365),
    db: AsyncSession = Depends(get_db),
):
    """Get a health summary for a KPI: anomaly count, trend, baseline stats."""
    since = datetime.utcnow() - timedelta(days=days)

    # Anomaly count
    anomaly_result = await db.execute(
        select(Anomaly).where(
            Anomaly.kpi_id == kpi_id,
            Anomaly.detected_at >= since,
        )
    )
    anomalies = anomaly_result.scalars().all()

    # Latest baseline
    baseline_result = await db.execute(
        select(KPIBaseline)
        .where(KPIBaseline.kpi_id == kpi_id)
        .order_by(desc(KPIBaseline.computed_at))
        .limit(1)
    )
    baseline = baseline_result.scalar_one_or_none()

    return {
        "kpi_id": kpi_id,
        "period_days": days,
        "anomaly_count": len(anomalies),
        "open_anomalies": sum(1 for a in anomalies if a.is_confirmed),
        "baseline": {
            "mean": baseline.mean if baseline else None,
            "std": baseline.std_dev if baseline else None,
            "computed_at": baseline.computed_at if baseline else None,
        } if baseline else None,
        "anomaly_rate_pct": round(len(anomalies) / days * 100, 1),
    }