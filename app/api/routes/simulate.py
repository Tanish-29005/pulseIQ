from datetime import datetime, timedelta
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
import pandas as pd

from app.db.session import get_db
from app.db.database import Anomaly, KPIDataPoint, RootCause, KPI
from app.schemas.simulate import SimulateRequest, SimulateResponse, ScenarioResult
from app.services.analysis.simulator import WhatIfSimulator, SimulationScenario

router = APIRouter()
simulator = WhatIfSimulator()


@router.post("/{anomaly_id}", response_model=SimulateResponse)
async def run_simulation(
    anomaly_id: str,
    request: SimulateRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Run what-if simulations for a given anomaly.

    Provide custom scenarios or leave empty to auto-simulate all root causes.
    Returns ranked projections of how much each fix would recover.
    """
    # Fetch anomaly
    anomaly_result = await db.execute(select(Anomaly).where(Anomaly.id == anomaly_id))
    anomaly = anomaly_result.scalar_one_or_none()
    if not anomaly:
        raise HTTPException(status_code=404, detail="Anomaly not found")

    # Fetch KPI
    kpi_result = await db.execute(select(KPI).where(KPI.id == anomaly.kpi_id))
    kpi = kpi_result.scalar_one_or_none()

    # Fetch root causes
    rc_result = await db.execute(
        select(RootCause)
        .where(RootCause.anomaly_id == anomaly_id)
        .order_by(RootCause.rank)
    )
    root_causes = rc_result.scalars().all()

    if not root_causes:
        raise HTTPException(status_code=400, detail="No root causes found. Run analysis first.")

    # Fetch current period data
    current_data = await _fetch_period_data(
        db, anomaly.kpi_id, anomaly.period_start, anomaly.period_end
    )

    # Fetch baseline data (30 days prior)
    baseline_start = anomaly.period_start - timedelta(days=30)
    baseline_data = await _fetch_period_data(
        db, anomaly.kpi_id, baseline_start, anomaly.period_start
    )

    if current_data.empty or baseline_data.empty:
        raise HTTPException(status_code=400, detail="Insufficient data for simulation.")

    # Build scenarios
    if request.scenarios:
        scenarios = [
            SimulationScenario(
                segment_combination=s.segment_combination,
                fix_type=s.fix_type,
                improvement_pct=s.improvement_pct,
                custom_value=s.custom_value,
            )
            for s in request.scenarios
        ]
    else:
        # Auto-generate from root causes
        scenarios = [
            SimulationScenario(
                segment_combination=rc.segment_combination,
                fix_type="restore_to_baseline",
            )
            for rc in root_causes
        ]

    # Run simulations
    results = simulator.simulate(
        current_df=current_data,
        baseline_df=baseline_data,
        kpi_column="value",
        total_anomaly_deviation=anomaly.observed_value - anomaly.expected_value,
        scenarios=scenarios,
    )

    scenario_responses = [
        ScenarioResult(
            segment_combination=r.scenario.segment_combination,
            fix_type=r.scenario.fix_type,
            projected_recovery=r.projected_recovery,
            projected_recovery_pct=r.projected_recovery_pct,
            confidence=r.confidence,
            gap_to_close=r.gap_to_close,
            sensitivity_pessimistic=r.sensitivity["pessimistic"],
            sensitivity_expected=r.sensitivity["expected"],
            sensitivity_optimistic=r.sensitivity["optimistic"],
            assumptions=r.assumptions,
        )
        for r in results
    ]

    total_potential_recovery = sum(r.projected_recovery for r in results)
    total_recovery_pct = (
        total_potential_recovery / abs(anomaly.observed_value - anomaly.expected_value) * 100
        if anomaly.observed_value != anomaly.expected_value else 0
    )

    return SimulateResponse(
        anomaly_id=anomaly_id,
        kpi_name=kpi.display_name if kpi else "Unknown",
        total_deviation=round(anomaly.observed_value - anomaly.expected_value, 2),
        scenarios=scenario_responses,
        total_potential_recovery=round(total_potential_recovery, 2),
        total_recovery_pct=round(total_recovery_pct, 2),
        scenario_count=len(scenario_responses),
    )


async def _fetch_period_data(
    db: AsyncSession, kpi_id: str, start: datetime, end: datetime
) -> pd.DataFrame:
    result = await db.execute(
        select(KPIDataPoint).where(
            KPIDataPoint.kpi_id == kpi_id,
            KPIDataPoint.timestamp >= start,
            KPIDataPoint.timestamp <= end,
        )
    )
    rows = result.scalars().all()
    if not rows:
        return pd.DataFrame()

    records = []
    for r in rows:
        record = {"timestamp": r.timestamp, "value": r.value}
        if r.dimensions:
            record.update(r.dimensions)
        records.append(record)

    return pd.DataFrame(records)