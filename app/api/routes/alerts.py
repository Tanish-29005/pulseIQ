from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

from app.db.session import get_db
from app.db.database import Alert, AlertStatus

router = APIRouter()


class AlertUpdate(BaseModel):
    status: Optional[str] = None
    acknowledged_by: Optional[str] = None
    resolution_note: Optional[str] = None


@router.get("")
async def list_alerts(
    status: Optional[str] = None,
    limit: int = 20,
    db: AsyncSession = Depends(get_db)
):
    query = select(Alert).order_by(desc(Alert.created_at)).limit(limit)
    if status:
        query = query.where(Alert.status == status)
    result = await db.execute(query)
    alerts = result.scalars().all()
    return [
        {
            "id": a.id,
            "title": a.title,
            "severity": a.severity,
            "status": a.status,
            "summary": a.summary,
            "estimated_impact": a.estimated_impact,
            "impact_unit": a.impact_unit,
            "created_at": a.created_at,
        }
        for a in alerts
    ]


@router.patch("/{alert_id}")
async def update_alert(
    alert_id: str,
    payload: AlertUpdate,
    db: AsyncSession = Depends(get_db)
):
    result = await db.execute(select(Alert).where(Alert.id == alert_id))
    alert = result.scalar_one_or_none()
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")

    if payload.status:
        alert.status = payload.status
        if payload.status == AlertStatus.RESOLVED:
            alert.resolved_at = datetime.utcnow()
    if payload.acknowledged_by:
        alert.acknowledged_by = payload.acknowledged_by
        alert.acknowledged_at = datetime.utcnow()
    if payload.resolution_note:
        alert.resolution_note = payload.resolution_note

    await db.commit()
    return {"message": "Alert updated", "id": alert_id}