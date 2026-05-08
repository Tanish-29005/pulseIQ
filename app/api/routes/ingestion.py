from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from pydantic import BaseModel
from typing import Optional, Dict, Any
import pandas as pd
import io

from app.db.session import get_db
from app.db.database import DataSource, DataSourceType, KPI, IngestionLog

router = APIRouter()


class DataSourceCreate(BaseModel):
    name: str
    source_type: str
    connection_config: Dict[str, Any]
    schema_mapping: Optional[Dict] = None


class KPICreate(BaseModel):
    data_source_id: str
    name: str
    display_name: str
    unit: Optional[str] = None
    aggregation: str = "sum"
    dimensions: list = []


@router.post("/sources", status_code=201)
async def create_data_source(
    payload: DataSourceCreate,
    db: AsyncSession = Depends(get_db)
):
    """Register a new data source."""
    source = DataSource(
        name=payload.name,
        source_type=payload.source_type,
        connection_config=payload.connection_config,
        schema_mapping=payload.schema_mapping,
    )
    db.add(source)
    await db.commit()
    await db.refresh(source)
    return {"id": source.id, "name": source.name, "message": "Data source created"}


@router.post("/kpis", status_code=201)
async def create_kpi(payload: KPICreate, db: AsyncSession = Depends(get_db)):
    """Register a KPI to be tracked."""
    kpi = KPI(
        data_source_id=payload.data_source_id,
        name=payload.name,
        display_name=payload.display_name,
        unit=payload.unit,
        aggregation=payload.aggregation,
        dimensions=payload.dimensions,
    )
    db.add(kpi)
    await db.commit()
    await db.refresh(kpi)
    return {"id": kpi.id, "name": kpi.name, "message": "KPI registered"}


@router.post("/upload/csv")
async def ingest_csv(
    kpi_id: str,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
):
    """Upload a CSV file and ingest its data for a KPI."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files accepted")

    content = await file.read()
    df = pd.read_csv(io.StringIO(content.decode("utf-8")))

    if "timestamp" not in df.columns or "value" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail="CSV must contain 'timestamp' and 'value' columns"
        )

    return {
        "rows_parsed": len(df),
        "columns": df.columns.tolist(),
        "preview": df.head(3).to_dict(orient="records"),
        "message": f"CSV parsed successfully. {len(df)} rows ready for ingestion."
    }


@router.get("/sources")
async def list_sources(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(DataSource))
    sources = result.scalars().all()
    return [{"id": s.id, "name": s.name, "type": s.source_type, "active": s.is_active} for s in sources]


@router.get("/kpis")
async def list_kpis(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(KPI))
    kpis = result.scalars().all()
    return [
        {
            "id": k.id,
            "name": k.name,
            "display_name": k.display_name,
            "unit": k.unit,
            "dimensions": k.dimensions,
            "aggregation": k.aggregation,
        }
        for k in kpis
    ]