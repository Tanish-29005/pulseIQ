import logging
from datetime import datetime
from app.db.session import AsyncSessionLocal
from app.models.database import DataSource, KPIDataPoint, IngestionLog
from app.services.ingestion.ingestor import get_ingestor, IngestionPipeline
from sqlalchemy import select

logger = logging.getLogger(__name__)


async def ingest_data_source(source_id: str) -> None:
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(DataSource).where(DataSource.id == source_id))
        source = result.scalar_one_or_none()
        if not source:
            return

        log = IngestionLog(data_source_id=source_id, status="running")
        db.add(log)
        await db.flush()

        try:
            ingestor = get_ingestor(source.source_type, source.connection_config)
            dimensions = list(source.schema_mapping.keys()) if source.schema_mapping else []
            pipeline = IngestionPipeline(ingestor, dimensions)
            df = await pipeline.run()

            rows_added = 0
            for _, row in df.iterrows():
                dims = {col: str(row[col]) for col in dimensions if col in row and col not in ("timestamp", "value")}
                point = KPIDataPoint(
                    kpi_id=source_id,  # simplified — in prod, map to correct KPI
                    timestamp=row["timestamp"],
                    value=float(row["value"]),
                    dimensions=dims if dims else None,
                )
                db.add(point)
                rows_added += 1

            log.status = "success"
            log.rows_ingested = rows_added
            log.completed_at = datetime.utcnow()
            source.last_ingested_at = datetime.utcnow()
            await db.commit()
            logger.info(f"✅ Ingested {rows_added} rows for source '{source.name}'")

        except Exception as e:
            log.status = "failed"
            log.error_message = str(e)
            log.completed_at = datetime.utcnow()
            await db.commit()
            logger.error(f"❌ Ingestion failed for '{source.name}': {e}")