import logging
from datetime import datetime, timedelta

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from app.core.config import settings

logger = logging.getLogger(__name__)

scheduler = AsyncIOScheduler(timezone="UTC")


async def start_scheduler():
    """Register all scheduled jobs and start the scheduler."""

    # 1. Data ingestion — runs every N minutes
    scheduler.add_job(
        _run_all_ingestions,
        trigger=IntervalTrigger(minutes=settings.INGESTION_INTERVAL_MINUTES),
        id="ingestion_sweep",
        name="Data Ingestion Sweep",
        replace_existing=True,
        misfire_grace_time=60,
    )

    # 2. Anomaly detection — runs every N minutes
    scheduler.add_job(
        _run_anomaly_detection,
        trigger=IntervalTrigger(minutes=settings.ANALYSIS_INTERVAL_MINUTES),
        id="anomaly_detection",
        name="Anomaly Detection Sweep",
        replace_existing=True,
        misfire_grace_time=60,
    )

    # 3. Baseline recomputation — daily at 2 AM UTC
    scheduler.add_job(
        _recompute_baselines,
        trigger=CronTrigger(hour=2, minute=0),
        id="baseline_recompute",
        name="Daily Baseline Recomputation",
        replace_existing=True,
    )

    # 4. Drift detection — daily at 3 AM UTC
    scheduler.add_job(
        _drift_detection_sweep,
        trigger=CronTrigger(hour=3, minute=0),
        id="drift_detection",
        name="Daily Drift Detection Sweep",
        replace_existing=True,
    )

    scheduler.start()
    logger.info(
        f"⏰ Scheduler started | "
        f"Ingestion: every {settings.INGESTION_INTERVAL_MINUTES}m | "
        f"Analysis: every {settings.ANALYSIS_INTERVAL_MINUTES}m"
    )


async def stop_scheduler():
    """Gracefully shut down the scheduler."""
    if scheduler.running:
        scheduler.shutdown(wait=False)
        logger.info("⏰ Scheduler stopped")


# ─────────────────────────────────────────────
# Job Implementations
# ─────────────────────────────────────────────

async def _run_all_ingestions():
    """Trigger ingestion for all active data sources."""
    logger.info("🔄 Running scheduled ingestion sweep...")
    try:
        from app.db.session import AsyncSessionLocal
        from sqlalchemy import select
        from app.db.database import DataSource
        from app.workers.ingestion_worker import ingest_data_source

        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(DataSource).where(DataSource.is_active == True)
            )
            sources = result.scalars().all()

        logger.info(f"Found {len(sources)} active data sources")
        for source in sources:
            try:
                await ingest_data_source(source.id)
            except Exception as e:
                logger.error(f"Ingestion failed for source {source.name}: {e}")

    except Exception as e:
        logger.error(f"Ingestion sweep failed: {e}", exc_info=True)


async def _run_anomaly_detection():
    """Run anomaly detection on all active KPIs."""
    logger.info("🔍 Running scheduled anomaly detection...")
    try:
        from app.db.session import AsyncSessionLocal
        from sqlalchemy import select
        from app.db.database import KPI
        from app.workers.analysis_worker import run_kpi_analysis

        async with AsyncSessionLocal() as db:
            result = await db.execute(select(KPI).where(KPI.is_active == True))
            kpis = result.scalars().all()

        logger.info(f"Analysing {len(kpis)} active KPIs")
        for kpi in kpis:
            try:
                await run_kpi_analysis(kpi.id)
            except Exception as e:
                logger.error(f"Analysis failed for KPI {kpi.name}: {e}")

    except Exception as e:
        logger.error(f"Anomaly detection sweep failed: {e}", exc_info=True)


async def _recompute_baselines():
    """Recompute baselines for all active KPIs (runs daily)."""
    logger.info("📊 Recomputing baselines...")
    try:
        from app.db.session import AsyncSessionLocal
        from sqlalchemy import select
        from app.models.database import KPI
        from app.workers.analysis_worker import recompute_kpi_baseline

        async with AsyncSessionLocal() as db:
            result = await db.execute(select(KPI).where(KPI.is_active == True))
            kpis = result.scalars().all()

        for kpi in kpis:
            try:
                await recompute_kpi_baseline(kpi.id)
            except Exception as e:
                logger.error(f"Baseline recompute failed for {kpi.name}: {e}")

        logger.info(f"✅ Baselines recomputed for {len(kpis)} KPIs")

    except Exception as e:
        logger.error(f"Baseline recomputation failed: {e}", exc_info=True)


async def _drift_detection_sweep():
    """Run drift detection on all active KPIs."""
    logger.info("🌊 Running drift detection sweep...")
    try:
        from app.db.session import AsyncSessionLocal
        from sqlalchemy import select
        from app.models.database import KPI, KPIDataPoint
        from app.services.detection.anomaly_detector import AnomalyDetector
        import pandas as pd

        detector = AnomalyDetector()
        now = datetime.utcnow()

        async with AsyncSessionLocal() as db:
            kpi_result = await db.execute(select(KPI).where(KPI.is_active == True))
            kpis = kpi_result.scalars().all()

            for kpi in kpis:
                try:
                    recent_since = now - timedelta(days=7)
                    hist_start = now - timedelta(days=90)
                    hist_end = recent_since

                    async def fetch(start, end):
                        r = await db.execute(
                            select(KPIDataPoint).where(
                                KPIDataPoint.kpi_id == kpi.id,
                                KPIDataPoint.timestamp >= start,
                                KPIDataPoint.timestamp < end,
                            )
                        )
                        rows = r.scalars().all()
                        return pd.DataFrame([{"timestamp": x.timestamp, "value": x.value} for x in rows])

                    recent_df = await fetch(recent_since, now)
                    hist_df = await fetch(hist_start, hist_end)

                    drift = detector.detect_drift(recent_df, hist_df)
                    if drift["drift_detected"]:
                        logger.warning(
                            f"⚠️ Drift detected in KPI '{kpi.name}': "
                            f"mean shift {drift['relative_shift_pct']:+.1f}% | "
                            f"p={drift['p_value']:.4f} | {drift['recommendation']}"
                        )

                except Exception as e:
                    logger.error(f"Drift check failed for {kpi.name}: {e}")

    except Exception as e:
        logger.error(f"Drift detection sweep failed: {e}", exc_info=True)