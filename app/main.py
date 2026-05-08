import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.api.routes import ingestion, analysis, alerts, reports, health, simulate
from app.core.config import settings
from app.db.session import init_db
from app.workers.scheduler import start_scheduler, stop_scheduler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pulseiq")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app lifecycle: startup and shutdown."""
    logger.info("🚀 PulseIQ starting up...")
    await init_db()
    await start_scheduler()
    logger.info("✅ PulseIQ is live")
    yield
    logger.info("🛑 PulseIQ shutting down...")
    await stop_scheduler()


app = FastAPI(
    title="PulseIQ",
    description="Intelligent KPI Anomaly Detection & Root Cause Analysis Engine",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(health.router, tags=["Health"])
app.include_router(ingestion.router, prefix="/api/v1/ingest", tags=["Data Ingestion"])
app.include_router(analysis.router, prefix="/api/v1/analysis", tags=["Analysis"])
app.include_router(alerts.router, prefix="/api/v1/alerts", tags=["Alerts"])
app.include_router(reports.router, prefix="/api/v1/reports", tags=["Reports"])
app.include_router(simulate.router, prefix="/api/v1/simulate", tags=["What-If Simulator"])