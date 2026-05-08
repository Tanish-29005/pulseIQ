import uuid
from datetime import datetime
from enum import Enum as PyEnum
from typing import Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey,
    Integer, JSON, String, Text, Enum, UniqueConstraint, Index
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.db.session import Base


def gen_uuid():
    return str(uuid.uuid4())


# ─────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────

class DataSourceType(str, PyEnum):
    CSV = "csv"
    EXCEL = "excel"
    POSTGRES = "postgres"
    MYSQL = "mysql"
    REST_API = "rest_api"
    BIGQUERY = "bigquery"
    S3 = "s3"


class AnomalyDirection(str, PyEnum):
    UP = "up"
    DOWN = "down"


class AlertStatus(str, PyEnum):
    OPEN = "open"
    INVESTIGATING = "investigating"
    RESOLVED = "resolved"
    DISMISSED = "dismissed"


class AlertSeverity(str, PyEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# ─────────────────────────────────────────────
# Data Sources
# ─────────────────────────────────────────────

class DataSource(Base):
    """Configured data connections."""
    __tablename__ = "data_sources"

    id = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    name = Column(String(255), nullable=False, unique=True)
    source_type = Column(Enum(DataSourceType), nullable=False)
    connection_config = Column(JSON, nullable=False)  # encrypted in prod
    schema_mapping = Column(JSON, nullable=True)       # column → dimension mapping
    is_active = Column(Boolean, default=True)
    last_ingested_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    kpis = relationship("KPI", back_populates="data_source")
    ingestion_logs = relationship("IngestionLog", back_populates="data_source")


# ─────────────────────────────────────────────
# KPIs
# ─────────────────────────────────────────────

class KPI(Base):
    """Tracked business metrics."""
    __tablename__ = "kpis"

    id = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    data_source_id = Column(UUID(as_uuid=False), ForeignKey("data_sources.id"), nullable=False)
    name = Column(String(255), nullable=False)          # e.g. "daily_revenue"
    display_name = Column(String(255), nullable=False)  # e.g. "Daily Revenue"
    unit = Column(String(50), nullable=True)            # e.g. "INR", "%", "count"
    aggregation = Column(String(50), default="sum")     # sum / avg / count / p95
    dimensions = Column(JSON, nullable=False, default=list)  # ["geography","device","payment_method"]
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    data_source = relationship("DataSource", back_populates="kpis")
    baselines = relationship("KPIBaseline", back_populates="kpi")
    anomalies = relationship("Anomaly", back_populates="kpi")


class KPIDataPoint(Base):
    """Raw time-series data points for each KPI."""
    __tablename__ = "kpi_data_points"

    id = Column(Integer, primary_key=True, autoincrement=True)
    kpi_id = Column(UUID(as_uuid=False), ForeignKey("kpis.id"), nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    value = Column(Float, nullable=False)
    dimensions = Column(JSON, nullable=True)  # {"geography": "Mumbai", "device": "Android"}
    raw_metadata = Column(JSON, nullable=True)

    __table_args__ = (
        Index("idx_kpi_data_kpi_ts", "kpi_id", "timestamp"),
    )


class KPIBaseline(Base):
    """Statistical baseline for a KPI (rolling window)."""
    __tablename__ = "kpi_baselines"

    id = Column(Integer, primary_key=True, autoincrement=True)
    kpi_id = Column(UUID(as_uuid=False), ForeignKey("kpis.id"), nullable=False)
    window_start = Column(DateTime(timezone=True), nullable=False)
    window_end = Column(DateTime(timezone=True), nullable=False)
    mean = Column(Float, nullable=False)
    std_dev = Column(Float, nullable=False)
    median = Column(Float, nullable=False)
    p25 = Column(Float, nullable=False)
    p75 = Column(Float, nullable=False)
    p95 = Column(Float, nullable=False)
    sample_count = Column(Integer, nullable=False)
    computed_at = Column(DateTime(timezone=True), server_default=func.now())

    kpi = relationship("KPI", back_populates="baselines")

    __table_args__ = (
        UniqueConstraint("kpi_id", "window_end", name="uq_baseline_kpi_window"),
    )


# ─────────────────────────────────────────────
# Anomalies & Root Cause
# ─────────────────────────────────────────────

class Anomaly(Base):
    """Detected KPI anomaly event."""
    __tablename__ = "anomalies"

    id = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    kpi_id = Column(UUID(as_uuid=False), ForeignKey("kpis.id"), nullable=False)
    detected_at = Column(DateTime(timezone=True), server_default=func.now())
    period_start = Column(DateTime(timezone=True), nullable=False)
    period_end = Column(DateTime(timezone=True), nullable=False)

    # Deviation metrics
    observed_value = Column(Float, nullable=False)
    expected_value = Column(Float, nullable=False)
    deviation_pct = Column(Float, nullable=False)      # % change from baseline
    z_score = Column(Float, nullable=False)
    direction = Column(Enum(AnomalyDirection), nullable=False)

    # Detection metadata
    detection_method = Column(String(100), nullable=False)  # zscore / isolation_forest / prophet
    anomaly_score = Column(Float, nullable=False)           # 0–1
    is_confirmed = Column(Boolean, default=True)

    kpi = relationship("KPI", back_populates="anomalies")
    root_causes = relationship("RootCause", back_populates="anomaly", order_by="RootCause.rank")
    alerts = relationship("Alert", back_populates="anomaly")

    __table_args__ = (
        Index("idx_anomaly_kpi_detected", "kpi_id", "detected_at"),
    )


class RootCause(Base):
    """Ranked root cause dimensions for an anomaly."""
    __tablename__ = "root_causes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    anomaly_id = Column(UUID(as_uuid=False), ForeignKey("anomalies.id"), nullable=False)
    rank = Column(Integer, nullable=False)

    dimension = Column(String(100), nullable=False)     # e.g. "payment_method"
    dimension_value = Column(String(255), nullable=False)  # e.g. "UPI"
    segment_combination = Column(JSON, nullable=True)   # multi-dim: {"device":"Android","geo":"Mumbai"}

    # Impact metrics
    contribution_pct = Column(Float, nullable=False)    # % of total deviation explained
    confidence_score = Column(Float, nullable=False)    # 0–1
    affected_value = Column(Float, nullable=False)      # absolute deviation this segment caused
    segment_size_pct = Column(Float, nullable=False)    # what % of overall data this segment is

    # Comparison
    segment_observed = Column(Float, nullable=False)
    segment_expected = Column(Float, nullable=False)
    segment_deviation_pct = Column(Float, nullable=False)

    anomaly = relationship("Anomaly", back_populates="root_causes")


# ─────────────────────────────────────────────
# Alerts
# ─────────────────────────────────────────────

class Alert(Base):
    """Alert generated from a confirmed anomaly."""
    __tablename__ = "alerts"

    id = Column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    anomaly_id = Column(UUID(as_uuid=False), ForeignKey("anomalies.id"), nullable=False)
    severity = Column(Enum(AlertSeverity), nullable=False)
    status = Column(Enum(AlertStatus), default=AlertStatus.OPEN)

    title = Column(String(500), nullable=False)
    summary = Column(Text, nullable=True)          # AI-generated narrative
    estimated_impact = Column(Float, nullable=True)  # estimated revenue/count impact
    impact_unit = Column(String(50), nullable=True)

    notified_channels = Column(JSON, default=list)  # ["slack", "email"]
    acknowledged_by = Column(String(255), nullable=True)
    acknowledged_at = Column(DateTime(timezone=True), nullable=True)
    resolved_at = Column(DateTime(timezone=True), nullable=True)
    resolution_note = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    anomaly = relationship("Anomaly", back_populates="alerts")


# ─────────────────────────────────────────────
# Ingestion Logs
# ─────────────────────────────────────────────

class IngestionLog(Base):
    """Audit log for every ingestion run."""
    __tablename__ = "ingestion_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    data_source_id = Column(UUID(as_uuid=False), ForeignKey("data_sources.id"), nullable=False)
    started_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)
    rows_ingested = Column(Integer, default=0)
    rows_rejected = Column(Integer, default=0)
    status = Column(String(50), default="running")  # running / success / failed
    error_message = Column(Text, nullable=True)

    data_source = relationship("DataSource", back_populates="ingestion_logs")