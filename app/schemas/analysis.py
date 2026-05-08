from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field


class RootCauseResponse(BaseModel):
    rank: int
    dimension: str
    dimension_value: str
    segment_combination: dict
    contribution_pct: float
    confidence_score: float
    affected_value: float
    segment_size_pct: float
    segment_observed: float
    segment_expected: float
    segment_deviation_pct: float
    is_multi_dimensional: bool
    explanation: str

    class Config:
        from_attributes = True


class AnomalyResponse(BaseModel):
    id: str
    kpi_id: str
    detected_at: datetime
    period_start: datetime
    period_end: datetime
    observed_value: float
    expected_value: float
    deviation_pct: float
    z_score: float
    direction: str
    detection_method: str
    anomaly_score: float
    is_confirmed: bool

    class Config:
        from_attributes = True


class AnomalyListResponse(BaseModel):
    total: int
    anomalies: List[AnomalyResponse]


class ManualAnalysisRequest(BaseModel):
    kpi_id: str = Field(..., description="UUID of the KPI to analyse")


class DriftCheckRequest(BaseModel):
    kpi_id: str
    recent_window_days: int = Field(default=7, ge=1, le=30)
    historical_window_days: int = Field(default=60, ge=14, le=365)


class DriftCheckResponse(BaseModel):
    kpi_id: str
    drift_detected: bool
    p_value: float
    mean_shift: float
    relative_shift_pct: float
    recommendation: str
    recent_window_days: int
    historical_window_days: int