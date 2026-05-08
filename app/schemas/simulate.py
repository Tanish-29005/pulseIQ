from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ScenarioInput(BaseModel):
    segment_combination: Dict[str, str] = Field(
        ..., example={"device": "Android", "geography": "Mumbai"}
    )
    fix_type: str = Field(
        default="restore_to_baseline",
        description="restore_to_baseline | improve_by_pct | custom_value"
    )
    improvement_pct: Optional[float] = None
    custom_value: Optional[float] = None


class SimulateRequest(BaseModel):
    scenarios: Optional[List[ScenarioInput]] = Field(
        default=None,
        description="Leave empty to auto-simulate all detected root causes"
    )


class ScenarioResult(BaseModel):
    segment_combination: Dict[str, str]
    fix_type: str
    projected_recovery: float
    projected_recovery_pct: float
    confidence: float
    gap_to_close: float
    sensitivity_pessimistic: float
    sensitivity_expected: float
    sensitivity_optimistic: float
    assumptions: List[str]


class SimulateResponse(BaseModel):
    anomaly_id: str
    kpi_name: str
    total_deviation: float
    scenarios: List[ScenarioResult]
    total_potential_recovery: float
    total_recovery_pct: float
    scenario_count: int