from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # App
    APP_NAME: str = "PulseIQ"
    APP_ENV: str = "development"
    DEBUG: bool = False
    SECRET_KEY: str = "change-me-in-production"
    ALLOWED_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:8000"]
    ENVIRONMENT: str = "development"

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://pulseiq:pulseiq@localhost:5432/pulseiq"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL_SECONDS: int = 300

    # Anomaly Detection
    ZSCORE_THRESHOLD: float = 2.5          # Std deviations to flag anomaly
    ISOLATION_CONTAMINATION: float = 0.05  # Expected anomaly fraction
    MIN_HISTORY_DAYS: int = 14             # Min days of history to build baseline
    BASELINE_WINDOW_DAYS: int = 90         # Rolling window for baseline

    # Root Cause Analysis
    MIN_CONTRIBUTION_PCT: float = 5.0      # Min % contribution to report dimension
    MAX_ROOT_CAUSES: int = 10              # Max ranked root causes per alert
    CONFIDENCE_THRESHOLD: float = 0.6     # Min confidence to include in report

    # Scheduler
    ANALYSIS_INTERVAL_MINUTES: int = 15   # How often to run anomaly detection
    INGESTION_INTERVAL_MINUTES: int = 5   # How often to pull new data

    # Alerting
    SLACK_WEBHOOK_URL: str = ""
    ALERT_EMAIL_TO: str = ""
    SMTP_HOST: str = "smtp.gmail.com"
    SMTP_PORT: int = 587
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""

    # OpenAI (optional — for narrative report generation)
    OPENAI_API_KEY: str = ""
    NARRATIVE_MODEL: str = "gpt-4o-mini"

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()