"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Telecom Churn Prediction Service"
    app_version: str = "1.0.0"
    environment: str = "production"
    model_dir: Path = Path("models/production")
    churn_threshold: float = 0.50
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_prefix="CHURN_", case_sensitive=False)


settings = Settings()

