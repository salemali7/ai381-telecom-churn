"""Runtime configuration for the Telecom Retention Agent service."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    """Configuration loaded from AGENT_* environment variables."""

    app_name: str = "Telecom Retention Agent"
    app_version: str = "2.0.0"
    environment: str = "production"
    log_level: str = "INFO"

    # External service URLs
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    churn_api_url: str = "http://localhost:8000"
    request_timeout_seconds: float = 30.0

    # Local RAG settings
    playbooks_dir: Path = Path("data/playbooks")
    rag_top_k: int = 2

    # Guardrail limits
    max_input_chars: int = 2000
    max_input_tokens: int = 512

    # LLM generation controls
    max_output_tokens: int = 256
    temperature: float = 0.2

    # FinOps optimization hook (Student 2 before/after experiment):
    # When True, only medium/high-risk churn predictions invoke the LLM.
    high_risk_only_llm: bool = False

    # OpenTelemetry export endpoint (optional; e.g., http://tempo:4318/v1/traces)
    otel_exporter_endpoint: str | None = None
    otel_service_name: str = "telecom-retention-agent"

    model_config = SettingsConfigDict(env_prefix="AGENT_", case_sensitive=False)


agent_settings = AgentSettings()
