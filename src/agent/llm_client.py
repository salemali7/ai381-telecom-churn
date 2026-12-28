"""Async Ollama /api/chat client with token accounting and OpenTelemetry tracing."""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from opentelemetry import trace

from agent.telemetry import AGENT_LLM_TOKENS


class LLMClientError(Exception):
    """Raised when the Ollama LLM server cannot complete a generation request."""


@dataclass(frozen=True)
class LLMResult:
    """Generated text plus exact token usage returned by Ollama."""

    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class OllamaClient:
    """Minimal HTTP client for Ollama's /api/chat endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        max_output_tokens: int = 256,
        temperature: float = 0.2,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    async def chat(self, system_prompt: str, user_prompt: str) -> LLMResult:
        """Send a non-streaming chat completion request to Ollama and record telemetry."""
        tracer = trace.get_tracer("telecom-retention-agent")
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "num_predict": self.max_output_tokens,
                "temperature": self.temperature,
            },
        }

        with tracer.start_as_current_span("llm.ollama.chat") as span:
            span.set_attribute("gen_ai.system", "ollama")
            span.set_attribute("gen_ai.request.model", self.model)
            span.set_attribute("gen_ai.request.max_tokens", self.max_output_tokens)
            span.set_attribute("gen_ai.request.temperature", self.temperature)

            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout_seconds,
                    transport=self._transport,
                ) as client:
                    response = await client.post(url, json=payload)
                    response.raise_for_status()
                    data = response.json()
            except (httpx.HTTPError, ValueError) as exc:
                span.set_attribute("error", True)
                raise LLMClientError(f"Ollama generation failed: {exc}") from exc

            content = str(data.get("message", {}).get("content", "")).strip()
            prompt_tokens = int(data.get("prompt_eval_count") or max(1, len(user_prompt) // 4))
            completion_tokens = int(data.get("eval_count") or max(1, len(content) // 4))
            used_model = str(data.get("model") or self.model)

            AGENT_LLM_TOKENS.labels(type="prompt", model=used_model).inc(prompt_tokens)
            AGENT_LLM_TOKENS.labels(type="completion", model=used_model).inc(completion_tokens)
            span.set_attribute("gen_ai.usage.input_tokens", prompt_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", completion_tokens)
            span.set_attribute("gen_ai.response.model", used_model)

            return LLMResult(
                content=content,
                model=used_model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

    async def is_ready(self) -> bool:
        """Check whether Ollama's /api/tags endpoint responds with HTTP 200."""
        url = f"{self.base_url}/api/tags"
        try:
            async with httpx.AsyncClient(
                timeout=3.0,
                transport=self._transport,
            ) as client:
                response = await client.get(url)
                return response.status_code == 200
        except httpx.HTTPError:
            return False
