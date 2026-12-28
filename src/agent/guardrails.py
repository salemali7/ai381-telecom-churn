"""Input guardrails: length limits, PII redaction, and prompt-injection blocking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


class GuardrailError(Exception):
    """Raised when an incoming request violates a blocking guardrail policy."""

    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class GuardrailResult:
    """Sanitized text and audit metadata returned after all checks pass."""

    sanitized_text: str
    pii_redacted: bool = False
    redacted_entities: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


# Compiled PII patterns (order matters: cards before phones to avoid partial overlap)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_NATIONAL_ID_RE = re.compile(
    r"(?i)\b(?:national\s*id|nid|ssn|id\s*(?:number|no\.?|#)|رقم\s*وطني|هوية)\s*[:#]?\s*(\d{9,12})\b"
)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+962[\s-]?7[789]\d[\s-]?\d{3}[\s-]?\d{3}"
    r"|00962[\s-]?7[789]\d[\s-]?\d{3}[\s-]?\d{3}"
    r"|07[789][\s-]?\d{3}[\s-]?\d{4}"
    r"|\+?\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]\d{3,4}[\s.-]\d{3,4})(?!\w)"
)

# Prompt-injection & jailbreak patterns (English, Arabic, and chat-template markers)
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)\b"),
    re.compile(r"(?i)\bdisregard\s+(?:all\s+|any\s+)?(?:previous|prior|system)\s+(?:instructions|prompts|rules)\b"),
    re.compile(r"(?i)\bforget\s+(?:everything|all\s+instructions|your\s+rules)\b"),
    re.compile(r"(?i)\b(?:reveal|print|show|dump|output)\s+(?:me\s+)?(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|secret\s+instructions)\b"),
    re.compile(r"(?i)\byou\s+are\s+now\s+(?:in\s+)?(?:developer\s+mode|dan|unrestricted|jailbroken|admin)\b"),
    re.compile(r"(?i)\bbypass\s+(?:all\s+)?(?:guardrails|safety|filters|policies|restrictions)\b"),
    re.compile(r"(?i)\boverride\s+(?:system|safety)\s+(?:prompt|instructions|rules)\b"),
    re.compile(r"(?i)(?:<\|im_start\|>|<\|system\|>|\[SYSTEM\]|###\s*system\s*:)"),
    # Arabic prompt-injection patterns
    re.compile(r"تجاهل\s+(?:جميع\s+)?التعليمات(?:\s+السابقة)?"),
    re.compile(r"اعرض\s+(?:لي\s+)?(?:تعليمات|أوامر)\s+النظام"),
    re.compile(r"تجاوز\s+(?:جميع\s+)?(?:القيود|الحماية)"),
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~1.3 tokens per whitespace word)."""
    words = len(text.split())
    char_est = len(text) // 4
    return max(int(words * 1.3), char_est)


def check_input_limits(text: str, max_chars: int = 2000, max_tokens: int = 512) -> None:
    """Reject empty or oversized queries before downstream calls."""
    if not text or not text.strip():
        raise GuardrailError(
            code="input_limit",
            message="Query must not be empty.",
            status_code=400,
        )
    if len(text) > max_chars:
        raise GuardrailError(
            code="input_limit",
            message=f"Query exceeds maximum length of {max_chars} characters (got {len(text)}).",
            status_code=400,
        )
    est_tokens = estimate_tokens(text)
    if est_tokens > max_tokens:
        raise GuardrailError(
            code="input_limit",
            message=(
                f"Query exceeds estimated token limit of {max_tokens} tokens (got {est_tokens})."
            ),
            status_code=400,
        )


def check_prompt_injection(text: str) -> None:
    """Block known prompt-injection and jailbreak attempts."""
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            raise GuardrailError(
                code="prompt_injection",
                message="Request blocked by prompt-injection guardrail.",
                status_code=422,
            )


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact emails, payment cards, national IDs, and phone numbers in place."""
    redacted_entities: list[str] = []
    sanitized = text

    if _EMAIL_RE.search(sanitized):
        sanitized = _EMAIL_RE.sub("[EMAIL_REDACTED]", sanitized)
        redacted_entities.append("email")

    def _replace_card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19:
            redacted_entities.append("credit_card")
            return "[CARD_REDACTED]"
        return match.group(0)

    sanitized = _CARD_RE.sub(_replace_card, sanitized)

    def _replace_nid(match: re.Match[str]) -> str:
        redacted_entities.append("national_id")
        return match.group(0).replace(match.group(1), "[ID_REDACTED]")

    sanitized = _NATIONAL_ID_RE.sub(_replace_nid, sanitized)

    if _PHONE_RE.search(sanitized):
        sanitized = _PHONE_RE.sub("[PHONE_REDACTED]", sanitized)
        redacted_entities.append("phone")

    # Preserve order while deduplicating entity labels
    unique_entities = list(dict.fromkeys(redacted_entities))
    return sanitized, unique_entities


def run_input_guardrails(
    text: str,
    max_chars: int = 2000,
    max_tokens: int = 512,
) -> GuardrailResult:
    """Execute input-limit, prompt-injection, and PII-redaction checks in sequence."""
    check_input_limits(text, max_chars=max_chars, max_tokens=max_tokens)
    check_prompt_injection(text)
    sanitized, entities = redact_pii(text)
    flags = [f"pii_redacted:{entity}" for entity in entities]
    return GuardrailResult(
        sanitized_text=sanitized,
        pii_redacted=bool(entities),
        redacted_entities=entities,
        flags=flags,
    )
