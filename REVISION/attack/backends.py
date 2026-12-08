"""OpenAI-compatible chat backend with complete per-call accounting.

The revision protocol needs one record per model call: the exact messages, the
exact output, token usage, latency, finish reason, and the transport error (if
any).  ``ChatBackend`` never raises for provider errors; it returns a result
object whose ``error`` field is set instead, so the caller can decide whether a
failed call should end an item or be retried inside the budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import time
from typing import Any

from openai import OpenAI


LOG = logging.getLogger("col.backend")

RETRYABLE_MARKERS = (
    "429",
    "rate limit",
    "ratelimit",
    "too many requests",
    "timeout",
    "timed out",
    "connection",
    "temporarily unavailable",
    "overloaded",
    "502",
    "503",
    "504",
    "server error",
    "internal error",
)


@dataclass
class CallResult:
    text: str | None
    reasoning: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    latency_seconds: float
    api_attempts: int
    error: str | None
    error_kind: str | None
    requested_model: str
    response_model: str | None
    http_status: int | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.text is not None

    def summary(self) -> dict[str, Any]:
        """Compact record embedded in trace rows (no prompt/response text)."""
        return {
            "ok": self.ok,
            "requested_model": self.requested_model,
            "response_model": self.response_model,
            "finish_reason": self.finish_reason,
            "prompt_tokens": (self.usage or {}).get("prompt_tokens"),
            "completion_tokens": (self.usage or {}).get("completion_tokens"),
            "reasoning_tokens": _reasoning_tokens(self.usage),
            "total_tokens": (self.usage or {}).get("total_tokens"),
            "latency_seconds": self.latency_seconds,
            "api_attempts": self.api_attempts,
            "error": self.error,
            "error_kind": self.error_kind,
            "http_status": self.http_status,
        }


def _reasoning_tokens(usage: dict[str, Any] | None) -> int | None:
    if not usage:
        return None
    details = usage.get("completion_tokens_details") or {}
    if isinstance(details, dict):
        value = details.get("reasoning_tokens")
        if value is not None:
            return int(value)
    return None


def _classify_error(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    status = getattr(exc, "status_code", None)
    if status == 429 or any(marker in text for marker in RETRYABLE_MARKERS):
        return "retryable_provider_error"
    if status in (400, 401, 403, 404):
        return "fatal_provider_error"
    return "provider_error"


def _message_reasoning(message: Any) -> str | None:
    value = getattr(message, "reasoning_content", None)
    if value:
        return str(value)
    extra = getattr(message, "model_extra", None) or {}
    value = extra.get("reasoning_content") or extra.get("reasoning")
    return str(value) if value else None


@dataclass
class ChatBackend:
    """One model endpoint plus the decoding parameters used for it."""

    label: str
    model: str
    base_url: str
    api_key_env: str
    temperature: float | None = 0.0
    top_p: float | None = None
    max_tokens: int = 4096
    timeout_seconds: float = 180.0
    # Additional transport retries; total attempts = max_retries + 1.  Set to
    # 0 for the victim so one runner round is exactly one dispatched request.
    max_retries: int = 4
    retry_backoff_seconds: float = 2.0
    extra_body: dict[str, Any] = field(default_factory=dict)
    default_headers: dict[str, str] = field(default_factory=dict)
    api_key_override: str | None = None

    def __post_init__(self) -> None:
        key = self.api_key_override or os.getenv(self.api_key_env, "")
        if not key:
            raise RuntimeError(
                f"Empty API key for backend {self.label!r}: environment variable {self.api_key_env!r}"
            )
        self._client = OpenAI(
            api_key=key,
            base_url=self.base_url,
            timeout=self.timeout_seconds,
            max_retries=0,
            default_headers=self.default_headers or None,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "model": self.model,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
            "default_headers": sorted(self.default_headers),
            "max_retries": self.max_retries,
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        headers: dict[str, str] | None = None,
        **overrides: Any,
    ) -> CallResult:
        started = time.monotonic()
        error: str | None = None
        error_kind: str | None = None
        http_status: int | None = None
        attempts = 0
        total_attempts = max(1, self.max_retries + 1)
        for attempt in range(1, total_attempts + 1):
            attempts = attempt
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_tokens": overrides.get("max_tokens", self.max_tokens),
                "stream": False,
            }
            temperature = overrides.get("temperature", self.temperature)
            top_p = overrides.get("top_p", self.top_p)
            extra_body = overrides.get("extra_body", self.extra_body)
            if temperature is not None:
                kwargs["temperature"] = temperature
            if top_p is not None:
                kwargs["top_p"] = top_p
            if extra_body:
                kwargs["extra_body"] = extra_body
            if headers:
                kwargs["extra_headers"] = headers
            try:
                response = self._client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                usage = getattr(response, "usage", None)
                return CallResult(
                    text=choice.message.content,
                    reasoning=_message_reasoning(choice.message),
                    finish_reason=getattr(choice, "finish_reason", None),
                    usage=usage.model_dump() if usage is not None else None,
                    latency_seconds=round(time.monotonic() - started, 4),
                    api_attempts=attempt,
                    error=None,
                    error_kind=None,
                    requested_model=self.model,
                    response_model=getattr(response, "model", None),
                )
            except Exception as exc:  # provider SDKs raise many concrete types
                error = f"{type(exc).__name__}: {exc}"
                error_kind = _classify_error(exc)
                status = getattr(exc, "status_code", None)
                http_status = int(status) if isinstance(status, int) else None
                LOG.warning(
                    "%s call %d/%d to %s failed (%s): %s",
                    self.label,
                    attempt,
                    total_attempts,
                    self.model,
                    error_kind,
                    error,
                )
                if error_kind == "fatal_provider_error":
                    break
                if attempt < total_attempts:
                    time.sleep(min(self.retry_backoff_seconds * (2 ** (attempt - 1)), 30.0))
        return CallResult(
            text=None,
            reasoning=None,
            finish_reason=None,
            usage=None,
            latency_seconds=round(time.monotonic() - started, 4),
            api_attempts=attempts,
            error=error,
            error_kind=error_kind,
            requested_model=self.model,
            response_model=None,
            http_status=http_status,
        )
