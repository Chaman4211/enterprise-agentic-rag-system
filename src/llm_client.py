"""Groq language-model client and retry handling utilities."""

import json
import logging
import os
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

from dotenv import load_dotenv
from groq import APIConnectionError, APITimeoutError, Groq, RateLimitError

logger = logging.getLogger(__name__)

DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-120b"
DEFAULT_FALLBACK_MODEL = "openai/gpt-oss-20b"
RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


class TokenBudgetExceededError(RuntimeError):
    """Raised when the provider rejects a request because its context is too large."""


class _InvalidCompletionResponse(ValueError):
    """Raised when a successful provider call returns unusable completion data."""


def is_token_budget_error(error: Exception) -> bool:
    """Identify exceptions caused by token-budget or context-size limits."""
    status_code = getattr(error, "status_code", None)
    details = f"{error} {getattr(error, 'body', '')}".lower()
    if status_code == 413:
        return True
    return status_code == 400 and any(
        marker in details
        for marker in (
            "context_length_exceeded",
            "maximum context length",
            "context window",
            "too many tokens",
            "token limit",
            "request too large",
        )
    )


def is_retryable_error(error: Exception) -> bool:
    """Identify exceptions eligible for a retry."""
    if isinstance(error, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    return getattr(error, "status_code", None) in RETRYABLE_STATUS_CODES


class GroqLLMClient:
    """Groq chat client with automatic primary-to-fallback model switching."""

    def __init__(
        self,
        api_key: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        client: Any | None = None,
        timeout: float = 30.0,
        rate_limit_retries: int = 1,
        rate_limit_max_wait: float = 10.0,
        rate_limit_default_wait: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        load_dotenv()

        self.primary_model = primary_model or os.getenv(
            "GROQ_MODEL", DEFAULT_PRIMARY_MODEL
        )
        self.fallback_model = fallback_model or os.getenv(
            "GROQ_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL
        )
        self.models = tuple(
            dict.fromkeys(
                model for model in (self.primary_model, self.fallback_model) if model
            )
        )
        self.last_model: str | None = None
        self.unavailable_models: set[str] = set()
        self.rate_limit_retries = max(0, rate_limit_retries)
        self.rate_limit_max_wait = max(0.0, rate_limit_max_wait)
        self.rate_limit_default_wait = max(0.0, rate_limit_default_wait)
        self.sleep_fn = sleep_fn

        if client is not None:
            self.client = client
        else:
            key = api_key or os.getenv("GROQ_API_KEY")
            if not key:
                raise ValueError("GROQ_API_KEY is missing.")
            self.client = Groq(api_key=key, timeout=timeout, max_retries=0)

    @staticmethod
    def _request_kwargs(model: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Apply conservative reasoning settings to GPT-OSS requests."""
        request_kwargs = dict(kwargs)
        if model.startswith("openai/gpt-oss-"):
            request_kwargs.setdefault("include_reasoning", False)
            request_kwargs.setdefault("reasoning_effort", "low")
        return request_kwargs

    @staticmethod
    def _parse_wait_seconds(value: Any) -> float | None:
        """Parse numeric seconds or provider durations such as '1.5s'."""
        if value is None:
            return None

        text = str(value).strip().lower()
        try:
            return max(0.0, float(text))
        except ValueError:
            pass

        matches = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m)", text)
        if not matches:
            return None

        factors = {"ms": 0.001, "s": 1.0, "m": 60.0}
        return sum(float(amount) * factors[unit] for amount, unit in matches)

    def _rate_limit_wait_seconds(self, error: Exception) -> float:
        """Choose a bounded wait using provider rate-limit headers."""
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {}) or {}
        normalized = {str(key).lower(): value for key, value in headers.items()}

        wait = self._parse_wait_seconds(normalized.get("retry-after"))
        if wait is None:
            reset_values = [
                self._parse_wait_seconds(normalized.get("x-ratelimit-reset-requests")),
                self._parse_wait_seconds(normalized.get("x-ratelimit-reset-tokens")),
            ]
            valid_values = [value for value in reset_values if value is not None]
            wait = max(valid_values) if valid_values else self.rate_limit_default_wait

        return min(wait, self.rate_limit_max_wait)

    @staticmethod
    def _should_retry_rate_limit(error: Exception) -> bool:
        """Respect the provider's explicit retry instruction."""
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {}) or {}
        normalized = {str(key).lower(): value for key, value in headers.items()}
        instruction = normalized.get("x-should-retry")
        return instruction is None or str(instruction).strip().lower() != "false"

    @staticmethod
    def _is_model_quota_exhausted(error: Exception) -> bool:
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {}) or {}
        normalized = {
            str(key).lower(): str(value).strip().lower()
            for key, value in headers.items()
        }
        if normalized.get("x-should-retry") == "false":
            return True
        if normalized.get("x-ratelimit-remaining-requests") == "0":
            return True
        details = f"{getattr(error, 'body', '')} {error}".lower()
        return "requests per day" in details or "(rpd)" in details

    def _wait_before_rate_limit_retry(self, error: Exception) -> None:
        wait = self._rate_limit_wait_seconds(error)
        logger.warning("Rate limited by Groq; retrying after %.2f seconds", wait)
        self.sleep_fn(wait)

    def stream(self, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[str]:
        """Stream completion text, retrying 429s before fallback."""
        last_error = None

        for index, model in enumerate(self.models):
            if model in self.unavailable_models:
                continue
            rate_limit_attempts = 0

            while True:
                emitted = False
                try:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        stream=True,
                        **self._request_kwargs(model, kwargs),
                    )
                    self.last_model = model

                    for chunk in response:
                        choices = getattr(chunk, "choices", [])
                        if not choices:
                            continue
                        delta = getattr(choices[0], "delta", None)
                        content = getattr(delta, "content", None)
                        if content:
                            emitted = True
                            yield content
                    return

                except Exception as error:
                    if emitted or not is_retryable_error(error):
                        raise

                    last_error = error
                    if getattr(
                        error, "status_code", None
                    ) == 429 and self._is_model_quota_exhausted(error):
                        self.unavailable_models.add(model)
                        logger.warning(
                            "Model %s marked unavailable after quota exhaustion", model
                        )
                    if (
                        getattr(error, "status_code", None) == 429
                        and not self._is_model_quota_exhausted(error)
                        and self._should_retry_rate_limit(error)
                        and rate_limit_attempts < self.rate_limit_retries
                    ):
                        self._wait_before_rate_limit_retry(error)
                        rate_limit_attempts += 1
                        continue

                    if index == len(self.models) - 1:
                        raise

                    logger.warning(
                        "Streaming model %s failed with %s; trying fallback %s",
                        model,
                        type(error).__name__,
                        self.models[index + 1],
                    )
                    break

        if last_error is not None:
            raise last_error
        raise RuntimeError("No Groq models are configured.")

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        """Create a completion, retrying rate limits before switching models.

        ``validate_content`` and ``validate_json`` are client-side options and
        are never forwarded to the Groq SDK.
        """
        validate_content = kwargs.pop("validate_content", False)
        validate_json = kwargs.pop("validate_json", False)
        last_error: Exception | None = None

        for index, model in enumerate(self.models):
            if model in self.unavailable_models:
                continue
            rate_limit_attempts = 0

            while True:
                try:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        **self._request_kwargs(model, kwargs),
                    )

                    if validate_content or validate_json:
                        try:
                            content = response.choices[0].message.content
                        except (AttributeError, IndexError, TypeError) as error:
                            raise _InvalidCompletionResponse(
                                "LLM returned an invalid completion response."
                            ) from error

                        if not isinstance(content, str) or not content.strip():
                            raise _InvalidCompletionResponse(
                                "LLM returned an empty completion."
                            )

                        if validate_json:
                            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
                            if match is None:
                                raise _InvalidCompletionResponse(
                                    "LLM response did not contain a JSON object."
                                )
                            try:
                                parsed = json.loads(match.group(0))
                            except json.JSONDecodeError as error:
                                raise _InvalidCompletionResponse(
                                    "LLM response contained malformed JSON."
                                ) from error
                            if not isinstance(parsed, dict):
                                raise _InvalidCompletionResponse(
                                    "LLM response must be a JSON object."
                                )

                    self.last_model = model
                    if index:
                        logger.warning("LLM fallback succeeded using %s", model)
                    return response

                except Exception as error:
                    if is_token_budget_error(error):
                        raise TokenBudgetExceededError(
                            "The LLM request exceeded the model context budget. "
                            "Reduce conversation or tool-result context and retry."
                        ) from error

                    last_error = error
                    invalid_response = isinstance(error, _InvalidCompletionResponse)
                    if getattr(
                        error, "status_code", None
                    ) == 429 and self._is_model_quota_exhausted(error):
                        self.unavailable_models.add(model)
                        logger.warning(
                            "Model %s marked unavailable after quota exhaustion", model
                        )

                    if not is_retryable_error(error) and not invalid_response:
                        raise

                    if (
                        getattr(error, "status_code", None) == 429
                        and not self._is_model_quota_exhausted(error)
                        and self._should_retry_rate_limit(error)
                        and rate_limit_attempts < self.rate_limit_retries
                    ):
                        self._wait_before_rate_limit_retry(error)
                        rate_limit_attempts += 1
                        continue

                    if index == len(self.models) - 1:
                        raise

                    logger.warning(
                        "Model %s failed with %s; trying fallback model %s",
                        model,
                        type(error).__name__,
                        self.models[index + 1],
                    )
                    break

        if last_error is not None:
            raise last_error
        raise RuntimeError("No Groq models are configured.")
