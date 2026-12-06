import logging
import os
from typing import Any

from dotenv import load_dotenv
from groq import APIConnectionError, APITimeoutError, Groq, RateLimitError

logger = logging.getLogger(__name__)

DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-120b"
DEFAULT_FALLBACK_MODEL = "openai/gpt-oss-20b"
RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


class TokenBudgetExceededError(RuntimeError):
    """Raised when the provider rejects a request because its context is too large."""


def is_token_budget_error(error: Exception) -> bool:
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
    ) -> None:
        load_dotenv()

        self.primary_model = primary_model or os.getenv(
            "GROQ_MODEL", DEFAULT_PRIMARY_MODEL
        )
        self.fallback_model = fallback_model or os.getenv(
            "GROQ_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL
        )
        self.models = tuple(dict.fromkeys(
            model for model in (self.primary_model, self.fallback_model) if model
        ))
        self.last_model: str | None = None

        if client is not None:
            self.client = client
        else:
            key = api_key or os.getenv("GROQ_API_KEY")
            if not key:
                raise ValueError("GROQ_API_KEY is missing.")
            self.client = Groq(api_key=key, timeout=timeout, max_retries=0)

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        """Create a completion, trying the fallback after retryable failures."""
        last_error: Exception | None = None

        for index, model in enumerate(self.models):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    **kwargs,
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
                has_fallback = index < len(self.models) - 1

                if not has_fallback or not is_retryable_error(error):
                    raise

                logger.warning(
                    "Model %s failed with %s; trying fallback model %s",
                    model,
                    type(error).__name__,
                    self.models[index + 1],
                )

        if last_error is not None:
            raise last_error
        raise RuntimeError("No Groq models are configured.")
