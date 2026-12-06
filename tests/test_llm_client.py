from types import SimpleNamespace

import pytest

from src.llm_client import GroqLLMClient, TokenBudgetExceededError


class MockAPIError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"Mock API error: {status_code}")
        self.status_code = status_code


class MockCompletions:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.models = []

    def create(self, **kwargs):
        self.models.append(kwargs["model"])
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_client(outcomes):
    completions = MockCompletions(outcomes)
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    llm = GroqLLMClient(
        client=fake_client,
        primary_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
    )
    return llm, completions


def test_primary_model_success_does_not_call_fallback():
    expected = object()
    llm, completions = make_client([expected])

    result = llm.complete([{"role": "user", "content": "Hello"}])

    assert result is expected
    assert completions.models == ["openai/gpt-oss-120b"]
    assert llm.last_model == "openai/gpt-oss-120b"


def test_rate_limit_uses_fallback_model():
    expected = object()
    llm, completions = make_client([MockAPIError(429), expected])

    result = llm.complete([{"role": "user", "content": "Hello"}])

    assert result is expected
    assert completions.models == [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]
    assert llm.last_model == "openai/gpt-oss-20b"


def test_temporary_server_error_uses_fallback():
    expected = object()
    llm, completions = make_client([MockAPIError(503), expected])

    assert llm.complete([{"role": "user", "content": "Hello"}]) is expected
    assert len(completions.models) == 2


def test_invalid_request_does_not_use_fallback():
    llm, completions = make_client([MockAPIError(400)])

    with pytest.raises(MockAPIError):
        llm.complete([{"role": "user", "content": "Hello"}])

    assert completions.models == ["openai/gpt-oss-120b"]


def test_both_models_failing_raises_final_error():
    llm, completions = make_client([
        MockAPIError(429),
        MockAPIError(503),
    ])

    with pytest.raises(MockAPIError) as error:
        llm.complete([{"role": "user", "content": "Hello"}])

    assert error.value.status_code == 503
    assert len(completions.models) == 2


def test_duplicate_model_is_not_called_twice():
    expected = object()
    llm, completions = make_client([expected])
    llm.fallback_model = llm.primary_model
    llm.models = (llm.primary_model, llm.fallback_model)

    assert llm.complete([{"role": "user", "content": "Hello"}]) is expected
    assert completions.models == ["openai/gpt-oss-120b"]



def test_request_timeout_uses_fallback_model():
    expected = object()
    llm, completions = make_client([MockAPIError(408), expected])

    assert llm.complete([{"role": "user", "content": "Hello"}]) is expected
    assert completions.models == [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]


def test_context_length_error_is_reported_for_agent_recovery():
    llm, completions = make_client([
        MockAPIError(400)  # The message below simulates the provider response.
    ])
    error = MockAPIError(400)
    error.args = ("context_length_exceeded: maximum context length reached",)
    llm, completions = make_client([error])

    with pytest.raises(TokenBudgetExceededError, match="context budget"):
        llm.complete([{"role": "user", "content": "Hello"}])

    assert completions.models == ["openai/gpt-oss-120b"]
