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
        self.requests = []

    def create(self, **kwargs):
        self.models.append(kwargs["model"])
        self.requests.append(dict(kwargs))
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_client(outcomes, sleep_fn=lambda seconds: None):
    completions = MockCompletions(outcomes)
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    llm = GroqLLMClient(
        client=fake_client,
        primary_model="qwen/qwen3.8-27b",
        fallback_model="openai/gpt-oss-20b",
        sleep_fn=sleep_fn,
    )
    return llm, completions


def test_primary_model_success_does_not_call_fallback():
    expected = object()
    llm, completions = make_client([expected])

    result = llm.complete([{"role": "user", "content": "Hello"}])

    assert result is expected
    assert completions.models == ["qwen/qwen3.8-27b"]
    assert llm.last_model == "qwen/qwen3.8-27b"


def test_rate_limit_uses_fallback_model():
    expected = object()
    llm, completions = make_client(
        [
            MockAPIError(429),
            MockAPIError(429),
            expected,
        ]
    )

    result = llm.complete([{"role": "user", "content": "Hello"}])

    assert result is expected
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "qwen/qwen3.8-27b",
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

    assert completions.models == ["qwen/qwen3.8-27b"]


def test_both_models_failing_raises_final_error():
    llm, completions = make_client(
        [
            MockAPIError(429),
            MockAPIError(429),
            MockAPIError(503),
        ]
    )

    with pytest.raises(MockAPIError) as error:
        llm.complete([{"role": "user", "content": "Hello"}])

    assert error.value.status_code == 503
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]


def test_duplicate_model_is_not_called_twice():
    expected = object()
    llm, completions = make_client([expected])
    llm.fallback_model = llm.primary_model
    llm.models = (llm.primary_model, llm.fallback_model)

    assert llm.complete([{"role": "user", "content": "Hello"}]) is expected
    assert completions.models == ["qwen/qwen3.8-27b"]


def test_request_timeout_uses_fallback_model():
    expected = object()
    llm, completions = make_client([MockAPIError(408), expected])

    assert llm.complete([{"role": "user", "content": "Hello"}]) is expected
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]


def test_context_length_error_is_reported_for_agent_recovery():
    error = MockAPIError(400)
    error.args = ("context_length_exceeded: maximum context length reached",)
    llm, completions = make_client([error])

    with pytest.raises(TokenBudgetExceededError, match="context budget"):
        llm.complete([{"role": "user", "content": "Hello"}])

    assert completions.models == ["qwen/qwen3.8-27b"]


def completion(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def test_empty_completion_uses_fallback_when_content_validation_enabled():
    llm, completions = make_client(
        [
            completion("   "),
            completion("Valid answer."),
        ]
    )

    result = llm.complete(
        [{"role": "user", "content": "Hello"}],
        validate_content=True,
    )

    assert result.choices[0].message.content == "Valid answer."
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]
    assert llm.last_model == "openai/gpt-oss-20b"


def test_malformed_json_uses_fallback_when_json_validation_enabled():
    llm, completions = make_client(
        [
            completion("not json"),
            completion('{"relevant": true, "reason": "Relevant."}'),
        ]
    )

    result = llm.complete(
        [{"role": "user", "content": "Grade this passage"}],
        validate_content=True,
        validate_json=True,
    )

    assert result.choices[0].message.content.startswith("{")
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]


def test_validation_options_are_not_forwarded_to_groq_sdk():
    expected = completion("Valid answer.")
    llm, completions = make_client([expected])

    assert (
        llm.complete(
            [{"role": "user", "content": "Hello"}],
            validate_content=True,
        )
        is expected
    )
    assert completions.models == ["qwen/qwen3.8-27b"]


def test_gpt_oss_completion_disables_reasoning_output():
    llm, completions = make_client([completion("Valid answer.")])
    llm.models = ("openai/gpt-oss-20b",)

    llm.complete([{"role": "user", "content": "Hello"}])

    request = completions.requests[0]
    assert request["include_reasoning"] is False
    assert request["reasoning_effort"] == "low"


def test_non_gpt_oss_completion_does_not_receive_gpt_oss_settings():
    llm, completions = make_client([completion("Valid answer.")])
    llm.models = ("llama-3.3-70b-versatile",)

    llm.complete([{"role": "user", "content": "Hello"}])

    request = completions.requests[0]
    assert "include_reasoning" not in request
    assert "reasoning_effort" not in request


def test_gpt_oss_streaming_disables_reasoning_output():
    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Streamed answer."))]
        )
    ]
    llm, completions = make_client([iter(chunks)])
    llm.models = ("openai/gpt-oss-20b",)

    result = list(llm.stream([{"role": "user", "content": "Hello"}]))

    assert result == ["Streamed answer."]
    request = completions.requests[0]
    assert request["include_reasoning"] is False
    assert request["reasoning_effort"] == "low"


def test_rate_limit_wait_uses_retry_after_header():
    waits = []
    llm, completions = make_client(
        [MockAPIError(429), completion("Recovered.")],
        sleep_fn=waits.append,
    )
    error = MockAPIError(429)
    error.response = SimpleNamespace(headers={"Retry-After": "3.5"})
    llm, completions = make_client(
        [error, completion("Recovered.")],
        sleep_fn=waits.append,
    )

    result = llm.complete([{"role": "user", "content": "Hello"}])

    assert result.choices[0].message.content == "Recovered."
    assert waits == [3.5]
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "qwen/qwen3.8-27b",
    ]


def test_rate_limit_wait_is_capped():
    waits = []
    error = MockAPIError(429)
    error.response = SimpleNamespace(headers={"retry-after": "60"})
    llm, _ = make_client(
        [error, completion("Recovered.")],
        sleep_fn=waits.append,
    )
    llm.rate_limit_max_wait = 4.0

    llm.complete([{"role": "user", "content": "Hello"}])

    assert waits == [4.0]


def test_rate_limit_retries_stream_before_fallback():
    waits = []
    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Recovered."))]
        )
    ]
    llm, completions = make_client(
        [MockAPIError(429), iter(chunks)],
        sleep_fn=waits.append,
    )

    result = list(llm.stream([{"role": "user", "content": "Hello"}]))

    assert result == ["Recovered."]
    assert waits == [2.0]
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "qwen/qwen3.8-27b",
    ]


def test_non_rate_limit_error_does_not_sleep():
    waits = []
    expected = object()
    llm, completions = make_client(
        [MockAPIError(503), expected],
        sleep_fn=waits.append,
    )

    assert llm.complete([{"role": "user", "content": "Hello"}]) is expected
    assert waits == []
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]


def test_non_retryable_rate_limit_uses_fallback_immediately():
    waits = []
    error = MockAPIError(429)
    error.response = SimpleNamespace(
        headers={"x-should-retry": "false", "retry-after": "864"}
    )
    expected = completion("Fallback answer.")
    llm, completions = make_client(
        [error, expected],
        sleep_fn=waits.append,
    )

    result = llm.complete([{"role": "user", "content": "Hello"}])

    assert result.choices[0].message.content == "Fallback answer."
    assert waits == []
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]


def test_non_retryable_stream_rate_limit_uses_fallback_immediately():
    waits = []
    error = MockAPIError(429)
    error.response = SimpleNamespace(
        headers={"x-should-retry": "false", "retry-after": "864"}
    )
    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Fallback stream."))]
        )
    ]
    llm, completions = make_client(
        [error, iter(chunks)],
        sleep_fn=waits.append,
    )

    result = list(llm.stream([{"role": "user", "content": "Hello"}]))

    assert result == ["Fallback stream."]
    assert waits == []
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]


def test_exhausted_primary_is_skipped_on_subsequent_calls():
    error = MockAPIError(429)
    error.response = SimpleNamespace(headers={"x-should-retry": "false"})
    first = completion("First fallback answer.")
    second = completion("Second fallback answer.")
    llm, completions = make_client([error, first, second])

    assert llm.complete([{"role": "user", "content": "First"}]) is first
    assert llm.complete([{"role": "user", "content": "Second"}]) is second
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-20b",
    ]
    assert "qwen/qwen3.8-27b" in llm.unavailable_models


def test_exhausted_primary_is_skipped_for_later_streams():
    error = MockAPIError(429)
    error.response = SimpleNamespace(headers={"x-should-retry": "false"})
    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Fallback."))]
        )
    ]
    llm, completions = make_client([error, iter(chunks), iter(chunks)])

    assert list(llm.stream([{"role": "user", "content": "First"}])) == ["Fallback."]
    assert list(llm.stream([{"role": "user", "content": "Second"}])) == ["Fallback."]
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-20b",
    ]


def test_daily_request_quota_exhaustion_uses_fallback_without_retry():
    waits = []
    error = MockAPIError(429)
    error.args = ("Rate limit reached: requests per day (RPD) exhausted",)
    expected = completion("Fallback answer.")
    llm, completions = make_client([error, expected], sleep_fn=waits.append)

    result = llm.complete([{"role": "user", "content": "Hello"}])

    assert result.choices[0].message.content == "Fallback answer."
    assert waits == []
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]
    assert "qwen/qwen3.8-27b" in llm.unavailable_models


def test_daily_request_quota_exhaustion_uses_stream_fallback_without_retry():
    waits = []
    error = MockAPIError(429)
    error.args = ("Rate limit reached: requests per day (RPD) exhausted",)
    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Fallback stream."))]
        )
    ]
    llm, completions = make_client([error, iter(chunks)], sleep_fn=waits.append)

    result = list(llm.stream([{"role": "user", "content": "Hello"}]))

    assert result == ["Fallback stream."]
    assert waits == []
    assert completions.models == [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ]
    assert "qwen/qwen3.8-27b" in llm.unavailable_models
