import json
from types import SimpleNamespace

import pytest

import scripts.evaluate_week5 as evaluation


CASES = [
    {
        "id": "normal",
        "category": "simple",
        "query": "normal",
        "expected_behavior": "answer",
        "relevant_terms": ["transformers"],
    },
    {
        "id": "judge-error",
        "category": "simple",
        "query": "judge-error",
        "expected_behavior": "answer",
        "relevant_terms": ["transformers"],
    },
    {
        "id": "request-error",
        "category": "simple",
        "query": "request-error",
        "expected_behavior": "answer",
        "relevant_terms": ["transformers"],
    },
    {
        "id": "empty",
        "category": "simple",
        "query": "empty",
        "expected_behavior": "answer",
        "relevant_terms": ["transformers"],
    },
    {
        "id": "malformed",
        "category": "simple",
        "query": "malformed",
        "expected_behavior": "answer",
        "relevant_terms": ["transformers"],
    },
]


class FakeAgent:
    def __init__(self, top_k):
        self.top_k = top_k
        self.states = {}
        self.graph = SimpleNamespace(get_state=self.get_state)

    def ask(self, query, thread_id):
        self.states[thread_id] = {
            "retrieved_documents": [
                {
                    "id": "chunk-1",
                    "text": "The paper describes transformer models.",
                    "metadata": {},
                }
            ],
            "tool_execution_logs": [],
        }

        if query == "request-error":
            raise RuntimeError("Simulated request failure.")
        if query == "empty":
            return ""
        return f"Research answer for {query}."

    def get_state(self, config):
        thread_id = config["configurable"]["thread_id"]
        return SimpleNamespace(values=self.states.get(thread_id, {}))


class FakeJudgeClient:
    initialized = 0
    calls = 0
    request_kwargs = []

    def __init__(self):
        type(self).initialized += 1

    def complete(self, messages, **kwargs):
        type(self).calls += 1
        type(self).request_kwargs.append(kwargs)
        prompt = str(messages)

        if "judge-error" in prompt:
            raise RuntimeError("Simulated judge failure.")
        if "malformed" in prompt:
            return "not valid JSON"

        return json.dumps(
            {
                "claims": [
                    {
                        "claim": "The paper describes transformer models.",
                        "verdict": "supported",
                        "evidence": "The retrieved document describes transformer models.",
                    },
                    {
                        "claim": "The paper uses an unrelated method.",
                        "verdict": "unsupported",
                        "evidence": "No supporting evidence was retrieved.",
                    },
                    {
                        "claim": "The paper reports an unclear result.",
                        "verdict": "uncertain",
                        "evidence": "The evidence is inconclusive.",
                    },
                ]
            }
        )


@pytest.fixture
def isolated_evaluation(tmp_path, monkeypatch):
    dataset_path = tmp_path / "cases.json"
    dataset_path.write_text(json.dumps(CASES))
    monkeypatch.setattr(evaluation, "DATASET", dataset_path)
    monkeypatch.setattr(evaluation, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(evaluation, "CorrectiveRAGAgent", FakeAgent)

    FakeJudgeClient.initialized = 0
    FakeJudgeClient.calls = 0
    FakeJudgeClient.request_kwargs = []
    monkeypatch.setattr(evaluation, "GroqLLMClient", FakeJudgeClient)


def test_default_evaluation_does_not_initialize_semantic_judge(
    isolated_evaluation,
):
    report = evaluation.run_evaluation(limit=1)

    assert FakeJudgeClient.initialized == 0
    assert FakeJudgeClient.calls == 0
    assert report["metrics"]["semantic_judge_enabled"] is False
    assert report["metrics"]["semantic_judge_cases_scored"] == 0
    assert report["results"][0]["semantic_faithfulness_status"] == "not_run"
    assert report["results"][0]["semantic_faithfulness"] is None


def test_semantic_judge_records_scores_errors_and_skipped_cases(
    isolated_evaluation,
):
    report = evaluation.run_evaluation(semantic_judge=True)

    results = {result["id"]: result for result in report["results"]}
    metrics = report["metrics"]

    assert FakeJudgeClient.initialized == 1
    assert FakeJudgeClient.calls == 3
    assert all(
        kwargs
        == {
            "temperature": 0.0,
            "max_completion_tokens": 1600,
            "validate_content": True,
            "validate_json": True,
        }
        for kwargs in FakeJudgeClient.request_kwargs
    )

    assert results["normal"]["semantic_faithfulness_status"] == "scored"
    assert results["normal"]["semantic_claim_counts"] == {
        "total": 3,
        "supported": 1,
        "unsupported": 1,
        "uncertain": 1,
    }
    assert results["normal"]["semantic_faithfulness"] == 0.5
    assert results["normal"]["semantic_coverage"] == 0.6667

    assert results["judge-error"]["semantic_faithfulness_status"] == "error"
    assert "Simulated judge failure" in results["judge-error"]["semantic_judge_error"]

    assert results["request-error"]["semantic_faithfulness_status"] == (
        "skipped_request_error"
    )
    assert results["empty"]["semantic_faithfulness_status"] == ("skipped_empty_answer")
    assert results["malformed"]["semantic_faithfulness_status"] == "error"
    assert "malformed JSON" in results["malformed"]["semantic_judge_error"]

    assert metrics["semantic_judge_enabled"] is True
    assert metrics["semantic_judge_cases_scored"] == 1
    assert metrics["semantic_judge_errors"] == 2
    assert metrics["semantic_supported_claims"] == 1
    assert metrics["semantic_unsupported_claims"] == 1
    assert metrics["semantic_uncertain_claims"] == 1
    assert metrics["semantic_faithfulness"] == 0.5
    assert metrics["semantic_coverage"] == 0.6667

    assert metrics["failed_cases"] == 1
    assert metrics["internal_failures"] == 0


def test_evaluation_writes_json_and_markdown_reports(isolated_evaluation):
    report = evaluation.run_evaluation(limit=1, semantic_judge=True)

    json_path = evaluation.REPORT_DIR / "week5_evaluation.json"
    markdown_path = evaluation.REPORT_DIR / "week5_evaluation.md"

    saved_report = json.loads(json_path.read_text())

    assert saved_report == report
    assert markdown_path.exists()
    markdown = markdown_path.read_text()
    assert "Semantic faithfulness (LLM judge)" in markdown
    assert "Semantic judge errors" in markdown
    assert "normal" in markdown
