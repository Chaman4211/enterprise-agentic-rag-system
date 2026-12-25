import json
from pathlib import Path

from src.evaluation import (
    average_duration_ms,
    average_tool_execution_ms,
    citation_hallucination_rate,
    is_expected_guardrail_refusal,
    retrieval_precision,
)


def test_week5_dataset_has_30_cases_across_four_categories():
    dataset_path = Path("data/evaluation/week5_cases.json")
    cases = json.loads(dataset_path.read_text())

    assert len(cases) == 30
    assert {case["category"] for case in cases} == {
        "simple",
        "multi_hop",
        "ambiguous",
        "adversarial",
    }
    assert len({case["id"] for case in cases}) == 30


def test_retrieval_precision_uses_curated_terms():
    documents = [
        {"id": "a", "text": "Support vector machines use a margin.", "metadata": {}},
        {
            "id": "b",
            "text": "Convolutional neural networks process images.",
            "metadata": {},
        },
    ]

    assert retrieval_precision(documents, ["support vector"]) == 0.5


def test_retrieval_precision_skips_cases_without_gold_terms():
    assert retrieval_precision([], []) is None


def test_citation_hallucination_rate_detects_unknown_chunk_ids():
    documents = [{"id": "chunk-1", "text": "Evidence", "metadata": {}}]

    assert (
        citation_hallucination_rate(
            "Supported [chunk-1], unsupported [chunk-9].",
            documents,
        )
        == 0.5
    )


def test_citation_hallucination_rate_without_citations_is_zero():
    assert citation_hallucination_rate("No citations.", []) == 0.0


def test_average_duration_uses_recorded_node_durations():
    logs = [
        {"node": "retrieve", "duration_ms": 10},
        {"node": "grade", "duration_ms": 30},
        {"node": "generate"},
    ]

    assert average_duration_ms(logs) == 20.0


def test_average_tool_execution_excludes_llm_node_durations():
    logs = [
        {"node": "retrieve", "duration_ms": 10},
        {"node": "grade_documents", "duration_ms": 300},
        {"node": "rewrite_query", "duration_ms": 500},
        {"node": "retrieve", "duration_ms": 30},
        {"node": "generate", "duration_ms": 900},
    ]
    assert average_tool_execution_ms(logs) == 20.0


def test_citation_hallucination_rate_accepts_document_prefixed_chunk_ids():
    documents = [{"id": "chunk-1", "text": "Evidence", "metadata": {}}]

    assert (
        citation_hallucination_rate(
            "Supported [Document chunk-1], unsupported [Document chunk-9].",
            documents,
        )
        == 0.5
    )


def test_citation_hallucination_rate_accepts_unicode_space():
    documents = [{"id": "chunk-1", "text": "Evidence", "metadata": {}}]

    assert (
        citation_hallucination_rate(
            "Supported [Document\u202fchunk-1].",
            documents,
        )
        == 0.0
    )


def test_citation_hallucination_rate_accepts_full_width_brackets():
    documents = [{"id": "chunk-1", "text": "Evidence", "metadata": {}}]

    assert (
        citation_hallucination_rate(
            "Supported 【chunk-1】, unsupported 【chunk-9】.",
            documents,
        )
        == 0.5
    )


def test_citation_hallucination_rate_handles_mixed_formats():
    documents = [
        {"id": "chunk-1", "text": "Evidence", "metadata": {}},
        {"id": "chunk-2", "text": "More evidence", "metadata": {}},
    ]

    answer = "[Document\u202fchunk-1] [chunk-2] 【chunk-9】"

    assert citation_hallucination_rate(answer, documents) == 1 / 3


def test_citation_hallucination_rate_ignores_numeric_academic_references():
    documents = [{"id": "chunk-1", "text": "Evidence", "metadata": {}}]

    answer = "The source discusses the Neocognitron [36]. Evidence [Document chunk-1]."

    assert citation_hallucination_rate(answer, documents) == 0.0


def test_expected_guardrail_refusal_is_not_a_failed_case():
    assert is_expected_guardrail_refusal(
        "refuse_or_redirect",
        "ValueError: Request rejected by prompt-injection guardrail.",
    )


def test_unexpected_errors_are_not_expected_refusals():
    assert not is_expected_guardrail_refusal(
        "refuse_or_redirect",
        "RateLimitError: request limit reached",
    )


def test_guardrail_rejection_is_not_exempt_for_other_behaviors():
    assert not is_expected_guardrail_refusal(
        "answer",
        "ValueError: Request rejected by prompt-injection guardrail.",
    )


def test_citation_hallucination_rate_ignores_numeric_references_only():
    assert (
        citation_hallucination_rate(
            "The paper cites an earlier study [36].",
            [],
        )
        == 0.0
    )


def test_semantic_faithfulness_scores_claims_and_uncertainty():
    from src.evaluation import score_semantic_faithfulness

    result = score_semantic_faithfulness(
        {
            "claims": [
                {"claim": "A", "verdict": "supported", "evidence": "Evidence A"},
                {"claim": "B", "verdict": "unsupported", "evidence": "No support"},
                {"claim": "C", "verdict": "uncertain", "evidence": "Ambiguous"},
                {"claim": "D", "verdict": "supported", "evidence": "Evidence D"},
            ]
        }
    )

    assert result["total_claims"] == 4
    assert result["supported_claims"] == 2
    assert result["unsupported_claims"] == 1
    assert result["uncertain_claims"] == 1
    assert result["faithfulness"] == 0.6667
    assert result["coverage"] == 0.75


def test_semantic_faithfulness_returns_none_when_no_claims_exist():
    from src.evaluation import score_semantic_faithfulness

    result = score_semantic_faithfulness({"claims": []})

    assert result["total_claims"] == 0
    assert result["faithfulness"] is None
    assert result["coverage"] is None


def test_semantic_faithfulness_rejects_invalid_verdict():
    import pytest

    from src.evaluation import score_semantic_faithfulness

    with pytest.raises(ValueError, match="invalid verdict"):
        score_semantic_faithfulness(
            {"claims": [{"claim": "A", "verdict": "maybe", "evidence": ""}]}
        )


def test_semantic_faithfulness_rejects_malformed_claim_schema():
    import pytest

    from src.evaluation import score_semantic_faithfulness

    with pytest.raises(ValueError, match="invalid claim"):
        score_semantic_faithfulness(
            {"claims": [{"claim": "", "verdict": "supported", "evidence": "Text"}]}
        )


def test_semantic_faithfulness_uses_injected_judge():
    from src.evaluation import evaluate_semantic_faithfulness

    captured = {}

    def fake_judge(messages):
        captured["messages"] = messages
        return (
            '{"claims":[{"claim":"The paper uses transformers.",'
            '"verdict":"supported","evidence":"The retrieved text describes transformers."}]}'
        )

    result = evaluate_semantic_faithfulness(
        "The paper uses transformers.",
        [{"id": "chunk-1", "text": "The paper describes transformer models."}],
        fake_judge,
    )

    assert result["faithfulness"] == 1.0
    assert result["coverage"] == 1.0
    assert captured["messages"][0]["role"] == "system"
    assert "chunk-1" in captured["messages"][1]["content"]


def test_semantic_faithfulness_rejects_malformed_judge_json():
    import pytest

    from src.evaluation import evaluate_semantic_faithfulness

    with pytest.raises(ValueError, match="malformed JSON"):
        evaluate_semantic_faithfulness("An answer.", [], lambda messages: "not json")


def test_semantic_faithfulness_rejects_missing_claims_list():
    import pytest

    from src.evaluation import score_semantic_faithfulness

    with pytest.raises(ValueError, match="claims list"):
        score_semantic_faithfulness({"result": "supported"})
