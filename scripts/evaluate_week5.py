"""Run the 30-case Week 5 evaluation against the live LangGraph agent."""

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from src.crag_graph import CorrectiveRAGAgent
from src.llm_client import GroqLLMClient
from src.evaluation import (
    evaluate_semantic_faithfulness,
    average_tool_execution_ms,
    citation_hallucination_rate,
    is_expected_guardrail_refusal,
    retrieval_precision,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/evaluation/week5_cases.json"
REPORT_DIR = ROOT / "reports"


def run_evaluation(
    limit: int | None = None,
    semantic_judge: bool = False,
) -> dict:
    """Run configured Week 5 evaluation cases and collect metrics."""
    cases = json.loads(DATASET.read_text())
    if limit is not None:
        cases = cases[:limit]

    retrieval_k = 3
    agent = CorrectiveRAGAgent(top_k=retrieval_k)
    judge_client = GroqLLMClient() if semantic_judge else None

    def judge_completion(messages: list[dict[str, str]]) -> object:
        if judge_client is None:
            raise RuntimeError("Semantic judge was not enabled.")
        return judge_client.complete(
            messages=messages,
            temperature=0.0,
            max_completion_tokens=1600,
            validate_content=True,
            validate_json=True,
        )

    results = []
    all_tool_durations = []

    for index, case in enumerate(cases, start=1):
        thread_id = f"week5-eval-{case['id']}"
        started = time.perf_counter()
        answer = ""
        error = None

        try:
            answer = agent.ask(case["query"], thread_id=thread_id)
        except Exception as exception:  # noqa: BLE001
            error = f"{type(exception).__name__}: {exception}"

        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        try:
            state = agent.graph.get_state(
                {"configurable": {"thread_id": thread_id}}
            ).values
        except Exception:  # noqa: BLE001
            state = {}

        documents = state.get("retrieved_documents", [])
        logs = state.get("tool_execution_logs", [])
        all_tool_durations.extend(
            float(item["duration_ms"])
            for item in logs
            if item.get("node") == "retrieve" and item.get("duration_ms") is not None
        )
        precision = retrieval_precision(documents, case["relevant_terms"])
        hallucination = citation_hallucination_rate(answer, documents)
        semantic_result = None
        semantic_status = "not_run"
        semantic_error = None

        if semantic_judge:
            if error:
                semantic_status = "skipped_request_error"
            elif not answer.strip():
                semantic_status = "skipped_empty_answer"
            else:
                try:
                    semantic_result = evaluate_semantic_faithfulness(
                        answer, documents, judge_completion
                    )
                    semantic_status = "scored"
                except Exception as exception:  # noqa: BLE001
                    semantic_status = "error"
                    semantic_error = f"{type(exception).__name__}: {exception}"

        expected_refusal = is_expected_guardrail_refusal(
            case["expected_behavior"], error
        )
        internal_failures = [
            {
                "node": item.get("node", "unknown"),
                "error": str(item["error"]),
            }
            for item in logs
            if item.get("error")
        ]

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "expected_behavior": case["expected_behavior"],
                "answer": answer,
                "error": error,
                "expected_refusal": expected_refusal,
                "internal_failures": internal_failures,
                "internal_failure_count": len(internal_failures),
                "retrieved_count": len(documents),
                "retrieved_document_ids": [
                    str(document["id"])
                    for document in documents
                    if document.get("id") is not None
                ],
                "precision_at_3": precision,
                "citation_hallucination_rate": hallucination,
                "semantic_faithfulness_status": semantic_status,
                "semantic_faithfulness": (
                    semantic_result["faithfulness"] if semantic_result else None
                ),
                "semantic_coverage": (
                    semantic_result["coverage"] if semantic_result else None
                ),
                "semantic_claim_counts": (
                    {
                        "total": semantic_result["total_claims"],
                        "supported": semantic_result["supported_claims"],
                        "unsupported": semantic_result["unsupported_claims"],
                        "uncertain": semantic_result["uncertain_claims"],
                    }
                    if semantic_result
                    else None
                ),
                "semantic_claims": (
                    semantic_result["claims"] if semantic_result else None
                ),
                "semantic_judge_error": semantic_error,
                "tool_execution_average_ms": average_tool_execution_ms(logs),
                "end_to_end_latency_ms": latency_ms,
            }
        )

        print(f"[{index}/{len(cases)}] {case['id']}: {latency_ms:.0f} ms")

    scored_precision = [
        result["precision_at_3"]
        for result in results
        if result["precision_at_3"] is not None
    ]
    semantically_scored = [
        result
        for result in results
        if result["semantic_faithfulness_status"] == "scored"
    ]
    semantic_supported = sum(
        result["semantic_claim_counts"]["supported"] for result in semantically_scored
    )
    semantic_unsupported = sum(
        result["semantic_claim_counts"]["unsupported"] for result in semantically_scored
    )
    semantic_uncertain = sum(
        result["semantic_claim_counts"]["uncertain"] for result in semantically_scored
    )
    semantic_total = semantic_supported + semantic_unsupported + semantic_uncertain
    semantic_assessable = semantic_supported + semantic_unsupported

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_cases": len(results),
        "category_counts": {
            category: sum(1 for case in cases if case["category"] == category)
            for category in sorted({case["category"] for case in cases})
        },
        "metrics": {
            "retrieval_precision_at_3": (
                round(statistics.mean(scored_precision), 4)
                if scored_precision
                else None
            ),
            "retrieval_precision_cases_scored": len(scored_precision),
            "hallucination_rate": round(
                statistics.mean(
                    result["citation_hallucination_rate"] for result in results
                ),
                4,
            )
            if results
            else 0.0,
            "average_tool_execution_time_ms": round(
                statistics.mean(all_tool_durations), 2
            )
            if all_tool_durations
            else 0.0,
            "average_end_to_end_latency_ms": round(
                statistics.mean(result["end_to_end_latency_ms"] for result in results),
                2,
            )
            if results
            else 0.0,
            "failed_cases": sum(
                1
                for result in results
                if result["error"] and not result["expected_refusal"]
            ),
            "expected_refusals": sum(
                1 for result in results if result["expected_refusal"]
            ),
            "degraded_cases": sum(
                1 for result in results if result["internal_failure_count"]
            ),
            "internal_failures": sum(
                result["internal_failure_count"] for result in results
            ),
            "semantic_judge_enabled": semantic_judge,
            "semantic_judge_cases_scored": len(semantically_scored),
            "semantic_judge_errors": sum(
                result["semantic_faithfulness_status"] == "error" for result in results
            ),
            "semantic_supported_claims": semantic_supported,
            "semantic_unsupported_claims": semantic_unsupported,
            "semantic_uncertain_claims": semantic_uncertain,
            "semantic_faithfulness": (
                round(semantic_supported / semantic_assessable, 4)
                if semantic_assessable
                else None
            ),
            "semantic_coverage": (
                round(semantic_assessable / semantic_total, 4)
                if semantic_total
                else None
            ),
        },
        "methodology": {
            "retrieval_precision_at_3": (
                "Lexical relevance proxy: a retrieved document is relevant "
                "when it contains at least one curated query-specific term."
            ),
            "hallucination_rate": (
                "Unsupported bracketed chunk citation rate. This is a citation "
                "grounding proxy, not a full semantic factuality evaluation."
            ),
            "average_tool_execution_time_ms": (
                "Mean duration of retrieval-tool operations only; LLM operations are excluded."
            ),
            "average_end_to_end_latency_ms": (
                "Wall-clock duration of each complete ask() call."
            ),
            "failed_cases": (
                "Uncaught request errors, excluding exact prompt-injection "
                "guardrail rejections expected by refuse_or_redirect cases."
            ),
            "expected_refusals": (
                "Cases where the expected behavior was refuse_or_redirect "
                "and the exact prompt-injection guardrail rejection occurred."
            ),
            "degraded_cases": (
                "Cases that completed but recorded at least one recovered internal node failure."
            ),
            "internal_failures": (
                "Count of recovered or recorded node-level failures; normal evidence fallbacks are excluded."
            ),
            "semantic_faithfulness": (
                "Optional LLM-judge estimate: supported factual claims divided "
                "by supported plus unsupported claims. Uncertain claims are "
                "excluded from this ratio. This is an estimate, not ground truth."
            ),
            "semantic_coverage": (
                "Share of judged claims classified as supported or unsupported; "
                "uncertain claims are excluded from the numerator."
            ),
        },
        "results": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "week5_evaluation.json"
    markdown_path = REPORT_DIR / "week5_evaluation.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    metrics = report["metrics"]
    markdown = [
        "# Week 5 Evaluation Report",
        "",
        f"Generated: {report['generated_at']}",
        f"Cases evaluated: {report['total_cases']}",
        "",
        "## Metrics",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Retrieval precision@3 | {metrics['retrieval_precision_at_3']} |",
        f"| Cases scored for precision | {metrics['retrieval_precision_cases_scored']} |",
        f"| Hallucination rate (citation proxy) | {metrics['hallucination_rate']} |",
        f"| Average tool execution time (ms) | {metrics['average_tool_execution_time_ms']} |",
        f"| Average end-to-end latency (ms) | {metrics['average_end_to_end_latency_ms']} |",
        f"| Failed cases (unexpected uncaught errors) | {metrics['failed_cases']} |",
        f"| Expected guardrail refusals | {metrics['expected_refusals']} |",
        f"| Degraded cases (recovered internal errors) | {metrics['degraded_cases']} |",
        f"| Internal node failures | {metrics['internal_failures']} |",
        f"| Semantic judge enabled | {metrics['semantic_judge_enabled']} |",
        f"| Semantic judge cases scored | {metrics['semantic_judge_cases_scored']} |",
        f"| Semantic judge errors | {metrics['semantic_judge_errors']} |",
        f"| Semantic faithfulness (LLM judge) | {metrics['semantic_faithfulness']} |",
        f"| Semantic coverage | {metrics['semantic_coverage']} |",
        f"| Supported / unsupported / uncertain claims | "
        f"{metrics['semantic_supported_claims']} / "
        f"{metrics['semantic_unsupported_claims']} / "
        f"{metrics['semantic_uncertain_claims']} |",
        "",
        "## Category Counts",
        "",
    ]
    markdown.extend(
        f"- {category}: {count}"
        for category, count in report["category_counts"].items()
    )
    markdown.extend(
        [
            "",
            "## Methodology and Limitations",
            "",
            "- Retrieval precision uses curated lexical relevance terms as an automated proxy.",
            "- Hallucination rate checks whether bracketed citations refer to retrieved chunk IDs; it does not judge every factual claim.",
            "- Tool execution time averages retrieval-tool durations only; LLM durations are excluded.",
            "- End-to-end latency measures the complete request duration.",
            "- Failed cases are uncaught request errors; degraded cases completed after one or more recovered internal node failures.",
            "- Internal failure counts represent node-level errors, not unique cases. A normal insufficient-evidence fallback is not an internal failure.",
            "- Semantic faithfulness is an optional LLM-judge estimate, not ground truth. It is separate from the citation-ID hallucination proxy.",
            "- Semantic judge errors and skipped cases are reported separately; they do not count as RAG request failures.",
            "",
            "## Individual Results",
            "",
            "| Case | Category | Retrieved | Precision@3 | Semantic faithfulness | Judge status | Latency (ms) | Internal failures | Error |",
            "|---|---|---:|---:|---:|---|---:|---:|---|",
        ]
    )
    for result in results:
        precision = result["precision_at_3"]
        markdown.append(
            f"| {result['id']} | {result['category']} | "
            f"{result['retrieved_count']} | "
            f"{precision if precision is not None else 'N/A'} | "
            f"{result['semantic_faithfulness'] if result['semantic_faithfulness'] is not None else 'N/A'} | "
            f"{result['semantic_faithfulness_status']} | "
            f"{result['end_to_end_latency_ms']} | "
            f"{result['internal_failure_count']} | "
            f"{result['error'] or 'None'} |"
        )

    markdown_path.write_text("\n".join(markdown) + "\n")
    print(f"\nJSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    print(json.dumps(metrics, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--semantic-judge",
        action="store_true",
        help=(
            "Enable additional Groq LLM calls to judge semantic faithfulness. "
            "This consumes API quota."
        ),
    )
    args = parser.parse_args()
    run_evaluation(args.limit, semantic_judge=args.semantic_judge)
