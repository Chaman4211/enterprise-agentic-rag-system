"""Run research-agent evaluation with rate-limit handling."""

import argparse
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from groq import RateLimitError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import ResearchAgent
from src.tools import ResearchTools


def rate_limit_wait_seconds(error: RateLimitError) -> float:
    """Determine the delay required before retrying a rate-limited request."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    retry_after = headers.get("retry-after")

    if retry_after:
        try:
            return max(1.0, float(retry_after) + 1.0)
        except ValueError:
            pass

    match = re.search(
        r"try again in\s+([\d.]+)\s*(ms|milliseconds?|s|sec|seconds?)",
        str(error),
        re.IGNORECASE,
    )
    if match:
        wait = float(match.group(1))
        if match.group(2).lower().startswith("m"):
            wait /= 1000
        return max(1.0, wait + 1.0)

    return 60.0


def ask_with_rate_limit_retry(agent, query, max_retries, active_retrieval_log):
    """Ask the agent with bounded retries for rate-limit errors."""
    retry_log = []
    attempt_logs = []

    for attempt in range(max_retries + 1):
        calls = []
        active_retrieval_log[0] = calls

        try:
            answer = agent.ask(query)
            attempt_logs.append(
                {"attempt": attempt + 1, "error": None, "retrieval_calls": calls.copy()}
            )
            return answer, None, retry_log, attempt_logs
        except RateLimitError as error:
            error_message = f"{type(error).__name__}: {error}"
            attempt_logs.append(
                {
                    "attempt": attempt + 1,
                    "error": error_message,
                    "retrieval_calls": calls.copy(),
                }
            )
            if attempt >= max_retries:
                return None, error_message, retry_log, attempt_logs

            wait_seconds = rate_limit_wait_seconds(error)
            retry_log.append(
                {
                    "attempt": attempt + 1,
                    "wait_seconds": round(wait_seconds, 2),
                    "error": str(error),
                }
            )
            print(
                f"Rate limit reached. Waiting {wait_seconds:.1f}s "
                f"before retry {attempt + 1}/{max_retries}..."
            )
            time.sleep(wait_seconds)
        except Exception as error:  # noqa: BLE001 - record query failures and continue
            error_message = f"{type(error).__name__}: {error}"
            attempt_logs.append(
                {
                    "attempt": attempt + 1,
                    "error": error_message,
                    "retrieval_calls": calls.copy(),
                }
            )
            return None, error_message, retry_log, attempt_logs

    return None, "Rate-limit retries exhausted.", retry_log, attempt_logs


QUERIES = [
    "How do transformer self-attention mechanisms model long-range dependencies?",
    "What are the key differences between dense and sparse retrieval for RAG?",
    "How does LoRA reduce fine-tuning cost in large language models?",
    "Compare retrieval-augmented generation with parametric-only language models.",
    "What factors influence chunk size and overlap in document retrieval?",
    "How do embedding models affect semantic search quality?",
    "What approaches are used to evaluate factual faithfulness in RAG systems?",
    "How does contrastive learning improve text representation models?",
    "Compare BM25 and dense vector retrieval for scientific literature search.",
    "How can query reformulation improve retrieval in multi-hop question answering?",
    "What trade-offs arise when using smaller language models for tool-calling agents?",
    "How do approximate nearest-neighbor indexes balance search latency and recall?",
]


def main():
    """Run this script's command-line workflow."""
    parser = argparse.ArgumentParser(
        description="Evaluate ResearchAgent against the local research corpus."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSONL output path. Defaults to reports/agent_evaluation_<timestamp>.jsonl.",
    )
    parser.add_argument(
        "--rate-limit-retries",
        type=int,
        default=3,
        help="Maximum retries per query after a Groq rate-limit response.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N queries (useful for a smoke test).",
    )
    args = parser.parse_args()

    if args.rate_limit_retries < 0:
        parser.error("--rate-limit-retries cannot be negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_path = args.output or (
        ROOT / "reports" / f"agent_evaluation_{timestamp}.jsonl"
    )
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    tools = ResearchTools()
    original_retrieve = tools.retrieve_papers
    active_retrieval_log = [[]]

    def tracked_retrieve(query: str, top_k: int = 5):
        """Wrap paper retrieval to record evaluation-time tool usage."""
        result = original_retrieve(query=query, top_k=top_k)
        active_retrieval_log[0].append(
            {
                "query": query,
                "top_k": top_k,
                "count": result.get("count", 0),
                "chunk_ids": [
                    item.get("id")
                    for item in result.get("results", [])
                    if item.get("id") is not None
                ],
            }
        )
        return result

    tools.retrieve_papers = tracked_retrieve
    agent = ResearchAgent(tools=tools)

    queries = QUERIES[: args.limit] if args.limit is not None else QUERIES

    print(f"Evaluation queries: {len(queries)}")
    print(f"Output: {output_path}")
    print("Starting live agent evaluation...\n")

    with output_path.open("w", encoding="utf-8") as output_file:
        for index, query in enumerate(queries, start=1):
            print(f"\n{'=' * 78}")
            print(f"QUERY {index}/{len(QUERIES)}")
            print(query)

            answer, error, rate_limit_retries, attempts = ask_with_rate_limit_retry(
                agent,
                query,
                args.rate_limit_retries,
                active_retrieval_log,
            )

            retrieval_calls = [
                {"attempt": attempt["attempt"], **call}
                for attempt in attempts
                for call in attempt["retrieval_calls"]
            ]
            chunk_ids = list(
                dict.fromkeys(
                    chunk_id
                    for call in retrieval_calls
                    for chunk_id in call["chunk_ids"]
                )
            )

            record = {
                "timestamp": datetime.now(UTC).isoformat(),
                "query_number": index,
                "query": query,
                "answer": answer,
                "error": error,
                "rate_limit_retries": rate_limit_retries,
                "attempts": attempts,
                "retrieval_calls": retrieval_calls,
                "unique_chunk_ids": chunk_ids,
                "unique_chunk_count": len(chunk_ids),
            }

            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_file.flush()

            print("\nANSWER:")
            print(answer if answer else f"ERROR: {error or 'No answer returned'}")
            print(f"\nRetrieval calls: {len(retrieval_calls)}")
            print(f"Unique retrieved chunks: {len(chunk_ids)}")
            for call_number, call in enumerate(retrieval_calls, start=1):
                print(
                    f"  Attempt {call['attempt']} / Call {call_number}: {call['query']}"
                )
                print(f"  Chunk IDs: {call['chunk_ids']}")

    print(f"\nEvaluation complete. Results saved to: {output_path}")


if __name__ == "__main__":
    main()
