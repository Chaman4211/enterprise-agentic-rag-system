"""Semantic and optional hybrid research-document retrieval."""

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_LEXICAL_INDEX = Path("data/lexical/chunks.sqlite3")


def _validate_search(query: str, top_k: int) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be at least 1.")


def semantic_search(
    query: str,
    model: Any,
    collection: Any,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve the most similar chunks for a natural-language query."""
    _validate_search(query, top_k)

    query_embedding = model.encode(
        [query.strip()],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]

    response = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = response.get("ids", [[]])[0]
    documents = response.get("documents", [[]])[0]
    metadatas = response.get("metadatas", [[]])[0]
    distances = response.get("distances", [[]])[0]

    results = []

    for chunk_id, document, metadata, distance in zip(
        ids, documents, metadatas, distances
    ):
        results.append(
            {
                "id": chunk_id,
                "text": document,
                "metadata": metadata or {},
                "distance": float(distance),
                "similarity": 1.0 - float(distance),
            }
        )

    return results


def _fts_query(query: str) -> str:
    tokens = list(dict.fromkeys(re.findall(r"[A-Za-z0-9_]+", query.lower())))
    return " OR ".join(f'"{token}"' for token in tokens)


def lexical_search(
    query: str,
    index_path: str | Path = DEFAULT_LEXICAL_INDEX,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Retrieve keyword-matching chunks from the SQLite FTS5 index."""
    _validate_search(query, top_k)

    fts_query = _fts_query(query)
    if not fts_query:
        return []

    index_path = Path(index_path)
    if not index_path.is_file():
        raise FileNotFoundError(f"Lexical index not found: {index_path}")

    uri = f"{index_path.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)

    try:
        rows = connection.execute(
            """
            SELECT chunk_id, text, metadata_json, bm25(chunks)
            FROM chunks
            WHERE chunks MATCH ?
            ORDER BY bm25(chunks)
            LIMIT ?
            """,
            (fts_query, top_k),
        ).fetchall()
    finally:
        connection.close()

    results = []
    for chunk_id, text, metadata_json, score in rows:
        results.append(
            {
                "id": chunk_id,
                "text": text,
                "metadata": json.loads(metadata_json),
                "bm25_score": float(score),
                "lexical_score": -float(score),
            }
        )

    return results


def hybrid_search(
    query: str,
    model: Any,
    collection: Any,
    top_k: int = 5,
    candidate_k: int = 50,
    lexical_index_path: str | Path = DEFAULT_LEXICAL_INDEX,
    semantic_weight: float = 1.0,
    lexical_weight: float = 1.0,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Combine semantic and lexical rankings using Reciprocal Rank Fusion."""
    _validate_search(query, top_k)

    if (
        isinstance(candidate_k, bool)
        or not isinstance(candidate_k, int)
        or candidate_k < 1
    ):
        raise ValueError("candidate_k must be at least 1.")

    if semantic_weight < 0 or lexical_weight < 0:
        raise ValueError("Retrieval weights must be non-negative.")

    if semantic_weight == 0 and lexical_weight == 0:
        raise ValueError("At least one retrieval weight must be positive.")

    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
        raise ValueError("rrf_k must be at least 1.")

    semantic_results = (
        semantic_search(query, model, collection, candidate_k)
        if semantic_weight > 0
        else []
    )

    lexical_results = (
        lexical_search(query, lexical_index_path, candidate_k)
        if lexical_weight > 0
        else []
    )

    combined: dict[str, dict[str, Any]] = {}

    for rank, result in enumerate(semantic_results, start=1):
        chunk_id = result["id"]
        item = combined.setdefault(chunk_id, dict(result))
        item["semantic_rank"] = rank
        item["rrf_score"] = item.get("rrf_score", 0.0) + (
            semantic_weight / (rrf_k + rank)
        )
        item.setdefault("retrieval_methods", []).append("semantic")

    for rank, result in enumerate(lexical_results, start=1):
        chunk_id = result["id"]
        item = combined.setdefault(chunk_id, dict(result))
        item["metadata"] = item.get("metadata") or result["metadata"]
        item["text"] = item.get("text") or result["text"]
        item["lexical_rank"] = rank
        item["bm25_score"] = result["bm25_score"]
        item["lexical_score"] = result["lexical_score"]
        item["rrf_score"] = item.get("rrf_score", 0.0) + (
            lexical_weight / (rrf_k + rank)
        )
        item.setdefault("retrieval_methods", []).append("lexical")

    ranked = sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return ranked[:top_k]
