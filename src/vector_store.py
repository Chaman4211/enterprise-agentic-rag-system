"""Persistent ChromaDB vector-store configuration and access."""

from pathlib import Path
from typing import Any

import chromadb

DEFAULT_COLLECTION_NAME = "agentic_rag_chunks"
DEFAULT_DISTANCE_METRIC = "cosine"


def get_vector_collection(
    persist_directory: str | Path = "data/chroma",
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> tuple[Any, Any]:
    """
    Open or create a persistent ChromaDB collection.

    Existing collections must use cosine distance. The function refuses
    to silently reuse a collection configured with another metric.
    """
    client = chromadb.PersistentClient(path=str(persist_directory))

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": DEFAULT_DISTANCE_METRIC},
    )

    metric = (collection.metadata or {}).get("hnsw:space")

    if metric != DEFAULT_DISTANCE_METRIC:
        raise ValueError(
            f"Collection {collection_name!r} uses {metric!r}; "
            f"expected {DEFAULT_DISTANCE_METRIC!r}"
        )

    return client, collection


def memory_usage() -> dict[str, str]:
    """Return cross-platform process memory usage."""
    import sys

    import psutil

    info = psutil.Process().memory_info()
    result = {"rss": f"{info.rss / (1024 * 1024):.2f} MB"}
    peak = getattr(info, "peak_wset", None)
    if peak is None:
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform != "darwin":
                peak *= 1024
        except (ImportError, AttributeError, OSError, ValueError):
            peak = None
    result["peak_rss"] = (
        f"{peak / (1024 * 1024):.2f} MB" if peak is not None else "unavailable"
    )
    return result
