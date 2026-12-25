"""Build the optional SQLite FTS5 lexical retrieval index."""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunking import chunk_text, prepare_embedding_text, resolve_paper_title

DATASET = ROOT / "data/processed/clean_corpus.parquet"
INDEX = ROOT / "data/lexical/chunks.sqlite3"
TEMP_INDEX = ROOT / "data/lexical/chunks.building.sqlite3"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 220
CHUNK_OVERLAP = 40
PARQUET_BATCH_SIZE = 8
INSERT_BATCH_SIZE = 1000


def make_chunk_id(document_id: str, index: int) -> str:
    """Create a stable identifier for a lexical-index chunk."""
    value = f"{document_id}:chunk:{index}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_metadata(record: dict, chunk: dict) -> dict:
    """Extract and normalize metadata for a corpus record."""
    metadata = {
        "document_id": str(record["id"]),
        "chunk_index": int(chunk["chunk_index"]),
        "token_count": int(chunk["token_count"]),
    }

    for key in ("source", "created", "added", "language", "license", "url"):
        value = record.get(key)
        if value is not None:
            metadata[key] = str(value)

    if record.get("paper_title"):
        metadata["paper_title"] = str(record["paper_title"])

    metadata_json = record.get("metadata_json")
    if metadata_json:
        metadata["metadata_json"] = str(metadata_json)

    return metadata


def main():
    """Run this script's command-line workflow."""
    parser = argparse.ArgumentParser(
        description="Build a separate SQLite FTS5 index from the processed corpus."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Replace an existing lexical index after a successful build.",
    )
    args = parser.parse_args()

    if not DATASET.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    if INDEX.exists() and not args.rebuild:
        raise FileExistsError(
            f"Index already exists: {INDEX}. Use --rebuild to replace it."
        )

    INDEX.parent.mkdir(parents=True, exist_ok=True)

    if TEMP_INDEX.exists():
        TEMP_INDEX.unlink()

    print("Loading tokenizer on CPU...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    tokenizer = model.tokenizer

    parquet = pq.ParquetFile(DATASET)
    total_documents = parquet.metadata.num_rows

    connection = sqlite3.connect(TEMP_INDEX)

    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA cache_size=-64000")

        connection.execute(
            """
            CREATE VIRTUAL TABLE chunks USING fts5(
                chunk_id UNINDEXED,
                text,
                metadata_json UNINDEXED,
                tokenize='porter unicode61'
            )
            """
        )

        insert_sql = """
            INSERT INTO chunks (chunk_id, text, metadata_json)
            VALUES (?, ?, ?)
        """

        pending = []
        processed_documents = 0
        indexed_chunks = 0
        started = time.perf_counter()

        columns = [
            "id",
            "text",
            "source",
            "created",
            "added",
            "language",
            "license",
            "url",
            "metadata_json",
        ]

        for batch in parquet.iter_batches(
            columns=columns,
            batch_size=PARQUET_BATCH_SIZE,
        ):
            for record in batch.to_pylist():
                if not record.get("id") or not record.get("text"):
                    raise ValueError(
                        f"Invalid document at position {processed_documents}"
                    )

                paper_title = resolve_paper_title(
                    record["text"], record.get("paper_title")
                )
                if paper_title:
                    record["paper_title"] = paper_title

                chunks = chunk_text(
                    record["text"],
                    tokenizer,
                    chunk_size=CHUNK_SIZE,
                    chunk_overlap=CHUNK_OVERLAP,
                )

                for chunk in chunks:
                    chunk_id = make_chunk_id(
                        str(record["id"]),
                        chunk["chunk_index"],
                    )

                    embedding_text = prepare_embedding_text(
                        chunk["text"],
                        paper_title,
                    )

                    metadata = build_metadata(record, chunk)

                    pending.append(
                        (
                            chunk_id,
                            embedding_text,
                            json.dumps(metadata, ensure_ascii=False),
                        )
                    )

                processed_documents += 1
                indexed_chunks += len(chunks)

                if len(pending) >= INSERT_BATCH_SIZE:
                    connection.executemany(insert_sql, pending)
                    connection.commit()
                    pending.clear()

                if processed_documents % 500 == 0:
                    elapsed = time.perf_counter() - started
                    print(
                        f"Documents: {processed_documents:,}/{total_documents:,} | "
                        f"Chunks: {indexed_chunks:,} | "
                        f"Elapsed: {elapsed / 60:.1f} min",
                        flush=True,
                    )

        if pending:
            connection.executemany(insert_sql, pending)

        connection.commit()

        actual_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

        if actual_count != indexed_chunks:
            raise RuntimeError(
                f"Index count mismatch: expected {indexed_chunks}, got {actual_count}"
            )

        connection.close()

        os.replace(TEMP_INDEX, INDEX)

        elapsed = time.perf_counter() - started

        print("\n===== LEXICAL INDEX COMPLETE =====")
        print("Dataset documents:", processed_documents)
        print("Indexed chunks:", f"{indexed_chunks:,}")
        print("SQLite index:", INDEX)
        print("Index size:", f"{INDEX.stat().st_size / (1024**2):.2f} MB")
        print("Elapsed:", f"{elapsed / 60:.2f} minutes")

    except Exception:
        connection.close()
        if TEMP_INDEX.exists():
            TEMP_INDEX.unlink()
        raise


if __name__ == "__main__":
    main()
