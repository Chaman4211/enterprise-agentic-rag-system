import numpy as np
import pytest

from src.retrieval import semantic_search


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return np.array([[0.6, 0.8]], dtype=np.float32)


class FakeCollection:
    def __init__(self):
        self.calls = []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "ids": [["chunk-1", "chunk-2"]],
            "documents": [["Relevant text", "Other text"]],
            "metadatas": [[{"document_id": "paper-1"}, {}]],
            "distances": [[0.1, 0.4]],
        }


def test_semantic_search_returns_ranked_results():
    model = FakeModel()
    collection = FakeCollection()

    results = semantic_search("machine learning", model, collection)

    assert len(results) == 2
    assert results[0]["id"] == "chunk-1"
    assert results[0]["text"] == "Relevant text"
    assert results[0]["metadata"]["document_id"] == "paper-1"
    assert results[0]["distance"] == pytest.approx(0.1)
    assert results[0]["similarity"] == pytest.approx(0.9)
    assert results[1]["similarity"] == pytest.approx(0.6)


def test_query_embedding_is_normalized():
    model = FakeModel()
    collection = FakeCollection()

    semantic_search("machine learning", model, collection)

    assert model.calls[0][1]["normalize_embeddings"] is True
    assert model.calls[0][1]["convert_to_numpy"] is True


def test_top_k_is_passed_to_chromadb():
    model = FakeModel()
    collection = FakeCollection()

    semantic_search("machine learning", model, collection, top_k=3)

    assert collection.calls[0]["n_results"] == 3


@pytest.mark.parametrize("query", ["", "   ", None])
def test_empty_query_raises_error(query):
    with pytest.raises(ValueError):
        semantic_search(query, FakeModel(), FakeCollection())


def test_invalid_top_k_raises_error():
    with pytest.raises(ValueError):
        semantic_search("machine learning", FakeModel(), FakeCollection(), 0)


def test_empty_collection_returns_empty_results():
    class EmptyCollection:
        def query(self, **kwargs):
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

    results = semantic_search("machine learning", FakeModel(), EmptyCollection())

    assert results == []


def test_lexical_search_returns_ranked_results(tmp_path):
    import json
    import sqlite3

    from src.retrieval import lexical_search

    index = tmp_path / "chunks.sqlite3"
    connection = sqlite3.connect(index)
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
    connection.executemany(
        "INSERT INTO chunks VALUES (?, ?, ?)",
        [
            (
                "chunk-1",
                "Transformer self attention architecture",
                json.dumps({"document_id": "paper-1"}),
            ),
            (
                "chunk-2",
                "Database indexing and query optimization",
                json.dumps({"document_id": "paper-2"}),
            ),
        ],
    )
    connection.commit()
    connection.close()

    results = lexical_search("transformer attention", index, top_k=5)

    assert len(results) == 1
    assert results[0]["id"] == "chunk-1"
    assert results[0]["metadata"]["document_id"] == "paper-1"
    assert results[0]["bm25_score"] < 0


def test_lexical_search_returns_empty_for_no_match(tmp_path):
    import sqlite3

    from src.retrieval import lexical_search

    index = tmp_path / "chunks.sqlite3"
    connection = sqlite3.connect(index)
    connection.execute(
        "CREATE VIRTUAL TABLE chunks USING fts5(chunk_id UNINDEXED, text, metadata_json UNINDEXED)"
    )
    connection.execute(
        "INSERT INTO chunks VALUES (?, ?, ?)",
        ("chunk-1", "database systems", "{}"),
    )
    connection.commit()
    connection.close()

    assert lexical_search("quantum physics", index) == []


def test_lexical_search_requires_existing_index(tmp_path):
    from src.retrieval import lexical_search

    with pytest.raises(FileNotFoundError):
        lexical_search("transformer", tmp_path / "missing.sqlite3")


def test_hybrid_search_fuses_semantic_and_lexical_results(tmp_path):
    import json
    import sqlite3

    from src.retrieval import hybrid_search

    index = tmp_path / "chunks.sqlite3"
    connection = sqlite3.connect(index)
    connection.execute(
        """
        CREATE VIRTUAL TABLE chunks USING fts5(
            chunk_id UNINDEXED, text, metadata_json UNINDEXED
        )
        """
    )
    connection.executemany(
        "INSERT INTO chunks VALUES (?, ?, ?)",
        [
            (
                "chunk-1",
                "machine learning neural networks",
                json.dumps({"document_id": "paper-1"}),
            ),
            (
                "chunk-3",
                "machine learning classification",
                json.dumps({"document_id": "paper-3"}),
            ),
        ],
    )
    connection.commit()
    connection.close()

    model = FakeModel()
    collection = FakeCollection()

    results = hybrid_search(
        "machine learning",
        model,
        collection,
        top_k=5,
        candidate_k=5,
        lexical_index_path=index,
    )

    assert results
    assert results[0]["id"] == "chunk-1"
    assert results[0]["semantic_rank"] == 1
    assert results[0]["lexical_rank"] >= 1
    assert results[0]["retrieval_methods"] == ["semantic", "lexical"]
    assert results[0]["rrf_score"] > 0
    assert any(item["id"] == "chunk-3" for item in results)


def test_hybrid_search_can_use_lexical_only(tmp_path):
    import json
    import sqlite3

    from src.retrieval import hybrid_search

    index = tmp_path / "chunks.sqlite3"
    connection = sqlite3.connect(index)
    connection.execute(
        "CREATE VIRTUAL TABLE chunks USING fts5(chunk_id UNINDEXED, text, metadata_json UNINDEXED)"
    )
    connection.execute(
        "INSERT INTO chunks VALUES (?, ?, ?)",
        ("chunk-1", "transformer attention", json.dumps({})),
    )
    connection.commit()
    connection.close()

    model = FakeModel()
    collection = FakeCollection()

    results = hybrid_search(
        "transformer attention",
        model,
        collection,
        lexical_index_path=index,
        semantic_weight=0,
        lexical_weight=1,
    )

    assert len(results) == 1
    assert results[0]["id"] == "chunk-1"
    assert results[0]["retrieval_methods"] == ["lexical"]
    assert model.calls == []
    assert collection.calls == []
