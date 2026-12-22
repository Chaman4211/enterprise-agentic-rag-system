"""Research tools for retrieval, metadata search, and calculation."""

import ast
import json
import math
import operator
import re
from pathlib import Path
from collections.abc import Callable
from typing import Any, cast

import pyarrow.parquet as pq

from src.chunking import extract_paper_title
from src.retrieval import semantic_search
from src.tool_schemas import TOOL_SCHEMAS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data/processed/clean_corpus.parquet"

Number = int | float

BINARY_OPERATORS: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

MATH_FUNCTIONS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "fabs": math.fabs,
}

CONSTANTS = {"pi": math.pi, "e": math.e}


def safe_calculate(expression: str) -> float | int:
    """Evaluate a restricted mathematical expression without eval()."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must not be empty.")
    if len(expression) > 300:
        raise ValueError("Expression is too long.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid mathematical expression.") from exc

    def evaluate(node: ast.AST) -> Number:
        """Evaluate a validated arithmetic expression safely."""
        if isinstance(node, ast.Expression):
            return evaluate(node.body)

        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return cast(Number, node.value)

        if isinstance(node, ast.Name) and node.id in CONSTANTS:
            return CONSTANTS[node.id]

        if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent magnitude exceeds the limit.")
            result = BINARY_OPERATORS[type(node.op)](left, right)
            if isinstance(result, complex) or not math.isfinite(result):
                raise ValueError("Calculation produced a non-finite result.")
            if abs(result) > 1e100:
                raise ValueError("Calculation result exceeds the limit.")
            return result

        if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
            return UNARY_OPERATORS[type(node.op)](evaluate(node.operand))

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function = MATH_FUNCTIONS.get(node.func.id)
            if function is None or node.keywords or len(node.args) > 2:
                raise ValueError("Unsupported mathematical function.")
            return function(*(evaluate(arg) for arg in node.args))

        raise ValueError("Expression contains an unsupported operation.")

    return evaluate(tree)


class ResearchTools:
    """Tool implementations with lazy access to the local research corpus."""

    def __init__(
        self,
        dataset: str | Path = DEFAULT_DATASET,
        model: Any = None,
        collection: Any = None,
    ):
        self.dataset = Path(dataset)
        self.model = model
        self.collection = collection
        self._vector_client = None

    def _ensure_retriever(self) -> None:
        if self.model is None or self.collection is None:
            from sentence_transformers import SentenceTransformer

            from src.vector_store import get_vector_collection

            self.model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu",
            )
            self._vector_client, self.collection = get_vector_collection()

    def retrieve_papers(self, query: str, top_k: int = 3) -> dict:
        """Retrieve relevant research-paper chunks for a query."""
        self._ensure_retriever()
        top_k = min(top_k, 3)
        results = semantic_search(
            query=query,
            model=self.model,
            collection=self.collection,
            top_k=top_k,
        )
        return {
            "count": len(results),
            "results": [
                {
                    "id": item["id"],
                    "text": item["text"][:700],
                    "metadata": {
                        key: str(value)[:300]
                        for key, value in (item.get("metadata") or {}).items()
                        if key
                        in {
                            "title",
                            "paper_title",
                            "source",
                            "url",
                            "paper_id",
                            "chunk_index",
                        }
                    },
                    "similarity": round(item["similarity"], 4),
                }
                for item in results
            ],
        }

    def search_paper_metadata(
        self,
        query: str,
        max_results: int = 5,
    ) -> dict:
        """Search indexed paper metadata using the supplied query."""
        if not self.dataset.exists():
            raise FileNotFoundError(f"Research dataset not found: {self.dataset}")

        terms = set(re.findall(r"[a-z0-9]{2,}", query.lower()))
        if not terms:
            return {"count": 0, "results": []}

        parquet = pq.ParquetFile(self.dataset)
        matches = []

        columns = ["id", "text", "source", "url", "metadata_json"]

        for batch in parquet.iter_batches(columns=columns, batch_size=256):
            for record in batch.to_pylist():
                text = record.get("text") or ""
                title = extract_paper_title(text) or ""
                metadata_raw = record.get("metadata_json") or ""

                try:
                    metadata = json.loads(metadata_raw) if metadata_raw else {}
                except (TypeError, json.JSONDecodeError):
                    metadata = {}

                searchable = " ".join(
                    [
                        title,
                        str(record.get("source") or ""),
                        str(metadata_raw),
                        str(metadata.get("title") or ""),
                        str(metadata.get("authors") or ""),
                        str(metadata.get("abstract") or ""),
                    ]
                ).lower()

                score = sum(1 for term in terms if term in searchable)
                if score:
                    matches.append(
                        {
                            "id": str(record.get("id", "")),
                            "title": title or "Untitled paper",
                            "source": record.get("source"),
                            "url": record.get("url"),
                            "match_score": score,
                        }
                    )

        matches.sort(key=lambda item: item["match_score"], reverse=True)
        results = matches[:max_results]
        return {"count": len(results), "results": results}

    def execute(self, name: str, arguments: dict) -> dict:
        """Validate and execute a named research-tool call."""
        schema = TOOL_SCHEMAS.get(name)
        if schema is None:
            raise ValueError(f"Unknown tool: {name}")

        validated = schema.model_validate(arguments)

        if name == "retrieve_papers":
            return self.retrieve_papers(**validated.model_dump())
        if name == "calculate":
            return {"result": safe_calculate(validated.model_dump()["expression"])}
        if name == "search_paper_metadata":
            return self.search_paper_metadata(**validated.model_dump())

        raise ValueError(f"Tool not implemented: {name}")
