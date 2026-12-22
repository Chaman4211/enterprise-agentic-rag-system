"""Validated argument schemas and model tool definitions."""

from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field


class StrictToolArgs(BaseModel):
    """Define shared strict validation settings for tool arguments."""

    model_config = ConfigDict(extra="forbid", strict=True)


class RetrievePapersArgs(StrictToolArgs):
    """Validate arguments accepted by the paper-retrieval tool."""

    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(ge=1, le=10)


class CalculatorArgs(StrictToolArgs):
    """Validate the expression accepted by the calculator tool."""

    expression: str = Field(min_length=1, max_length=300)


class MetadataSearchArgs(StrictToolArgs):
    """Validate arguments accepted by metadata search."""

    query: str = Field(min_length=2, max_length=500)
    max_results: int = Field(ge=1, le=10)


TOOL_SCHEMAS: dict[str, type[StrictToolArgs]] = {
    "retrieve_papers": RetrievePapersArgs,
    "calculate": CalculatorArgs,
    "search_paper_metadata": MetadataSearchArgs,
}


def groq_tool_definitions() -> list[dict[str, Any]]:
    """Build tool definitions in the format expected by the Groq API."""
    definitions: list[dict[str, Any]] = []

    descriptions = {
        "retrieve_papers": (
            "Search the local ChromaDB research corpus for relevant paper chunks."
        ),
        "calculate": (
            "Safely calculate a mathematical expression. Never use for general reasoning."
        ),
        "search_paper_metadata": (
            "Search paper titles and metadata in the local arXiv corpus."
        ),
    }

    for name, schema in TOOL_SCHEMAS.items():
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": descriptions[name],
                    "parameters": cast(Any, schema).model_json_schema(),
                    "strict": True,
                },
            }
        )

    return definitions
