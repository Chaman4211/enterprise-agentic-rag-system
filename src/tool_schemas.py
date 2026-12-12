from pydantic import BaseModel, ConfigDict, Field


class StrictToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class RetrievePapersArgs(StrictToolArgs):
    query: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(ge=1, le=10)


class CalculatorArgs(StrictToolArgs):
    expression: str = Field(min_length=1, max_length=300)


class MetadataSearchArgs(StrictToolArgs):
    query: str = Field(min_length=2, max_length=500)
    max_results: int = Field(ge=1, le=10)


TOOL_SCHEMAS = {
    "retrieve_papers": RetrievePapersArgs,
    "calculate": CalculatorArgs,
    "search_paper_metadata": MetadataSearchArgs,
}


def groq_tool_definitions() -> list[dict]:
    definitions = []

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
                    "parameters": schema.model_json_schema(),
                    "strict": True,
                },
            }
        )

    return definitions
