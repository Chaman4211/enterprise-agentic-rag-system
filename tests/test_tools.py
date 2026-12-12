import pytest

from src.tools import ResearchTools, safe_calculate


def test_calculator_arithmetic():
    assert safe_calculate("2 + 3 * 4") == 14


def test_calculator_power_and_parentheses():
    assert safe_calculate("(2 + 3) ** 2") == 25


def test_calculator_math_functions():
    assert safe_calculate("sqrt(81)") == 9


def test_calculator_constants():
    assert safe_calculate("pi * 2") == pytest.approx(6.283185307)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('echo unsafe')",
        "open('secret.txt')",
        "2 ** 1001",
        "x + 1",
        "",
    ],
)
def test_calculator_rejects_unsafe_expressions(expression):
    with pytest.raises((ValueError, TypeError)):
        safe_calculate(expression)


def test_unknown_tool_is_rejected():
    tools = ResearchTools()
    with pytest.raises(ValueError, match="Unknown tool"):
        tools.execute("unknown", {})


def test_calculator_tool_uses_pydantic_validation():
    tools = ResearchTools()
    result = tools.execute("calculate", {"expression": "10 / 2"})
    assert result["result"] == 5


def test_calculator_rejects_extra_arguments():
    tools = ResearchTools()
    with pytest.raises(ValueError):
        tools.execute(
            "calculate",
            {"expression": "2 + 2", "command": "unsafe"},
        )


def test_metadata_search_returns_matching_paper(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dataset = tmp_path / "papers.parquet"
    table = pa.table(
        {
            "id": ["paper-1"],
            "text": ["# Neural Retrieval Systems 111 Authors\nAbstract text"],
            "source": ["arxiv"],
            "url": ["https://example.org/paper-1"],
            "metadata_json": ['{"title": "Neural Retrieval Systems"}'],
        }
    )
    pq.write_table(table, dataset)

    tools = ResearchTools(dataset=dataset)
    result = tools.search_paper_metadata("neural retrieval")

    assert result["count"] == 1
    assert result["results"][0]["id"] == "paper-1"
    assert result["results"][0]["title"] == "Neural Retrieval Systems"


def test_metadata_search_preserves_numeric_111_in_title(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dataset = tmp_path / "papers.parquet"
    table = pa.table(
        {
            "id": ["paper-111"],
            "text": ["# The 111th Meridian: A Mathematical Study\nAbstract text"],
            "source": ["arxiv"],
            "url": ["https://example.org/paper-111"],
            "metadata_json": ['{"title": "The 111th Meridian"}'],
        }
    )
    pq.write_table(table, dataset)

    tools = ResearchTools(dataset=dataset)
    result = tools.search_paper_metadata("meridian mathematical")

    assert result["count"] == 1
    assert result["results"][0]["title"] == ("The 111th Meridian: A Mathematical Study")
