from src.vector_store import memory_usage


def test_memory_usage_returns_rss_and_peak_rss():
    result = memory_usage()
    assert set(result) == {"rss", "peak_rss"}
    assert result["rss"].endswith(" MB")
    assert float(result["rss"].removesuffix(" MB")) > 0
    assert result["peak_rss"] == "unavailable" or result["peak_rss"].endswith(" MB")
