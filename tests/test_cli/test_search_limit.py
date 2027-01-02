"""Tests for search command argument validation."""


def test_search_rejects_negative_top(invoke):
    result = invoke("search", "weather", "--top", "-1")

    assert result.exit_code == 2
    assert "--top" in result.output
