"""Regression tests for filtering search results before applying the result limit."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from agenthatch.house.index import SkillhouseIndex


@pytest.fixture
def typed_index(tmp_path):
    path = tmp_path / "skillhouse.json"
    path.write_text(
        json.dumps({
            "entries": {
                "command": {"interface": {"provides": [{"type": "tool"}]}},
                "data-high": {"interface": {"provides": [{"type": "data"}]}},
                "data-low": {"interface": {"provides": [{"type": "data"}]}},
                "placeholder": {},
            },
        }),
        encoding="utf-8",
    )
    index = SkillhouseIndex(path)
    # Make scores deterministic and keep this test offline.
    index._bm25_ids = ["command", "data-high", "data-low", "placeholder"]
    index._bm25 = Mock()
    index._bm25.get_scores.return_value = [1.0, 0.8, 0.6, 0.4]
    index._embedder_disabled = True
    return index


@pytest.mark.parametrize(
    ("type_filter", "top_k", "expected"),
    [
        ("data", 1, ["data-high"]),
        ("data", 2, ["data-high", "data-low"]),
        ("tool", 5, ["command"]),
        ("unknown", 5, []),
        (None, 1, ["command"]),
        (None, 5, ["command", "data-high", "data-low", "placeholder"]),
    ],
)
def test_search_type_filter_before_limit(typed_index, type_filter, top_k, expected):
    results = typed_index.search("report", top_k=top_k, type_filter=type_filter)
    assert [result.skill_id for result in results] == expected
