"""Regression coverage for the search CLI's type filter and result limit."""

from __future__ import annotations

import json
from unittest.mock import Mock

from agenthatch.config import Config
from agenthatch.house.index import SkillhouseIndex


def test_search_type_filter_before_top(runner, app, monkeypatch, tmp_path):
    path = tmp_path / "skillhouse.json"
    path.write_text(
        json.dumps({
            "entries": {
                "command": {"interface": {"provides": [{"type": "tool"}]}},
                "data": {"interface": {"provides": [{"type": "data"}]}},
            },
        }),
        encoding="utf-8",
    )

    def fake_bm25(index):
        index._bm25_ids = ["command", "data"]
        index._bm25 = Mock()
        index._bm25.get_scores.return_value = [1.0, 0.8]

    monkeypatch.setattr(
        Config, "load", lambda: {"skillhouse": {"path": str(path)}}
    )
    monkeypatch.setattr(SkillhouseIndex, "_ensure_bm25", fake_bm25)
    monkeypatch.setattr(SkillhouseIndex, "_ensure_embedder", lambda self: None)

    result = runner.invoke(app, ["search", "report", "--top", "1", "--type", "data", "--json"])

    assert result.exit_code == 0, result.output
    assert [entry["skill_id"] for entry in json.loads(result.stdout)] == ["data"]
