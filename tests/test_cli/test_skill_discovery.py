"""Discovery options for both skill listing commands."""

import json
from unittest.mock import Mock

import pytest
from rich.text import Text


@pytest.mark.parametrize("command", [("skill", "list"), ("skills",)])
@pytest.mark.parametrize("flags", [(), ("--discover",), ("--no-discover",)])
def test_discovery_option(invoke, monkeypatch, tmp_path, command, flags):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agenthatch.config.Config.load", lambda: {})
    index = tmp_path / ".agenthatch" / "skillhouse.json"
    index.parent.mkdir()
    index.write_text('{"entries": {"weather": {}}}', encoding="utf-8")
    discover = Mock()
    discover.return_value.skills = []
    monkeypatch.setattr("agenthatch.house.discovery.discover_all", discover)

    result = invoke(*command, *flags, "--json")

    assert result.exit_code == 0, result.output
    # FORCE_COLOR adds colour codes to the output
    entries = json.loads(Text.from_ansi(result.output).plain)
    assert [entry["id"] for entry in entries] == ["weather"]
    if "--no-discover" in flags:
        discover.assert_not_called()
    else:
        discover.assert_called_once_with()
