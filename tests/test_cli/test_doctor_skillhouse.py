"""Health checks for the local skill index."""

import pytest

from agenthatch.cli.commands.doctor import _check_skillhouse


@pytest.fixture
def index_path(tmp_path, monkeypatch):
    path = tmp_path / "skillhouse.json"
    monkeypatch.setattr(
        "agenthatch.config.Config.load", lambda: {"skillhouse": {"path": str(path)}}
    )
    return path


@pytest.mark.parametrize(
    "content",
    [b"[]", b"null", b"{}", b'{"entries": null}', b'{"entries": []}', b"\xff"],
)
def test_invalid_skillhouse_returns_failed_check(index_path, content):
    index_path.write_bytes(content)
    check = _check_skillhouse()
    assert not check.passed
    assert "skillhouse.json" in check.message
    assert check.fix


def test_valid_skillhouse_reports_count(index_path):
    index_path.write_text('{"entries": {"weather": {}}}', encoding="utf-8")
    check = _check_skillhouse()
    assert check.passed
    assert "1 skills indexed" in check.message
