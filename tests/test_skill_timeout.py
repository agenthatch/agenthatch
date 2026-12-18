import pytest

from agenthatch.skill.spec import BaseSpec, _coerce_base_data


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_timeout_uses_default(value: float) -> None:
    assert _coerce_base_data({"timeout": value})["timeout"] == "60s"
    assert BaseSpec.model_validate({"timeout": value}).timeout == "60s"


@pytest.mark.parametrize(
    ("value", "expected"), [(15, "15s"), (3.9, "3s"), (" 45s ", "45s"), (True, "60s")]
)
def test_timeout_normalization(value: object, expected: str) -> None:
    assert _coerce_base_data({"timeout": value})["timeout"] == expected
    assert BaseSpec.model_validate({"timeout": value}).timeout == expected
