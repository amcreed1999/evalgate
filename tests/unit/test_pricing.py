import pytest

from evalgate.pricing import UnknownModelPrice, cost_usd


def test_mock_cost_is_deterministic() -> None:
    # 1_000_000 tokens at the mock input rate of $0.50 is $0.50.
    assert cost_usd("mock", 1_000_000, 0) == pytest.approx(0.50)
    assert cost_usd("mock", 0, 1_000_000) == pytest.approx(1.50)
    assert cost_usd("mock", 0, 0, 1_000_000) == pytest.approx(0.05)


def test_unknown_model_raises() -> None:
    with pytest.raises(UnknownModelPrice, match="no price"):
        cost_usd("not-a-real-model", 10, 10)
