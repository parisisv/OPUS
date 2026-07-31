"""Tests for Monte Carlo failure-handling policies."""

from __future__ import annotations

import pytest

from opus.monte_carlo import FailurePolicy


def test_failure_policy_values():
    assert FailurePolicy.CONTINUE.value == "continue"
    assert FailurePolicy.RAISE.value == "raise"


def test_failure_policy_string_representation():
    assert str(FailurePolicy.CONTINUE) == "continue"
    assert str(FailurePolicy.RAISE) == "raise"


def test_failure_policy_is_string_compatible():
    assert isinstance(FailurePolicy.CONTINUE, str)
    assert isinstance(FailurePolicy.RAISE, str)

    assert FailurePolicy.CONTINUE == "continue"
    assert FailurePolicy.RAISE == "raise"


@pytest.mark.parametrize(
    ("value", "expected_policy"),
    [
        ("continue", FailurePolicy.CONTINUE),
        ("raise", FailurePolicy.RAISE),
    ],
)
def test_failure_policy_can_be_constructed_from_string(
    value: str,
    expected_policy: FailurePolicy,
):
    assert FailurePolicy(value) is expected_policy


def test_failure_policy_rejects_unknown_string():
    with pytest.raises(
        ValueError,
        match="'invalid' is not a valid FailurePolicy",
    ):
        FailurePolicy("invalid")


def test_failure_policy_iteration_order():
    assert tuple(FailurePolicy) == (
        FailurePolicy.CONTINUE,
        FailurePolicy.RAISE,
    )


def test_continue_policy_behavior():
    policy = FailurePolicy.CONTINUE

    assert policy.should_continue
    assert not policy.should_raise


def test_raise_policy_behavior():
    policy = FailurePolicy.RAISE

    assert policy.should_raise
    assert not policy.should_continue