"""Failure-handling policies for Monte Carlo execution."""

from __future__ import annotations

from enum import StrEnum


class FailurePolicy(StrEnum):
    """Control how a Monte Carlo campaign handles individual failures.

    ``CONTINUE`` records the failed sample and proceeds with the
    remaining samples.

    ``RAISE`` stops execution immediately and re-raises the original
    exception.
    """

    CONTINUE = "continue"
    RAISE = "raise"

    @property
    def should_continue(self) -> bool:
        """Return whether execution should continue after a failure."""

        return self is FailurePolicy.CONTINUE

    @property
    def should_raise(self) -> bool:
        """Return whether the original exception should be re-raised."""

        return self is FailurePolicy.RAISE