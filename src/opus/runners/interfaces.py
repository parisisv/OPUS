"""Generic interfaces for deterministic simulation runners."""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable


ParameterT_contra = TypeVar(
    "ParameterT_contra",
    contravariant=True,
)
OutputT_co = TypeVar(
    "OutputT_co",
    covariant=True,
)


@runtime_checkable
class SimulationRunner(
    Protocol[ParameterT_contra, OutputT_co]
):
    """Protocol for executing one deterministic simulation.

    A compatible runner accepts one deterministic parameter object and
    returns one simulation-specific output object.

    Concrete runners do not need to inherit from this protocol.
    Structural compatibility is sufficient: an object satisfies the
    protocol when it provides a compatible ``run`` method.
    """

    def run(
        self,
        parameters: ParameterT_contra,
    ) -> OutputT_co:
        """Execute one deterministic simulation."""
        ...