"""Uncertainty definitions and generic sample-application utilities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .distributions import Distribution

if TYPE_CHECKING:
    from .results import SampleSet


ModelT = TypeVar("ModelT", bound=BaseModel)


class ParameterPathError(ValueError):
    """Raised when an uncertain-parameter path cannot be resolved."""


class SampleApplicationError(RuntimeError):
    """Raised when a sample cannot be applied to a baseline model."""

    def __init__(
        self,
        sample_index: int,
        original_error: Exception,
    ) -> None:
        self.sample_index = sample_index
        self.original_error = original_error

        super().__init__(
            f"Failed to apply sample {sample_index}: {original_error}"
        )


class UncertainParameter(BaseModel):
    """Definition of one uncertain input parameter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    path: str = Field(min_length=1)
    distribution: Distribution

    @model_validator(mode="after")
    def validate_path(self) -> "UncertainParameter":
        parts = self.path.split(".")

        if any(not part.strip() for part in parts):
            raise ValueError(
                "path must be a dot-separated sequence of non-empty names"
            )

        return self


class UncertaintySpecification(BaseModel):
    """Serializable collection of independent uncertain parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parameters: tuple[UncertainParameter, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_uniqueness(self) -> "UncertaintySpecification":
        names = [parameter.name for parameter in self.parameters]
        paths = [parameter.path for parameter in self.parameters]

        if len(names) != len(set(names)):
            raise ValueError("uncertain parameter names must be unique")

        if len(paths) != len(set(paths)):
            raise ValueError("uncertain parameter paths must be unique")

        return self

    @property
    def names(self) -> tuple[str, ...]:
        """Return uncertain-parameter names in their defined order."""

        return tuple(
            parameter.name
            for parameter in self.parameters
        )

    @property
    def paths(self) -> tuple[str, ...]:
        """Return uncertain-parameter paths in their defined order."""

        return tuple(
            parameter.path
            for parameter in self.parameters
        )


def _set_nested_value(
    data: dict[str, Any],
    path: str,
    value: Any,
) -> None:
    """Set a value in a nested dictionary using a dotted path."""

    parts = path.split(".")
    current: Any = data

    for part in parts[:-1]:
        if not isinstance(current, dict):
            raise ParameterPathError(
                f"Cannot traverse '{part}' in path '{path}': "
                "encountered a non-mapping value"
            )

        if part not in current:
            raise ParameterPathError(
                f"Unknown parameter path '{path}': missing '{part}'"
            )

        current = current[part]

    final_part = parts[-1]

    if not isinstance(current, dict):
        raise ParameterPathError(
            f"Cannot set '{final_part}' in path '{path}': "
            "parent is not a mapping"
        )

    if final_part not in current:
        raise ParameterPathError(
            f"Unknown parameter path '{path}': "
            f"missing '{final_part}'"
        )

    current[final_part] = value


def apply_sample(
    baseline_model: ModelT,
    sample: Mapping[str, Any],
) -> ModelT:
    """Apply one sampled parameter set to a Pydantic model.

    The keys in ``sample`` must be dot-separated paths into the
    serialized baseline model. A new validated model instance is
    returned. The baseline instance is not modified.

    Parameters
    ----------
    baseline_model:
        Deterministic Pydantic parameter model used as the baseline.
    sample:
        Mapping from dotted parameter paths to sampled values.

    Returns
    -------
    ModelT
        A new validated instance of the same type as ``baseline_model``.

    Raises
    ------
    TypeError
        If ``baseline_model`` is not a Pydantic model.
    ParameterPathError
        If a sampled parameter path cannot be resolved.
    pydantic.ValidationError
        If the sampled values violate model validation rules.
    """

    if not isinstance(baseline_model, BaseModel):
        raise TypeError(
            "baseline_model must be a Pydantic BaseModel instance"
        )

    updated_data = baseline_model.model_dump(mode="python")

    for path, value in sample.items():
        _set_nested_value(
            data=updated_data,
            path=path,
            value=value,
        )

    validated_model = type(baseline_model).model_validate(updated_data)

    return cast(ModelT, validated_model)


def apply_sample_set(
    baseline_model: ModelT,
    sample_set: SampleSet,
) -> tuple[ModelT, ...]:
    """Apply every row of a sample set to a baseline model.

    Samples are applied in their original order. Each row produces a
    new validated instance of the same model type as ``baseline_model``.
    The baseline model and sample set are not modified.

    Parameters
    ----------
    baseline_model:
        Deterministic Pydantic parameter model used as the baseline.
    sample_set:
        Collection of sampled values whose columns are identified by
        dotted parameter paths.

    Returns
    -------
    tuple[ModelT, ...]
        Validated parameter models in the same order as the samples.

    Raises
    ------
    TypeError
        If ``baseline_model`` is not a Pydantic model or ``sample_set``
        is not a ``SampleSet``.
    SampleApplicationError
        If one of the samples cannot be applied or fails validation.
        The exception records the zero-based index of the failed sample.
    """

    # Local import prevents a runtime circular import between the
    # parameter-application and sampling-result modules.
    from .results import SampleSet

    if not isinstance(baseline_model, BaseModel):
        raise TypeError(
            "baseline_model must be a Pydantic BaseModel instance"
        )

    if not isinstance(sample_set, SampleSet):
        raise TypeError("sample_set must be a SampleSet instance")

    applied_models: list[ModelT] = []

    for sample_index in range(len(sample_set)):
        try:
            sampled_model = apply_sample(
                baseline_model=baseline_model,
                sample=sample_set[sample_index],
            )
        except Exception as error:
            raise SampleApplicationError(
                sample_index=sample_index,
                original_error=error,
            ) from error

        applied_models.append(sampled_model)

    return tuple(applied_models)