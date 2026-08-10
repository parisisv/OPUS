"""Threshold-based empirical risk metrics for Monte Carlo outputs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from numbers import Real

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
)

from .monte_carlo_outputs import MonteCarloAnalysisData


class ThresholdOperator(StrEnum):
    """Comparison operator defining a threshold event."""

    GREATER_THAN = ">"
    GREATER_THAN_OR_EQUAL = ">="
    LESS_THAN = "<"
    LESS_THAN_OR_EQUAL = "<="

    def evaluate(
        self,
        values: np.ndarray,
        threshold: float,
    ) -> np.ndarray:
        """Evaluate the threshold condition."""

        if self is ThresholdOperator.GREATER_THAN:
            return values > threshold

        if self is ThresholdOperator.GREATER_THAN_OR_EQUAL:
            return values >= threshold

        if self is ThresholdOperator.LESS_THAN:
            return values < threshold

        if self is ThresholdOperator.LESS_THAN_OR_EQUAL:
            return values <= threshold

        raise RuntimeError(
            f"unsupported threshold operator: {self}"
        )


@dataclass(frozen=True, slots=True)
class ThresholdRiskDefinition:
    """Define one engineering threshold event.

    Examples
    --------
    Maximum temperature exceeding an equipment limit::

        ThresholdRiskDefinition(
            name="High reactor temperature",
            metric="maximum_temperature",
            threshold=325.0,
            operator=ThresholdOperator.GREATER_THAN,
        )
    """

    metric: str
    threshold: float
    operator: ThresholdOperator
    name: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str):
            raise TypeError("metric must be a string")

        if not self.metric.strip():
            raise ValueError("metric must not be empty")

        if isinstance(self.threshold, bool):
            raise TypeError(
                "threshold must be a real number"
            )

        if not isinstance(self.threshold, Real):
            raise TypeError(
                "threshold must be a real number"
            )

        threshold = float(self.threshold)

        if not np.isfinite(threshold):
            raise ValueError(
                "threshold must be finite"
            )

        object.__setattr__(
            self,
            "threshold",
            threshold,
        )

        if not isinstance(
            self.operator,
            ThresholdOperator,
        ):
            raise TypeError(
                "operator must be a ThresholdOperator"
            )

        if self.name is not None:
            if not isinstance(self.name, str):
                raise TypeError(
                    "name must be a string or None"
                )

            if not self.name.strip():
                raise ValueError(
                    "name must not be empty"
                )

    @property
    def event_name(self) -> str:
        """Return a human-readable event identifier."""

        if self.name is not None:
            return self.name

        return (
            f"{self.metric} "
            f"{self.operator.value} "
            f"{self.threshold:g}"
        )


@dataclass(frozen=True, slots=True)
class ThresholdRiskMetric:
    """Empirical probability estimate for one threshold event."""

    event_name: str
    metric: str
    operator: ThresholdOperator
    threshold: float
    number_of_observations: int
    number_of_events: int
    probability: float

    @property
    def number_of_non_events(self) -> int:
        """Return the number of non-event observations."""

        return (
            self.number_of_observations
            - self.number_of_events
        )

    @property
    def non_event_probability(self) -> float:
        """Return the empirical non-event probability."""

        return 1.0 - self.probability


def evaluate_threshold_risk(
    data: MonteCarloAnalysisData,
    definition: ThresholdRiskDefinition,
) -> ThresholdRiskMetric:
    """Calculate the empirical probability of a threshold event.

    The denominator contains successful simulations represented in
    ``MonteCarloAnalysisData``. Simulation failures are not included.

    Parameters
    ----------
    data:
        Extracted Monte Carlo analysis data.
    definition:
        Threshold event to evaluate.

    Returns
    -------
    ThresholdRiskMetric
        Event count and empirical probability.
    """

    if not isinstance(
        definition,
        ThresholdRiskDefinition,
    ):
        raise TypeError(
            "definition must be a ThresholdRiskDefinition"
        )

    dataframe = data.to_dataframe()

    values = _continuous_output_values(
        data=data,
        dataframe=dataframe,
        column=definition.metric,
    )

    if values.size == 0:
        raise ValueError(
            "at least one observation is required "
            "for threshold-risk analysis"
        )

    event_mask = definition.operator.evaluate(
        values,
        definition.threshold,
    )

    number_of_events = int(
        np.count_nonzero(event_mask)
    )
    number_of_observations = int(values.size)

    probability = (
        number_of_events
        / number_of_observations
    )

    return ThresholdRiskMetric(
        event_name=definition.event_name,
        metric=definition.metric,
        operator=definition.operator,
        threshold=definition.threshold,
        number_of_observations=number_of_observations,
        number_of_events=number_of_events,
        probability=probability,
    )


def summarize_threshold_risks(
    data: MonteCarloAnalysisData,
    definitions: Sequence[ThresholdRiskDefinition],
) -> pd.DataFrame:
    """Evaluate multiple threshold events.

    Returns
    -------
    pandas.DataFrame
        One row per threshold-risk definition.
    """

    definitions_tuple = tuple(definitions)

    if not definitions_tuple:
        raise ValueError(
            "at least one threshold-risk definition is required"
        )

    metrics = tuple(
        evaluate_threshold_risk(
            data=data,
            definition=definition,
        )
        for definition in definitions_tuple
    )

    event_names = tuple(
        metric.event_name
        for metric in metrics
    )

    if len(event_names) != len(set(event_names)):
        raise ValueError(
            "threshold-risk event names must be unique"
        )

    records = [
        {
            "risk_event": metric.event_name,
            "metric": metric.metric,
            "operator": metric.operator.value,
            "threshold": metric.threshold,
            "number_of_observations": (
                metric.number_of_observations
            ),
            "number_of_events": metric.number_of_events,
            "probability": metric.probability,
        }
        for metric in metrics
    ]

    dataframe = pd.DataFrame.from_records(
        records
    )

    return dataframe.set_index(
        "risk_event"
    )


def _continuous_output_values(
    *,
    data: MonteCarloAnalysisData,
    dataframe: pd.DataFrame,
    column: str,
) -> np.ndarray:
    """Validate and return one continuous output column."""

    if column not in data.output_columns:
        raise ValueError(
            f"'{column}' is not an extracted output metric"
        )

    series = dataframe[column]

    if is_bool_dtype(series):
        raise TypeError(
            f"output column '{column}' is Boolean "
            "and cannot be used for threshold-risk analysis"
        )

    if not is_numeric_dtype(series):
        raise TypeError(
            f"output column '{column}' must be numeric"
        )

    values = series.to_numpy(
        dtype=float
    )

    if np.isnan(values).any():
        raise ValueError(
            f"output column '{column}' contains missing values"
        )

    if np.isinf(values).any():
        raise ValueError(
            f"output column '{column}' contains infinite values"
        )

    return values