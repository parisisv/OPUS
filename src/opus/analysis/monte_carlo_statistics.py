"""Statistical analysis of extracted Monte Carlo outputs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
)

from .monte_carlo_outputs import (
    MonteCarloAnalysisData,
)


CorrelationMethod = Literal[
    "pearson",
    "spearman",
]


SUMMARY_COLUMNS = (
    "count",
    "mean",
    "std",
    "cv",
    "min",
    "p05",
    "p25",
    "median",
    "p75",
    "p95",
    "max",
)


def summarize_outputs(
    data: MonteCarloAnalysisData,
    output_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Calculate descriptive statistics for scalar outputs.

    By default, all numeric non-Boolean output columns are summarized.

    The standard deviation is the sample standard deviation
    (``ddof=1``). The coefficient of variation is calculated as
    ``std / abs(mean)`` and is reported as NaN when the mean is zero.

    Parameters
    ----------
    data:
        Extracted Monte Carlo analysis data.
    output_columns:
        Optional subset of output columns.

    Returns
    -------
    pandas.DataFrame
        One row per selected output metric.
    """

    dataframe = data.to_dataframe()

    selected_columns = _resolve_numeric_output_columns(
        data=data,
        dataframe=dataframe,
        requested_columns=output_columns,
    )

    records: dict[str, dict[str, float]] = {}

    for column in selected_columns:
        series = dataframe[column].astype(
            float
        )

        _raise_if_infinite(
            series=series,
            column=column,
        )

        valid = series.dropna()

        if valid.empty:
            raise ValueError(
                f"output column '{column}' contains "
                "no valid observations"
            )

        mean = float(valid.mean())
        standard_deviation = float(valid.std(ddof=1))

        if mean == 0.0 or np.isnan(
            standard_deviation
        ):
            coefficient_of_variation = np.nan
        else:
            coefficient_of_variation = (
                standard_deviation / abs(mean)
            )

        records[column] = {
            "count": float(valid.count()),
            "mean": mean,
            "std": standard_deviation,
            "cv": coefficient_of_variation,
            "min": float(valid.min()),
            "p05": float(valid.quantile(0.05)),
            "p25": float(valid.quantile(0.25)),
            "median": float(valid.quantile(0.50)),
            "p75": float(valid.quantile(0.75)),
            "p95": float(valid.quantile(0.95)),
            "max": float(valid.max()),
        }

    summary = pd.DataFrame.from_dict(
        records,
        orient="index",
    )

    summary = summary.loc[
        :,
        list(SUMMARY_COLUMNS),
    ]

    summary.index.name = "metric"

    return summary


def input_output_correlations(
    data: MonteCarloAnalysisData,
    method: CorrelationMethod = "spearman",
    output_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Calculate correlations between uncertain inputs and outputs.

    Parameters
    ----------
    data:
        Extracted Monte Carlo analysis data.
    method:
        ``"pearson"`` for linear correlation or ``"spearman"`` for
        rank correlation.
    output_columns:
        Optional subset of numeric output metrics.

    Returns
    -------
    pandas.DataFrame
        Input parameters as rows and output metrics as columns.

    Notes
    -----
    These correlations are exploratory input-output relationships and
    should not be interpreted as formal global sensitivity indices.
    """

    if method not in {
        "pearson",
        "spearman",
    }:
        raise ValueError(
            "method must be either 'pearson' or 'spearman'"
        )

    dataframe = data.to_dataframe()

    if data.number_of_rows < 2:
        raise ValueError(
            "at least two successful runs are required "
            "for correlation analysis"
        )

    selected_outputs = _resolve_numeric_output_columns(
        data=data,
        dataframe=dataframe,
        requested_columns=output_columns,
    )

    input_columns = tuple(
        data.input_columns
    )

    for column in input_columns:
        if not is_numeric_dtype(
            dataframe[column]
        ):
            raise TypeError(
                f"input column '{column}' must be numeric"
            )

        if is_bool_dtype(
            dataframe[column]
        ):
            raise TypeError(
                f"input column '{column}' must not be Boolean"
            )

        _raise_if_infinite(
            series=dataframe[column].astype(float),
            column=column,
        )

    correlation_columns = [
        *input_columns,
        *selected_outputs,
    ]

    correlation_matrix = dataframe[
        correlation_columns
    ].corr(
        method=method
    )

    return correlation_matrix.loc[
        list(input_columns),
        list(selected_outputs),
    ]


def _resolve_numeric_output_columns(
    *,
    data: MonteCarloAnalysisData,
    dataframe: pd.DataFrame,
    requested_columns: Sequence[str] | None,
) -> tuple[str, ...]:
    """Resolve and validate continuous numeric output columns."""

    if requested_columns is None:
        candidate_columns = data.output_columns
    else:
        candidate_columns = tuple(
            requested_columns
        )

        if not candidate_columns:
            raise ValueError(
                "output_columns must not be empty"
            )

    invalid_columns = [
        column
        for column in candidate_columns
        if column not in data.output_columns
    ]

    if invalid_columns:
        names = ", ".join(invalid_columns)
        raise ValueError(
            "requested columns are not extracted "
            f"output metrics: {names}"
        )

    selected: list[str] = []

    for column in candidate_columns:
        series = dataframe[column]

        if is_bool_dtype(series):
            if requested_columns is not None:
                raise TypeError(
                    f"output column '{column}' is Boolean "
                    "and cannot be used as a continuous metric"
                )
            continue

        if not is_numeric_dtype(series):
            if requested_columns is not None:
                raise TypeError(
                    f"output column '{column}' must be numeric"
                )
            continue

        selected.append(column)

    if not selected:
        raise ValueError(
            "no continuous numeric output columns are available"
        )

    return tuple(selected)


def _raise_if_infinite(
    *,
    series: pd.Series,
    column: str,
) -> None:
    """Reject positive or negative infinity in statistical inputs."""

    values = series.dropna().to_numpy(
        dtype=float
    )

    if np.isinf(values).any():
        raise ValueError(
            f"column '{column}' contains infinite values"
        )