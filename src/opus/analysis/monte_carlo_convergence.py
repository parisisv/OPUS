"""Running convergence diagnostics for Monte Carlo output metrics."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
)

from .monte_carlo_outputs import MonteCarloAnalysisData


def calculate_convergence_diagnostics(
    data: MonteCarloAnalysisData,
    output_column: str,
    checkpoints: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Calculate running statistics for one output metric.

    Statistics are calculated in successful-run order. ``sample_id``
    retains the corresponding original Monte Carlo sample index.

    Parameters
    ----------
    data:
        Extracted Monte Carlo analysis data.
    output_column:
        Continuous numeric output to analyze.
    checkpoints:
        Optional successful-run counts at which statistics should be
        reported. If omitted, statistics are returned after every
        successful run.

    Returns
    -------
    pandas.DataFrame
        Running mean, standard deviation, standard error, relative
        standard error, and selected empirical quantiles.
    """

    dataframe = data.to_dataframe()

    values = _convergence_values(
        data=data,
        dataframe=dataframe,
        output_column=output_column,
    )

    number_of_rows = len(values)

    if number_of_rows == 0:
        raise ValueError(
            "at least one successful run is required "
            "for convergence analysis"
        )

    resolved_checkpoints = _resolve_checkpoints(
        checkpoints=checkpoints,
        number_of_rows=number_of_rows,
    )

    records: list[dict[str, float | int]] = []

    for successful_run_count in resolved_checkpoints:
        running_values = values[
            :successful_run_count
        ]

        mean = float(
            np.mean(running_values)
        )

        if successful_run_count == 1:
            standard_deviation = np.nan
            standard_error = np.nan
            relative_standard_error = np.nan
        else:
            standard_deviation = float(
                np.std(
                    running_values,
                    ddof=1,
                )
            )

            standard_error = (
                standard_deviation
                / np.sqrt(successful_run_count)
            )

            if mean == 0.0:
                relative_standard_error = np.nan
            else:
                relative_standard_error = (
                    standard_error
                    / abs(mean)
                )

        p05, median, p95 = np.quantile(
            running_values,
            [
                0.05,
                0.50,
                0.95,
            ],
        )

        sample_id = int(
            dataframe.iloc[
                successful_run_count - 1
            ]["sample_id"]
        )

        records.append(
            {
                "successful_run_count":
                    successful_run_count,
                "sample_id": sample_id,
                "mean": mean,
                "std": standard_deviation,
                "standard_error": standard_error,
                "relative_standard_error": (
                    relative_standard_error
                ),
                "p05": float(p05),
                "median": float(median),
                "p95": float(p95),
            }
        )

    return pd.DataFrame.from_records(
        records,
        columns=[
            "successful_run_count",
            "sample_id",
            "mean",
            "std",
            "standard_error",
            "relative_standard_error",
            "p05",
            "median",
            "p95",
        ],
    )


def _convergence_values(
    *,
    data: MonteCarloAnalysisData,
    dataframe: pd.DataFrame,
    output_column: str,
) -> np.ndarray:
    """Validate an output column for convergence analysis."""

    if output_column not in data.output_columns:
        raise ValueError(
            f"'{output_column}' is not an extracted output metric"
        )

    series = dataframe[
        output_column
    ]

    if is_bool_dtype(series):
        raise TypeError(
            f"output column '{output_column}' is Boolean "
            "and cannot be used for convergence analysis"
        )

    if not is_numeric_dtype(series):
        raise TypeError(
            f"output column '{output_column}' must be numeric"
        )

    values = series.to_numpy(
        dtype=float
    )

    if np.isnan(values).any():
        raise ValueError(
            f"output column '{output_column}' "
            "contains missing values"
        )

    if np.isinf(values).any():
        raise ValueError(
            f"output column '{output_column}' "
            "contains infinite values"
        )

    return values


def _resolve_checkpoints(
    *,
    checkpoints: Sequence[int] | None,
    number_of_rows: int,
) -> tuple[int, ...]:
    """Validate convergence checkpoints."""

    if checkpoints is None:
        return tuple(
            range(
                1,
                number_of_rows + 1,
            )
        )

    checkpoint_tuple = tuple(
        checkpoints
    )

    if not checkpoint_tuple:
        raise ValueError(
            "checkpoints must not be empty"
        )

    normalized: list[int] = []

    for checkpoint in checkpoint_tuple:
        if isinstance(checkpoint, bool):
            raise TypeError(
                "checkpoints must contain integers"
            )

        if not isinstance(
            checkpoint,
            Integral,
        ):
            raise TypeError(
                "checkpoints must contain integers"
            )

        checkpoint_int = int(
            checkpoint
        )

        if checkpoint_int < 1:
            raise ValueError(
                "checkpoints must be positive"
            )

        if checkpoint_int > number_of_rows:
            raise ValueError(
                "checkpoints cannot exceed the number "
                "of successful runs"
            )

        normalized.append(
            checkpoint_int
        )

    if any(
        current <= previous
        for previous, current in zip(
            normalized,
            normalized[1:],
            strict=False,
        )
    ):
        raise ValueError(
            "checkpoints must be unique and "
            "strictly increasing"
        )

    return tuple(normalized)