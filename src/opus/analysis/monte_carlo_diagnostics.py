"""Diagnostic summaries for Monte Carlo output variables."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from pandas.api.types import is_bool_dtype

from .monte_carlo_outputs import MonteCarloAnalysisData


def summarize_boolean_outputs(
    data: MonteCarloAnalysisData,
    output_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Summarize Boolean Monte Carlo output diagnostics.

    By default, every Boolean extracted output is summarized.

    Parameters
    ----------
    data:
        Extracted Monte Carlo analysis data.
    output_columns:
        Optional subset of Boolean output columns.

    Returns
    -------
    pandas.DataFrame
        Counts and empirical rates for ``True`` and ``False``.
    """

    dataframe = data.to_dataframe()

    selected_columns = _resolve_boolean_outputs(
        data=data,
        dataframe=dataframe,
        requested_columns=output_columns,
    )

    records: dict[str, dict[str, float | int]] = {}

    for column in selected_columns:
        series = dataframe[column]

        if series.isna().any():
            raise ValueError(
                f"Boolean output column '{column}' "
                "contains missing values"
            )

        number_of_observations = len(series)
        true_count = int(series.sum())
        false_count = (
            number_of_observations - true_count
        )

        records[column] = {
            "number_of_observations":
                number_of_observations,
            "true_count": true_count,
            "false_count": false_count,
            "true_rate": (
                true_count
                / number_of_observations
            ),
            "false_rate": (
                false_count
                / number_of_observations
            ),
        }

    summary = pd.DataFrame.from_dict(
        records,
        orient="index",
    )

    summary.index.name = "metric"

    return summary


def _resolve_boolean_outputs(
    *,
    data: MonteCarloAnalysisData,
    dataframe: pd.DataFrame,
    requested_columns: Sequence[str] | None,
) -> tuple[str, ...]:
    """Resolve Boolean output columns."""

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
        if is_bool_dtype(
            dataframe[column]
        ):
            selected.append(column)
            continue

        if requested_columns is not None:
            raise TypeError(
                f"output column '{column}' is not Boolean"
            )

    if not selected:
        raise ValueError(
            "no Boolean output columns are available"
        )

    return tuple(selected)