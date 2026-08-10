"""Internal utilities shared by OPUS visualization functions."""

from __future__ import annotations

from typing import Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
)

from opus.analysis import MonteCarloAnalysisData


AnalysisColumnRole = Literal[
    "input",
    "output",
]


def resolve_axes(
    ax: Axes | None,
) -> tuple[Figure, Axes]:
    """Return a figure and axes for a visualization."""

    if ax is None:
        figure, resolved_axes = plt.subplots()

        return figure, resolved_axes

    return cast(
        Figure,
        ax.figure,
    ), ax


def continuous_analysis_values(
    *,
    data: MonteCarloAnalysisData,
    column: str,
    role: AnalysisColumnRole,
) -> np.ndarray:
    """Return one validated continuous analysis column."""

    if not isinstance(
        data,
        MonteCarloAnalysisData,
    ):
        raise TypeError(
            "data must be a MonteCarloAnalysisData instance"
        )

    if not isinstance(column, str):
        raise TypeError(
            "column must be a string"
        )

    if not column.strip():
        raise ValueError(
            "column must not be empty"
        )

    if role == "input":
        valid_columns = data.input_columns
    else:
        valid_columns = data.output_columns

    if column not in valid_columns:
        raise ValueError(
            f"'{column}' is not an available {role} column"
        )

    dataframe = data.to_dataframe()
    series = dataframe[column]

    if is_bool_dtype(series):
        raise TypeError(
            f"{role} column '{column}' is Boolean "
            "and cannot be plotted as a continuous variable"
        )

    if not is_numeric_dtype(series):
        raise TypeError(
            f"{role} column '{column}' must be numeric"
        )

    values = series.to_numpy(
        dtype=float
    )

    if values.size == 0:
        raise ValueError(
            f"{role} column '{column}' contains no observations"
        )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{role} column '{column}' must contain "
            "only finite values"
        )

    return values