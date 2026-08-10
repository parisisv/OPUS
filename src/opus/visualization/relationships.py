"""Visualizations of Monte Carlo input-output relationships."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from opus.analysis import MonteCarloAnalysisData

from ._utils import (
    continuous_analysis_values,
    resolve_axes,
)


def plot_input_output_scatter(
    data: MonteCarloAnalysisData,
    input_column: str,
    output_column: str,
    *,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot one uncertain input against one simulation output."""

    input_values = continuous_analysis_values(
        data=data,
        column=input_column,
        role="input",
    )

    output_values = continuous_analysis_values(
        data=data,
        column=output_column,
        role="output",
    )

    figure, axes = resolve_axes(
        ax
    )

    axes.scatter(
        input_values,
        output_values,
    )

    axes.set_xlabel(
        input_column
    )
    axes.set_ylabel(
        output_column
    )

    return figure, axes


def plot_correlation_heatmap(
    correlations: pd.DataFrame,
    *,
    annotate: bool = True,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot an input-output correlation matrix.

    The function expects the rectangular DataFrame returned by
    ``input_output_correlations()``.
    """

    if not isinstance(
        correlations,
        pd.DataFrame,
    ):
        raise TypeError(
            "correlations must be a pandas DataFrame"
        )

    if correlations.empty:
        raise ValueError(
            "correlations must not be empty"
        )

    if not isinstance(
        annotate,
        bool,
    ):
        raise TypeError(
            "annotate must be a Boolean"
        )

    try:
        values = correlations.to_numpy(
            dtype=float
        )
    except (TypeError, ValueError) as error:
        raise TypeError(
            "correlations must contain numeric values"
        ) from error

    finite_values = values[
        np.isfinite(values)
    ]

    if np.isinf(values).any():
        raise ValueError(
            "correlations must not contain infinite values"
        )

    if (
        finite_values.size > 0
        and np.any(
            np.abs(finite_values) > 1.0 + 1.0e-12
        )
    ):
        raise ValueError(
            "correlation values must lie between -1 and 1"
        )

    figure, axes = resolve_axes(
        ax
    )

    image = axes.imshow(
        values,
        aspect="auto",
        vmin=-1.0,
        vmax=1.0,
    )

    axes.set_xticks(
        np.arange(
            len(correlations.columns)
        ),
        labels=correlations.columns,
    )

    axes.set_yticks(
        np.arange(
            len(correlations.index)
        ),
        labels=correlations.index,
    )

    axes.tick_params(
        axis="x",
        labelrotation=45,
    )

    if annotate:
        for row_index in range(
            values.shape[0]
        ):
            for column_index in range(
                values.shape[1]
            ):
                value = values[
                    row_index,
                    column_index,
                ]

                if np.isfinite(value):
                    axes.text(
                        column_index,
                        row_index,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                    )

    colorbar = figure.colorbar(
        image,
        ax=axes,
    )
    colorbar.set_label(
        "Correlation"
    )

    return figure, axes