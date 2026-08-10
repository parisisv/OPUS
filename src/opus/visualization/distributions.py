"""Visualizations of Monte Carlo output distributions."""

from __future__ import annotations

from numbers import Integral, Real

#import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from opus.analysis import MonteCarloAnalysisData

from ._utils import (
    continuous_analysis_values,
    resolve_axes,
)


def plot_output_histogram(
    data: MonteCarloAnalysisData,
    output_column: str,
    *,
    bins: int = 30,
    density: bool = False,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot a histogram of one continuous Monte Carlo output."""

    if isinstance(bins, bool) or not isinstance(
        bins,
        Integral,
    ):
        raise TypeError(
            "bins must be an integer"
        )

    bins_int = int(bins)

    if bins_int < 1:
        raise ValueError(
            "bins must be positive"
        )

    if not isinstance(density, bool):
        raise TypeError(
            "density must be a Boolean"
        )

    values = continuous_analysis_values(
        data=data,
        column=output_column,
        role="output",
    )

    figure, axes = resolve_axes(
        ax
    )

    axes.hist(
        values,
        bins=bins_int,
        density=density,
    )

    axes.set_xlabel(
        output_column
    )
    axes.set_ylabel(
        "Density"
        if density
        else "Count"
    )

    return figure, axes


def plot_output_ecdf(
    data: MonteCarloAnalysisData,
    output_column: str,
    *,
    threshold: float | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot the empirical cumulative distribution of one output."""

    values = continuous_analysis_values(
        data=data,
        column=output_column,
        role="output",
    )

    resolved_threshold: float | None = None

    if threshold is not None:
        if isinstance(threshold, bool):
            raise TypeError(
                "threshold must be a real number"
            )

        if not isinstance(
            threshold,
            Real,
        ):
            raise TypeError(
                "threshold must be a real number"
            )

        resolved_threshold = float(
            threshold
        )

        if not np.isfinite(
            resolved_threshold
        ):
            raise ValueError(
                "threshold must be finite"
            )

    sorted_values = np.sort(
        values
    )

    cumulative_probability = (
        np.arange(
            1,
            sorted_values.size + 1,
            dtype=float,
        )
        / sorted_values.size
    )

    figure, axes = resolve_axes(
        ax
    )

    axes.step(
        sorted_values,
        cumulative_probability,
        where="post",
        label="ECDF",
    )

    if resolved_threshold is not None:
        axes.axvline(
            resolved_threshold,
            linestyle="--",
            label=(
                f"Threshold = "
                f"{resolved_threshold:g}"
            ),
        )

        axes.legend()

    axes.set_xlabel(
        output_column
    )
    axes.set_ylabel(
        "Empirical cumulative probability"
    )
    axes.set_ylim(
        0.0,
        1.0,
    )

    return figure, axes