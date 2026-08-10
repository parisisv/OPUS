"""Visualizations of Monte Carlo convergence diagnostics."""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ._utils import resolve_axes


ConvergenceStatistic = Literal[
    "mean",
    "std",
    "standard_error",
    "relative_standard_error",
    "p05",
    "median",
    "p95",
]


_ALLOWED_STATISTICS = {
    "mean",
    "std",
    "standard_error",
    "relative_standard_error",
    "p05",
    "median",
    "p95",
}


def plot_convergence(
    diagnostics: pd.DataFrame,
    *,
    statistic: ConvergenceStatistic = "mean",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot one running Monte Carlo convergence statistic."""

    if not isinstance(
        diagnostics,
        pd.DataFrame,
    ):
        raise TypeError(
            "diagnostics must be a pandas DataFrame"
        )

    if diagnostics.empty:
        raise ValueError(
            "diagnostics must not be empty"
        )

    if statistic not in _ALLOWED_STATISTICS:
        raise ValueError(
            "unsupported convergence statistic: "
            f"{statistic}"
        )

    required_columns = {
        "successful_run_count",
        statistic,
    }

    missing_columns = (
        required_columns
        - set(diagnostics.columns)
    )

    if missing_columns:
        names = ", ".join(
            sorted(missing_columns)
        )

        raise ValueError(
            "diagnostics are missing required columns: "
            f"{names}"
        )

    run_count = diagnostics[
        "successful_run_count"
    ].to_numpy(
        dtype=float
    )

    values = diagnostics[
        statistic
    ].to_numpy(
        dtype=float
    )

    if not np.isfinite(
        run_count
    ).all():
        raise ValueError(
            "successful_run_count must contain "
            "only finite values"
        )

    if np.isinf(values).any():
        raise ValueError(
            f"'{statistic}' must not contain infinite values"
        )

    figure, axes = resolve_axes(
        ax
    )

    axes.plot(
        run_count,
        values,
    )

    axes.set_xlabel(
        "Successful run count"
    )
    axes.set_ylabel(
        statistic.replace(
            "_",
            " ",
        ).capitalize()
    )

    return figure, axes