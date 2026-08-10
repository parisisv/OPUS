"""Visualizations of Monte Carlo dynamic trajectory statistics."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from opus.analysis import TrajectoryEnvelope

from ._utils import resolve_axes


def plot_trajectory_envelope(
    envelope: TrajectoryEnvelope,
    *,
    show_inner_interval: bool = False,
    show_mean: bool = False,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot a percentile envelope for one dynamic output.

    The default visualization shows the median trajectory together with
    the P05-P95 interval.

    Parameters
    ----------
    envelope:
        Precomputed trajectory statistics.
    show_inner_interval:
        Also display the P25-P75 interval.
    show_mean:
        Also display the pointwise mean trajectory.
    ax:
        Optional existing Matplotlib axes.
    """

    if not isinstance(
        envelope,
        TrajectoryEnvelope,
    ):
        raise TypeError(
            "envelope must be a TrajectoryEnvelope instance"
        )

    if not isinstance(
        show_inner_interval,
        bool,
    ):
        raise TypeError(
            "show_inner_interval must be a Boolean"
        )

    if not isinstance(
        show_mean,
        bool,
    ):
        raise TypeError(
            "show_mean must be a Boolean"
        )

    figure, axes = resolve_axes(
        ax
    )

    median_line = axes.plot(
        envelope.time,
        envelope.median,
        label="Median",
    )[0]

    line_color = median_line.get_color()

    axes.fill_between(
        envelope.time,
        envelope.p05,
        envelope.p95,
        color=line_color,
        alpha=0.20,
        label="P05-P95",
    )

    if show_inner_interval:
        axes.fill_between(
            envelope.time,
            envelope.p25,
            envelope.p75,
            color=line_color,
            alpha=0.35,
            label="P25-P75",
        )

    if show_mean:
        axes.plot(
            envelope.time,
            envelope.mean,
            color=line_color,
            linestyle="--",
            label="Mean",
        )

    axes.set_xlabel(
        "Time"
    )
    axes.set_ylabel(
        envelope.metric
    )

    axes.legend()

    return figure, axes