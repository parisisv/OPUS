"""Unit tests for OPUS visualization functions."""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from opus.analysis import (
    MonteCarloAnalysisData,
    TrajectoryEnvelope,
)
from opus.visualization import (
    plot_convergence,
    plot_correlation_heatmap,
    plot_input_output_scatter,
    plot_output_ecdf,
    plot_output_histogram,
    plot_trajectory_envelope,
)


@pytest.fixture
def analysis_data() -> MonteCarloAnalysisData:
    return MonteCarloAnalysisData(
        _dataframe=pd.DataFrame(
            {
                "sample_id": [0, 1, 2, 3],
                "input.x": [1.0, 2.0, 3.0, 4.0],
                "input.z": [4.0, 3.0, 2.0, 1.0],
                "output.y": [2.0, 4.0, 6.0, 8.0],
                "output.q": [10.0, 15.0, 25.0, 40.0],
                "converged": [
                    True,
                    True,
                    False,
                    True,
                ],
            }
        ),
        input_columns=(
            "input.x",
            "input.z",
        ),
        output_columns=(
            "output.y",
            "output.q",
            "converged",
        ),
    )


@pytest.fixture
def convergence_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "successful_run_count": [
                1,
                2,
                3,
                4,
            ],
            "sample_id": [
                0,
                1,
                2,
                3,
            ],
            "mean": [
                2.0,
                3.0,
                4.0,
                5.0,
            ],
            "std": [
                np.nan,
                1.414,
                2.0,
                2.582,
            ],
            "standard_error": [
                np.nan,
                1.0,
                1.155,
                1.291,
            ],
            "relative_standard_error": [
                np.nan,
                0.333,
                0.289,
                0.258,
            ],
            "p05": [
                2.0,
                2.1,
                2.2,
                2.3,
            ],
            "median": [
                2.0,
                3.0,
                4.0,
                5.0,
            ],
            "p95": [
                2.0,
                3.9,
                5.8,
                7.7,
            ],
        }
    )


@pytest.fixture
def trajectory_envelope() -> TrajectoryEnvelope:
    return TrajectoryEnvelope(
        metric="temperature",
        time=np.array(
            [0.0, 1.0, 2.0]
        ),
        number_of_trajectories=4,
        mean=np.array(
            [300.0, 310.0, 320.0]
        ),
        standard_deviation=np.array(
            [1.0, 2.0, 3.0]
        ),
        p05=np.array(
            [298.0, 306.0, 314.0]
        ),
        p25=np.array(
            [299.0, 308.0, 317.0]
        ),
        median=np.array(
            [300.0, 310.0, 320.0]
        ),
        p75=np.array(
            [301.0, 312.0, 323.0]
        ),
        p95=np.array(
            [302.0, 314.0, 326.0]
        ),
    )


def test_histogram_returns_figure_and_axes(
    analysis_data: MonteCarloAnalysisData,
) -> None:
    figure, axes = plot_output_histogram(
        analysis_data,
        "output.y",
        bins=4,
    )

    assert isinstance(figure, Figure)
    assert isinstance(axes, Axes)
    assert len(axes.patches) > 0

    plt.close(figure)


def test_histogram_reuses_existing_axes(
    analysis_data: MonteCarloAnalysisData,
) -> None:
    figure, axes = plt.subplots()

    returned_figure, returned_axes = (
        plot_output_histogram(
            analysis_data,
            "output.y",
            ax=axes,
        )
    )

    assert returned_figure is figure
    assert returned_axes is axes

    plt.close(figure)


def test_histogram_rejects_boolean_output(
    analysis_data: MonteCarloAnalysisData,
) -> None:
    with pytest.raises(
        TypeError,
        match="is Boolean",
    ):
        plot_output_histogram(
            analysis_data,
            "converged",
        )


def test_ecdf_reaches_one(
    analysis_data: MonteCarloAnalysisData,
) -> None:
    figure, axes = plot_output_ecdf(
        analysis_data,
        "output.y",
    )

    line = axes.lines[0]

    assert line.get_ydata()[-1] == pytest.approx(
        1.0
    )

    plt.close(figure)


def test_ecdf_can_show_threshold(
    analysis_data: MonteCarloAnalysisData,
) -> None:
    figure, axes = plot_output_ecdf(
        analysis_data,
        "output.y",
        threshold=5.0,
    )

    assert len(axes.lines) == 2

    plt.close(figure)


def test_scatter_uses_requested_columns(
    analysis_data: MonteCarloAnalysisData,
) -> None:
    figure, axes = plot_input_output_scatter(
        analysis_data,
        input_column="input.x",
        output_column="output.y",
    )

    offsets = axes.collections[
        0
    ].get_offsets()

    np.testing.assert_allclose(
        offsets[:, 0],
        np.array(
            [1.0, 2.0, 3.0, 4.0]
        ),
    )

    np.testing.assert_allclose(
        offsets[:, 1],
        np.array(
            [2.0, 4.0, 6.0, 8.0]
        ),
    )

    plt.close(figure)


def test_correlation_heatmap_renders_matrix() -> None:
    correlations = pd.DataFrame(
        {
            "output.y": [
                0.8,
                -0.5,
            ],
            "output.q": [
                0.4,
                -0.9,
            ],
        },
        index=[
            "input.x",
            "input.z",
        ],
    )

    figure, axes = plot_correlation_heatmap(
        correlations
    )

    assert len(axes.images) == 1
    assert len(axes.texts) == 4

    plt.close(figure)


def test_correlation_heatmap_rejects_out_of_range_value() -> None:
    correlations = pd.DataFrame(
        {
            "output.y": [1.2],
        },
        index=[
            "input.x",
        ],
    )

    with pytest.raises(
        ValueError,
        match="between -1 and 1",
    ):
        plot_correlation_heatmap(
            correlations
        )


@pytest.mark.parametrize(
    "statistic",
    [
        "mean",
        "std",
        "standard_error",
        "relative_standard_error",
        "p05",
        "median",
        "p95",
    ],
)
def test_convergence_plot_supports_statistics(
    convergence_data: pd.DataFrame,
    statistic: str,
) -> None:
    figure, axes = plot_convergence(
        convergence_data,
        statistic=statistic,  # type: ignore[arg-type]
    )

    assert len(axes.lines) == 1

    np.testing.assert_array_equal(
        axes.lines[0].get_xdata(),
        np.array(
            [1.0, 2.0, 3.0, 4.0]
        ),
    )

    plt.close(figure)


def test_trajectory_envelope_plots_median_and_outer_band(
    trajectory_envelope: TrajectoryEnvelope,
) -> None:
    figure, axes = plot_trajectory_envelope(
        trajectory_envelope
    )

    assert len(axes.lines) == 1
    assert len(axes.collections) == 1

    np.testing.assert_array_equal(
        axes.lines[0].get_ydata(),
        trajectory_envelope.median,
    )

    plt.close(figure)


def test_trajectory_envelope_can_show_inner_interval(
    trajectory_envelope: TrajectoryEnvelope,
) -> None:
    figure, axes = plot_trajectory_envelope(
        trajectory_envelope,
        show_inner_interval=True,
    )

    assert len(axes.collections) == 2

    plt.close(figure)


def test_trajectory_envelope_can_show_mean(
    trajectory_envelope: TrajectoryEnvelope,
) -> None:
    figure, axes = plot_trajectory_envelope(
        trajectory_envelope,
        show_mean=True,
    )

    assert len(axes.lines) == 2

    np.testing.assert_array_equal(
        axes.lines[1].get_ydata(),
        trajectory_envelope.mean,
    )

    plt.close(figure)