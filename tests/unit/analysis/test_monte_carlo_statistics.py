"""Tests for Monte Carlo descriptive statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from opus.analysis import (
    MonteCarloAnalysisData,
    input_output_correlations,
    summarize_outputs,
)


@pytest.fixture
def analysis_data() -> MonteCarloAnalysisData:
    dataframe = pd.DataFrame(
        {
            "sample_id": [0, 1, 2, 3],
            "input.x": [1.0, 2.0, 3.0, 4.0],
            "input.z": [4.0, 3.0, 2.0, 1.0],
            "output.y": [2.0, 4.0, 6.0, 8.0],
            "output.q": [10.0, 20.0, 30.0, 40.0],
            "converged": [True, True, False, True],
        }
    )

    return MonteCarloAnalysisData(
        _dataframe=dataframe,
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


def test_summary_contains_expected_statistics(
    analysis_data: MonteCarloAnalysisData,
):
    summary = summarize_outputs(
        analysis_data,
        output_columns=("output.y",),
    )

    row = summary.loc["output.y"]

    assert row["count"] == pytest.approx(4.0)
    assert row["mean"] == pytest.approx(5.0)
    assert row["std"] == pytest.approx(
        np.std(
            [2.0, 4.0, 6.0, 8.0],
            ddof=1,
        )
    )
    assert row["min"] == pytest.approx(2.0)
    assert row["p05"] == pytest.approx(2.3)
    assert row["p25"] == pytest.approx(3.5)
    assert row["median"] == pytest.approx(5.0)
    assert row["p75"] == pytest.approx(6.5)
    assert row["p95"] == pytest.approx(7.7)
    assert row["max"] == pytest.approx(8.0)

    expected_cv = (
        np.std(
            [2.0, 4.0, 6.0, 8.0],
            ddof=1,
        )
        / 5.0
    )

    assert bool(row["cv"] == pytest.approx(expected_cv))


def test_summary_automatically_excludes_boolean_outputs(
    analysis_data: MonteCarloAnalysisData,
):
    summary = summarize_outputs(
        analysis_data
    )

    assert tuple(summary.index) == (
        "output.y",
        "output.q",
    )

    assert "converged" not in summary.index


def test_summary_rejects_explicit_boolean_output(
    analysis_data: MonteCarloAnalysisData,
):
    with pytest.raises(
        TypeError,
        match="is Boolean",
    ):
        summarize_outputs(
            analysis_data,
            output_columns=("converged",),
        )


def test_summary_supports_output_subset(
    analysis_data: MonteCarloAnalysisData,
):
    summary = summarize_outputs(
        analysis_data,
        output_columns=("output.q",),
    )

    assert tuple(summary.index) == (
        "output.q",
    )


@pytest.mark.parametrize(
    "method",
    [
        "pearson",
        "spearman",
    ],
)
def test_input_output_correlations_have_expected_values(
    analysis_data: MonteCarloAnalysisData,
    method: str,
):
    correlations = input_output_correlations(
        analysis_data,
        method=method,  # type: ignore[arg-type]
        output_columns=("output.y",),
    )

    assert correlations.loc[
        "input.x",
        "output.y",
    ] == pytest.approx(1.0)

    assert correlations.loc[
        "input.z",
        "output.y",
    ] == pytest.approx(-1.0)


def test_correlations_preserve_input_and_output_order(
    analysis_data: MonteCarloAnalysisData,
):
    correlations = input_output_correlations(
        analysis_data,
        method="spearman",
    )

    assert tuple(correlations.index) == (
        "input.x",
        "input.z",
    )

    assert tuple(correlations.columns) == (
        "output.y",
        "output.q",
    )


def test_correlations_reject_invalid_method(
    analysis_data: MonteCarloAnalysisData,
):
    with pytest.raises(
        ValueError,
        match="pearson.*spearman",
    ):
        input_output_correlations(
            analysis_data,
            method="invalid",  # type: ignore[arg-type]
        )


def test_statistics_reject_unknown_output_column(
    analysis_data: MonteCarloAnalysisData,
):
    with pytest.raises(
        ValueError,
        match="not extracted output metrics",
    ):
        summarize_outputs(
            analysis_data,
            output_columns=("unknown_metric",),
        )