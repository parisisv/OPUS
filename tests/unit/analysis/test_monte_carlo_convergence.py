"""Tests for Monte Carlo convergence diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from opus.analysis import (
    MonteCarloAnalysisData,
    calculate_convergence_diagnostics,
)


@pytest.fixture
def analysis_data() -> MonteCarloAnalysisData:
    return MonteCarloAnalysisData(
        _dataframe=pd.DataFrame(
            {
                "sample_id": [0, 2, 3, 5],
                "input.x": [1.0, 2.0, 3.0, 4.0],
                "output.y": [2.0, 4.0, 6.0, 8.0],
                "converged": [
                    True,
                    True,
                    False,
                    True,
                ],
            }
        ),
        input_columns=("input.x",),
        output_columns=(
            "output.y",
            "converged",
        ),
    )


def test_convergence_reports_every_run_by_default(
    analysis_data: MonteCarloAnalysisData,
):
    diagnostics = calculate_convergence_diagnostics(
        data=analysis_data,
        output_column="output.y",
    )

    assert diagnostics[
        "successful_run_count"
    ].tolist() == [1, 2, 3, 4]

    assert diagnostics[
        "sample_id"
    ].tolist() == [0, 2, 3, 5]


def test_final_convergence_statistics_are_correct(
    analysis_data: MonteCarloAnalysisData,
):
    diagnostics = calculate_convergence_diagnostics(
        data=analysis_data,
        output_column="output.y",
    )

    final = diagnostics.iloc[-1]

    values = np.array(
        [2.0, 4.0, 6.0, 8.0]
    )

    expected_std = np.std(
        values,
        ddof=1,
    )

    assert final["mean"] == pytest.approx(5.0)
    assert final["std"] == pytest.approx(
        expected_std
    )
    assert final[
        "standard_error"
    ] == pytest.approx(
        expected_std / np.sqrt(4)
    )

    assert final[
        "relative_standard_error"
    ] == pytest.approx(
        (
            expected_std
            / np.sqrt(4)
        )
        / 5.0
    )

    assert final["p05"] == pytest.approx(2.3)
    assert final["median"] == pytest.approx(5.0)
    assert final["p95"] == pytest.approx(7.7)


def test_first_convergence_row_has_undefined_dispersion(
    analysis_data: MonteCarloAnalysisData,
):
    diagnostics = calculate_convergence_diagnostics(
        data=analysis_data,
        output_column="output.y",
    )

    first = diagnostics.iloc[0]

    assert first["mean"] == pytest.approx(2.0)
    assert np.isnan(first["std"])
    assert np.isnan(first["standard_error"])
    assert np.isnan(
        first["relative_standard_error"]
    )


def test_convergence_supports_custom_checkpoints(
    analysis_data: MonteCarloAnalysisData,
):
    diagnostics = calculate_convergence_diagnostics(
        data=analysis_data,
        output_column="output.y",
        checkpoints=(2, 4),
    )

    assert diagnostics[
        "successful_run_count"
    ].tolist() == [2, 4]

    assert diagnostics[
        "sample_id"
    ].tolist() == [2, 5]

    assert diagnostics[
        "mean"
    ].tolist() == pytest.approx(
        [3.0, 5.0]
    )


def test_convergence_rejects_boolean_output(
    analysis_data: MonteCarloAnalysisData,
):
    with pytest.raises(
        TypeError,
        match="is Boolean",
    ):
        calculate_convergence_diagnostics(
            data=analysis_data,
            output_column="converged",
        )


def test_convergence_rejects_unknown_output(
    analysis_data: MonteCarloAnalysisData,
):
    with pytest.raises(
        ValueError,
        match="not an extracted output metric",
    ):
        calculate_convergence_diagnostics(
            data=analysis_data,
            output_column="unknown",
        )


@pytest.mark.parametrize(
    "checkpoints",
    [
        (),
        (0, 2),
        (2, 5),
        (2, 2),
        (3, 2),
    ],
)
def test_convergence_rejects_invalid_checkpoints(
    analysis_data: MonteCarloAnalysisData,
    checkpoints: tuple[int, ...],
):
    with pytest.raises(ValueError):
        calculate_convergence_diagnostics(
            data=analysis_data,
            output_column="output.y",
            checkpoints=checkpoints,
        )