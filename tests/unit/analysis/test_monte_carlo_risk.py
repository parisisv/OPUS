"""Tests for Monte Carlo threshold-risk metrics."""

from __future__ import annotations

import pandas as pd
import pytest

from opus.analysis import (
    MonteCarloAnalysisData,
    ThresholdOperator,
    ThresholdRiskDefinition,
    evaluate_threshold_risk,
    summarize_threshold_risks,
)


@pytest.fixture
def analysis_data() -> MonteCarloAnalysisData:
    return MonteCarloAnalysisData(
        _dataframe=pd.DataFrame(
            {
                "sample_id": [0, 1, 2, 3],
                "input.x": [1.0, 2.0, 3.0, 4.0],
                "temperature": [
                    300.0,
                    310.0,
                    320.0,
                    330.0,
                ],
                "conversion": [
                    0.70,
                    0.80,
                    0.90,
                    1.00,
                ],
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
            "temperature",
            "conversion",
            "converged",
        ),
    )


@pytest.mark.parametrize(
    ("operator", "expected_events"),
    [
        (
            ThresholdOperator.GREATER_THAN,
            2,
        ),
        (
            ThresholdOperator.GREATER_THAN_OR_EQUAL,
            3,
        ),
        (
            ThresholdOperator.LESS_THAN,
            1,
        ),
        (
            ThresholdOperator.LESS_THAN_OR_EQUAL,
            2,
        ),
    ],
)
def test_threshold_operators(
    analysis_data: MonteCarloAnalysisData,
    operator: ThresholdOperator,
    expected_events: int,
):
    definition = ThresholdRiskDefinition(
        metric="temperature",
        threshold=310.0,
        operator=operator,
    )

    result = evaluate_threshold_risk(
        data=analysis_data,
        definition=definition,
    )

    assert (
        result.number_of_observations
        == 4
    )
    assert (
        result.number_of_events
        == expected_events
    )
    assert result.probability == pytest.approx(
        expected_events / 4
    )


def test_threshold_risk_preserves_named_event(
    analysis_data: MonteCarloAnalysisData,
):
    definition = ThresholdRiskDefinition(
        name="High temperature",
        metric="temperature",
        threshold=315.0,
        operator=ThresholdOperator.GREATER_THAN,
    )

    result = evaluate_threshold_risk(
        data=analysis_data,
        definition=definition,
    )

    assert result.event_name == "High temperature"
    assert result.number_of_events == 2
    assert result.probability == pytest.approx(0.5)
    assert result.number_of_non_events == 2
    assert (
        result.non_event_probability
        == pytest.approx(0.5)
    )


def test_summarize_multiple_threshold_risks(
    analysis_data: MonteCarloAnalysisData,
):
    summary = summarize_threshold_risks(
        data=analysis_data,
        definitions=(
            ThresholdRiskDefinition(
                name="High temperature",
                metric="temperature",
                threshold=315.0,
                operator=ThresholdOperator.GREATER_THAN,
            ),
            ThresholdRiskDefinition(
                name="Low conversion",
                metric="conversion",
                threshold=0.85,
                operator=ThresholdOperator.LESS_THAN,
            ),
        ),
    )

    assert tuple(summary.index) == (
        "High temperature",
        "Low conversion",
    )

    assert summary.loc[
        "High temperature",
        "probability",
    ] == pytest.approx(0.5)

    assert summary.loc[
        "Low conversion",
        "probability",
    ] == pytest.approx(0.5)


def test_threshold_risk_rejects_boolean_metric(
    analysis_data: MonteCarloAnalysisData,
):
    definition = ThresholdRiskDefinition(
        metric="converged",
        threshold=0.5,
        operator=ThresholdOperator.GREATER_THAN,
    )

    with pytest.raises(
        TypeError,
        match="is Boolean",
    ):
        evaluate_threshold_risk(
            data=analysis_data,
            definition=definition,
        )


def test_threshold_risk_rejects_unknown_metric(
    analysis_data: MonteCarloAnalysisData,
):
    definition = ThresholdRiskDefinition(
        metric="unknown",
        threshold=1.0,
        operator=ThresholdOperator.GREATER_THAN,
    )

    with pytest.raises(
        ValueError,
        match="not an extracted output metric",
    ):
        evaluate_threshold_risk(
            data=analysis_data,
            definition=definition,
        )


def test_threshold_summary_rejects_duplicate_event_names(
    analysis_data: MonteCarloAnalysisData,
):
    definitions = (
        ThresholdRiskDefinition(
            name="Risk",
            metric="temperature",
            threshold=310.0,
            operator=ThresholdOperator.GREATER_THAN,
        ),
        ThresholdRiskDefinition(
            name="Risk",
            metric="conversion",
            threshold=0.8,
            operator=ThresholdOperator.LESS_THAN,
        ),
    )

    with pytest.raises(
        ValueError,
        match="event names must be unique",
    ):
        summarize_threshold_risks(
            data=analysis_data,
            definitions=definitions,
        )