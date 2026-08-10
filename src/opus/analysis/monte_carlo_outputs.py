"""Extraction of scalar outputs from Monte Carlo results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Protocol, TypeVar, runtime_checkable

import pandas as pd

from opus.monte_carlo import MonteCarloResult


OutputT_contra = TypeVar(
    "OutputT_contra",
    contravariant=True,
)

ScalarMetric = float | int | bool


@runtime_checkable
class OutputExtractor(
    Protocol[OutputT_contra]
):
    """Protocol for extracting scalar metrics from runner outputs."""

    def extract(
        self,
        output: OutputT_contra,
    ) -> Mapping[str, ScalarMetric]:
        """Extract named scalar metrics from one runner output."""
        ...


@dataclass(frozen=True, slots=True)
class MonteCarloAnalysisData:
    """Aligned Monte Carlo inputs and successfully extracted outputs.

    The stored table contains one row per successful simulation. Failed
    simulations remain available through ``MonteCarloResult`` and are
    intentionally excluded from this numerical analysis table.

    Parameters
    ----------
    _dataframe:
        Table containing ``sample_id``, sampled inputs, and extracted
        output metrics.
    input_columns:
        Columns corresponding to uncertain input parameters.
    output_columns:
        Columns corresponding to extracted simulation outputs.
    """

    _dataframe: pd.DataFrame = field(repr=False)
    input_columns: tuple[str, ...]
    output_columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self._dataframe, pd.DataFrame):
            raise TypeError(
                "_dataframe must be a pandas DataFrame"
            )

        if not isinstance(self.input_columns, tuple):
            raise TypeError(
                "input_columns must be a tuple"
            )

        if not isinstance(self.output_columns, tuple):
            raise TypeError(
                "output_columns must be a tuple"
            )

        if len(set(self.input_columns)) != len(
            self.input_columns
        ):
            raise ValueError(
                "input_columns must contain unique names"
            )

        if len(set(self.output_columns)) != len(
            self.output_columns
        ):
            raise ValueError(
                "output_columns must contain unique names"
            )

        overlap = set(self.input_columns) & set(
            self.output_columns
        )

        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(
                "input and output columns must not overlap: "
                f"{names}"
            )

        if "sample_id" in self.input_columns:
            raise ValueError(
                "sample_id is reserved and cannot be an input column"
            )

        if "sample_id" in self.output_columns:
            raise ValueError(
                "sample_id is reserved and cannot be an output column"
            )

        expected_columns = (
            "sample_id",
            *self.input_columns,
            *self.output_columns,
        )

        actual_columns = tuple(
            self._dataframe.columns
        )

        if actual_columns != expected_columns:
            raise ValueError(
                "analysis DataFrame columns do not match "
                "the declared input/output schema"
            )

        dataframe_copy = self._dataframe.copy(
            deep=True
        )
        dataframe_copy.reset_index(
            drop=True,
            inplace=True,
        )

        object.__setattr__(
            self,
            "_dataframe",
            dataframe_copy,
        )

    @property
    def number_of_rows(self) -> int:
        """Return the number of successful runs in the table."""

        return len(self._dataframe)

    @property
    def sample_ids(self) -> tuple[int, ...]:
        """Return original Monte Carlo sample indices."""

        return tuple(
            int(value)
            for value in self._dataframe["sample_id"]
        )

    def to_dataframe(self) -> pd.DataFrame:
        """Return an independent copy of the analysis table."""

        return self._dataframe.copy(deep=True)


def build_monte_carlo_analysis_data(
    result: MonteCarloResult[OutputT_contra],
    extractor: OutputExtractor[OutputT_contra],
) -> MonteCarloAnalysisData:
    """Join sampled inputs with extracted successful-run outputs.

    Parameters
    ----------
    result:
        Completed Monte Carlo campaign.
    extractor:
        Model-specific adapter that converts one runner output into a
        mapping of scalar metric names to values.

    Returns
    -------
    MonteCarloAnalysisData
        Inputs and outputs aligned using the original sample indices.

    Raises
    ------
    ValueError
        If no successful runs exist, output schemas are inconsistent,
        or output names collide with input parameter paths.
    """

    if not isinstance(extractor, OutputExtractor):
        raise TypeError(
            "extractor must satisfy the OutputExtractor protocol"
        )

    if result.number_of_successes == 0:
        raise ValueError(
            "at least one successful run is required "
            "to build Monte Carlo analysis data"
        )

    input_columns = tuple(
        result.samples.parameter_paths
    )

    if "sample_id" in input_columns:
        raise ValueError(
            "sample_id is reserved and cannot be used "
            "as an uncertain parameter path"
        )

    successful_runs = tuple(
        sorted(
            result.successful_runs,
            key=lambda run: run.sample_index,
        )
    )

    records: list[dict[str, object]] = []
    output_columns: tuple[str, ...] | None = None

    for successful_run in successful_runs:
        sample_index = successful_run.sample_index

        extracted = _normalize_extracted_metrics(
            extractor.extract(
                successful_run.output
            )
        )

        current_output_columns = tuple(
            extracted.keys()
        )

        if output_columns is None:
            output_columns = current_output_columns

            collisions = set(
                input_columns
            ) & set(
                output_columns
            )

            if collisions:
                names = ", ".join(
                    sorted(collisions)
                )
                raise ValueError(
                    "extracted output names collide with "
                    f"input parameter paths: {names}"
                )

            if "sample_id" in output_columns:
                raise ValueError(
                    "sample_id is reserved and cannot be "
                    "an extracted output name"
                )

        elif set(current_output_columns) != set(
            output_columns
        ):
            raise ValueError(
                "extractor returned inconsistent output "
                f"metrics for sample {sample_index}"
            )

        sample = result.samples[sample_index]

        record: dict[str, object] = {
            "sample_id": sample_index,
        }

        for input_column in input_columns:
            record[input_column] = sample[
                input_column
            ]

        for output_column in output_columns:
            record[output_column] = extracted[
                output_column
            ]

        records.append(record)

    if output_columns is None:
        raise RuntimeError(
            "output schema could not be determined"
        )

    dataframe = pd.DataFrame.from_records(
        records,
        columns=[
            "sample_id",
            *input_columns,
            *output_columns,
        ],
    )

    return MonteCarloAnalysisData(
        _dataframe=dataframe,
        input_columns=input_columns,
        output_columns=output_columns,
    )


def _normalize_extracted_metrics(
    metrics: Mapping[str, ScalarMetric],
) -> dict[str, ScalarMetric]:
    """Validate and normalize extracted scalar metrics."""

    if not isinstance(metrics, Mapping):
        raise TypeError(
            "extractor output must be a mapping"
        )

    if not metrics:
        raise ValueError(
            "extractor must return at least one metric"
        )

    normalized: dict[str, ScalarMetric] = {}

    for name, value in metrics.items():
        if not isinstance(name, str):
            raise TypeError(
                "extracted metric names must be strings"
            )

        if not name.strip():
            raise ValueError(
                "extracted metric names must not be empty"
            )

        if isinstance(value, bool):
            normalized[name] = value
            continue

        if not isinstance(value, Real):
            raise TypeError(
                f"metric '{name}' must be a real scalar "
                "or Boolean value"
            )

        normalized[name] = float(value)

    return normalized