from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import Any

import numpy as np
from pydantic import BaseModel

from opus.core.parameters import SimulationParameters
from opus.sampling import SampleSet, apply_sample_set


def collect_numeric_paths(
    model: BaseModel,
) -> dict[str, float]:
    """Return dotted paths for scalar numeric fields in a Pydantic model."""

    paths: dict[str, float] = {}

    def visit(
        value: Any,
        prefix: str,
    ) -> None:
        if isinstance(value, bool):
            return

        if isinstance(value, Real):
            paths[prefix] = float(value)
            return

        if isinstance(value, Mapping):
            for key, nested_value in value.items():
                nested_prefix = (
                    f"{prefix}.{key}"
                    if prefix
                    else str(key)
                )
                visit(nested_value, nested_prefix)

    visit(
        model.model_dump(mode="python"),
        prefix="",
    )

    return paths


def test_apply_sample_set_with_real_simulation_parameters(
    baseline_simulation_parameters: SimulationParameters,
):
    baseline = baseline_simulation_parameters
    numeric_paths = collect_numeric_paths(baseline)

    assert numeric_paths, (
        "The real SimulationParameters hierarchy contains no discoverable "
        "numeric scalar fields."
    )

    #selected_paths = tuple(list(numeric_paths)[:2])
    selected_paths = (
    "feed.concentration",
    "kinetics.activation_energy",
    )

    for path in selected_paths:
        assert path in numeric_paths, (
            f"Expected parameter path '{path}' was not found in "
            "SimulationParameters."
        )

    first_baseline_value = numeric_paths[selected_paths[0]]
    second_baseline_value = numeric_paths[selected_paths[1]]

    sample_values = np.array(
        [
            [
                first_baseline_value,
                second_baseline_value,
            ],
            [
                first_baseline_value * 1.01,
                second_baseline_value * 1.01,
            ],
            [
                first_baseline_value * 0.99,
                second_baseline_value * 0.99,
            ],
        ],
        dtype=float,
    )

    sample_set = SampleSet(
        values=sample_values,
        parameter_names=(
            "Real parameter 1",
            "Real parameter 2",
        ),
        parameter_paths=selected_paths,
        seed=42,
        method="integration_test",
        distribution_metadata=(
            {"kind": "integration_test"},
            {"kind": "integration_test"},
        ),
    )

    sampled_models = apply_sample_set(
        baseline_model=baseline,
        sample_set=sample_set,
    )

    assert isinstance(sampled_models, tuple)
    assert len(sampled_models) == 3

    assert all(
        isinstance(model, SimulationParameters)
        for model in sampled_models
    )
    # general assertion that every non-sampled field remains unchanged
    for sampled_model in sampled_models:
        sampled_paths = collect_numeric_paths(sampled_model)

        for path, baseline_value in numeric_paths.items():
            if path not in selected_paths:
                assert sampled_paths[path] == baseline_value

    for sample_index, sampled_model in enumerate(sampled_models):
        sampled_paths = collect_numeric_paths(sampled_model)

        assert sampled_paths[selected_paths[0]] == (
            sample_values[sample_index, 0]
        )
        assert sampled_paths[selected_paths[1]] == (
            sample_values[sample_index, 1]
        )

        for path, baseline_value in numeric_paths.items():
            if path not in selected_paths:
                assert sampled_paths[path] == baseline_value

    baseline_after = collect_numeric_paths(baseline)

    assert baseline_after[selected_paths[0]] == first_baseline_value
    assert baseline_after[selected_paths[1]] == second_baseline_value

    
# def test_show_real_numeric_parameter_paths(
#     baseline_simulation_parameters: SimulationParameters,
# ):
#     paths = collect_numeric_paths(
#         baseline_simulation_parameters
#     )

#     for path, value in paths.items():
#         print(f"{path}: {value}")