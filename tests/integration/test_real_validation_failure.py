import pytest
import numpy as np
from opus.core.parameters import SimulationParameters
from opus.sampling import (
    SampleApplicationError,
    SampleSet,
    apply_sample_set,
)


def test_real_simulation_parameter_validation_is_preserved(
    baseline_simulation_parameters: SimulationParameters,
):
    invalid_path = "actual.path.to.strictly_positive.parameter"

    sample_set = SampleSet(
        values=np.array([[-1.0]]),
        parameter_names=("Invalid real parameter",),
        parameter_paths=(invalid_path,),
        seed=42,
        method="integration_test",
        distribution_metadata=(
            {"kind": "integration_test"},
        ),
    )

    with pytest.raises(
        SampleApplicationError,
        match="Failed to apply sample 0",
    ) as error_info:
        apply_sample_set(
            baseline_model=baseline_simulation_parameters,
            sample_set=sample_set,
        )

    assert error_info.value.sample_index == 0