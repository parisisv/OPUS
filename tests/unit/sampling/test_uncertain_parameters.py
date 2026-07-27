import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from opus.sampling import (
    NormalDistribution,
    ParameterPathError,
    SampleApplicationError,
    SampleSet,
    UncertainParameter,
    UncertaintySpecification,
    apply_sample,
    apply_sample_set,
)

class Feed(BaseModel):
    model_config=ConfigDict(frozen=True)
    concentration: float
    temperature: float
class BaselineParameters(BaseModel):
    model_config=ConfigDict(frozen=True)
    feed: Feed
    volume: float

def make_parameter(name,path):
    return UncertainParameter(name=name,path=path,distribution=NormalDistribution(mean=1.0,standard_deviation=0.1))

def test_uncertain_parameter_serializes_distribution():
    payload=make_parameter('Feed concentration','feed.concentration').model_dump()
    assert payload['path']=='feed.concentration'
    assert payload['distribution']['kind']=='normal'

def test_uncertain_parameter_rejects_invalid_path():
    with pytest.raises(ValidationError):
        make_parameter('Invalid','feed..concentration')

def test_specification_rejects_duplicate_names():
    with pytest.raises(ValidationError):
        UncertaintySpecification(parameters=(make_parameter('Duplicate','feed.concentration'),make_parameter('Duplicate','feed.temperature')))

def test_specification_rejects_duplicate_paths():
    with pytest.raises(ValidationError):
        UncertaintySpecification(parameters=(make_parameter('First','feed.concentration'),make_parameter('Second','feed.concentration')))

def test_apply_sample_updates_nested_fields_without_mutating_baseline():
    baseline=BaselineParameters(feed=Feed(concentration=1000.0,temperature=300.0),volume=10.0)
    updated=apply_sample(baseline,{'feed.concentration':1050.0,'volume':12.0})
    assert updated.feed.concentration==1050.0
    assert updated.feed.temperature==300.0
    assert updated.volume==12.0
    assert baseline.feed.concentration==1000.0
    assert baseline.volume==10.0

def test_apply_sample_rejects_unknown_path():
    baseline=BaselineParameters(feed=Feed(concentration=1000.0,temperature=300.0),volume=10.0)
    with pytest.raises(ParameterPathError):
        apply_sample(baseline,{'feed.pressure':1.0})

def test_apply_sample_preserves_pydantic_validation():
    class PositiveParameters(BaseModel):
        value: float = Field(gt=0.0)
    with pytest.raises(ValidationError):
        apply_sample(PositiveParameters(value=1.0),{'value':-1.0})

def make_sample_set(
    values: np.ndarray | None = None,
) -> SampleSet:
    """Create a two-parameter sample set for application tests."""

    if values is None:
        values = np.array(
            [
                [950.0, 9.0],
                [1000.0, 10.0],
                [1050.0, 11.0],
            ]
        )

    return SampleSet(
        values=values,
        parameter_names=(
            "Feed concentration",
            "Reactor volume",
        ),
        parameter_paths=(
            "feed.concentration",
            "volume",
        ),
        seed=42,
        method="monte_carlo",
        distribution_metadata=(
            {
                "kind": "normal",
                "mean": 1000.0,
                "standard_deviation": 50.0,
            },
            {
                "kind": "normal",
                "mean": 10.0,
                "standard_deviation": 1.0,
            },
        ),
    )


def test_apply_sample_set_returns_one_model_per_sample():
    baseline = BaselineParameters(
        feed=Feed(
            concentration=1000.0,
            temperature=300.0,
        ),
        volume=10.0,
    )

    sample_set = make_sample_set()

    applied_models = apply_sample_set(
        baseline_model=baseline,
        sample_set=sample_set,
    )

    assert isinstance(applied_models, tuple)
    assert len(applied_models) == 3

    assert all(
        isinstance(model, BaselineParameters)
        for model in applied_models
    )


def test_apply_sample_set_preserves_sample_order():
    baseline = BaselineParameters(
        feed=Feed(
            concentration=1000.0,
            temperature=300.0,
        ),
        volume=10.0,
    )

    sample_set = make_sample_set()

    applied_models = apply_sample_set(
        baseline_model=baseline,
        sample_set=sample_set,
    )

    assert [
        model.feed.concentration
        for model in applied_models
    ] == [
        950.0,
        1000.0,
        1050.0,
    ]

    assert [
        model.volume
        for model in applied_models
    ] == [
        9.0,
        10.0,
        11.0,
    ]


def test_apply_sample_set_preserves_non_sampled_fields():
    baseline = BaselineParameters(
        feed=Feed(
            concentration=1000.0,
            temperature=300.0,
        ),
        volume=10.0,
    )

    applied_models = apply_sample_set(
        baseline_model=baseline,
        sample_set=make_sample_set(),
    )

    assert all(
        model.feed.temperature == 300.0
        for model in applied_models
    )


def test_apply_sample_set_does_not_mutate_baseline():
    baseline = BaselineParameters(
        feed=Feed(
            concentration=1000.0,
            temperature=300.0,
        ),
        volume=10.0,
    )

    apply_sample_set(
        baseline_model=baseline,
        sample_set=make_sample_set(),
    )

    assert baseline.feed.concentration == 1000.0
    assert baseline.feed.temperature == 300.0
    assert baseline.volume == 10.0


def test_apply_sample_set_creates_independent_models():
    baseline = BaselineParameters(
        feed=Feed(
            concentration=1000.0,
            temperature=300.0,
        ),
        volume=10.0,
    )

    applied_models = apply_sample_set(
        baseline_model=baseline,
        sample_set=make_sample_set(),
    )

    assert applied_models[0] is not baseline
    assert applied_models[1] is not baseline
    assert applied_models[2] is not baseline

    assert applied_models[0] is not applied_models[1]
    assert applied_models[1] is not applied_models[2]


def test_apply_sample_set_reports_failed_sample_index():
    class PositiveFeed(BaseModel):
        model_config = ConfigDict(frozen=True)

        concentration: float = Field(gt=0.0)


    class PositiveParameters(BaseModel):
        model_config = ConfigDict(frozen=True)

        feed: PositiveFeed


    baseline = PositiveParameters(
        feed=PositiveFeed(concentration=1000.0)
    )

    sample_set = SampleSet(
        values=np.array(
            [
                [900.0],
                [-10.0],
                [1100.0],
            ]
        ),
        parameter_names=("Feed concentration",),
        parameter_paths=("feed.concentration",),
        seed=42,
        method="monte_carlo",
        distribution_metadata=(
            {
                "kind": "normal",
                "mean": 1000.0,
                "standard_deviation": 50.0,
            },
        ),
    )

    with pytest.raises(
        SampleApplicationError,
        match="Failed to apply sample 1",
    ) as error_info:
        apply_sample_set(
            baseline_model=baseline,
            sample_set=sample_set,
        )

    assert error_info.value.sample_index == 1
    assert isinstance(
        error_info.value.original_error,
        ValidationError,
    )


def test_apply_sample_set_wraps_parameter_path_error():
    baseline = BaselineParameters(
        feed=Feed(
            concentration=1000.0,
            temperature=300.0,
        ),
        volume=10.0,
    )

    sample_set = SampleSet(
        values=np.array([[5.0]]),
        parameter_names=("Unknown parameter",),
        parameter_paths=("feed.pressure",),
        seed=42,
        method="monte_carlo",
        distribution_metadata=(
            {
                "kind": "normal",
                "mean": 5.0,
                "standard_deviation": 1.0,
            },
        ),
    )

    with pytest.raises(
        SampleApplicationError,
        match="Failed to apply sample 0",
    ) as error_info:
        apply_sample_set(
            baseline_model=baseline,
            sample_set=sample_set,
        )

    assert error_info.value.sample_index == 0
    assert isinstance(
        error_info.value.original_error,
        ParameterPathError,
    )


def test_apply_sample_set_rejects_non_sample_set():
    baseline = BaselineParameters(
        feed=Feed(
            concentration=1000.0,
            temperature=300.0,
        ),
        volume=10.0,
    )

    with pytest.raises(
        TypeError,
        match="sample_set must be a SampleSet instance",
    ):
        apply_sample_set(
            baseline_model=baseline,
            sample_set={"feed.concentration": 1000.0},
        )