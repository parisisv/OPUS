from pydantic import BaseModel, ConfigDict

from opus.sampling import (
    MonteCarloSampler,
    NormalDistribution,
    UniformDistribution,
    UncertainParameter,
    UncertaintySpecification,
    apply_sample_set,
)


class FeedParameters(BaseModel):
    model_config = ConfigDict(frozen=True)

    concentration: float
    temperature: float


class KineticParameters(BaseModel):
    model_config = ConfigDict(frozen=True)

    activation_energy: float
    pre_exponential_factor: float


class SimulationParameters(BaseModel):
    model_config = ConfigDict(frozen=True)

    feed: FeedParameters
    kinetics: KineticParameters
    reactor_volume: float


def test_model_independent_sampling_workflow():
    baseline = SimulationParameters(
        feed=FeedParameters(
            concentration=1000.0,
            temperature=300.0,
        ),
        kinetics=KineticParameters(
            activation_energy=50_000.0,
            pre_exponential_factor=1.0e6,
        ),
        reactor_volume=10.0,
    )

    uncertainty = UncertaintySpecification(
        parameters=(
            UncertainParameter(
                name="Feed concentration",
                path="feed.concentration",
                distribution=NormalDistribution(
                    mean=1000.0,
                    standard_deviation=50.0,
                ),
            ),
            UncertainParameter(
                name="Activation energy",
                path="kinetics.activation_energy",
                distribution=UniformDistribution(
                    lower=48_000.0,
                    upper=52_000.0,
                ),
            ),
        )
    )

    sample_set = MonteCarloSampler(
        uncertainty=uncertainty,
        number_of_samples=20,
        seed=42,
    ).sample()

    sampled_models = apply_sample_set(
        baseline_model=baseline,
        sample_set=sample_set,
    )

    assert isinstance(sampled_models, tuple)
    assert len(sampled_models) == 20

    assert all(
        isinstance(model, SimulationParameters)
        for model in sampled_models
    )

    for index, model in enumerate(sampled_models):
        sampled_values = sample_set[index]

        assert (
            model.feed.concentration
            == sampled_values["feed.concentration"]
        )
        assert (
            model.kinetics.activation_energy
            == sampled_values["kinetics.activation_energy"]
        )

        assert model.feed.temperature == baseline.feed.temperature
        assert (
            model.kinetics.pre_exponential_factor
            == baseline.kinetics.pre_exponential_factor
        )
        assert model.reactor_volume == baseline.reactor_volume

    assert baseline.feed.concentration == 1000.0
    assert baseline.kinetics.activation_energy == 50_000.0