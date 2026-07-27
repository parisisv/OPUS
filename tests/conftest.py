import pytest

from opus.core.parameters import (
    CoolingParameters,
    FeedParameters,
    KineticParameters,
    ReactorParameters,
    SimulationParameters,
)

@pytest.fixture
def baseline_simulation_parameters() -> SimulationParameters:
    """Return a valid deterministic OPUS parameter set."""

    return SimulationParameters(
        reactor=ReactorParameters(
            volume=2.0,
            density=1000.0,
            heat_capacity=4184.0,
            UA=500.0,
        ),
        feed=FeedParameters(
            flow_rate=0.5,
            concentration=1000.0,
            temperature=300.0,
        ),
        cooling=CoolingParameters(
            coolant_temperature=295.0,
        ),
        kinetics=KineticParameters(
            k0=2.0,
            activation_energy=0.0,
            heat_of_reaction=-50_000.0,
            gas_constant=8.314462618,
        ),
    )

    raise NotImplementedError(
        "Replace this with the valid SimulationParameters instance "
        "already used in the deterministic tests."
    )