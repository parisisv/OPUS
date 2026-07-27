import numpy as np
import pytest
from pydantic import ValidationError
from opus.sampling import LognormalDistribution, NormalDistribution, TriangularDistribution, UniformDistribution

@pytest.mark.parametrize(('distribution','lower','upper'),[
    (UniformDistribution(lower=1.0, upper=2.0),1.0,2.0),
    (TriangularDistribution(lower=1.0, mode=1.5, upper=2.0),1.0,2.0),
])
def test_bounded_distributions_respect_bounds(distribution, lower, upper):
    values=distribution.sample(np.random.default_rng(42),1000)
    assert values.shape==(1000,)
    assert np.isfinite(values).all()
    assert np.all(values>=lower)
    assert np.all(values<=upper)

@pytest.mark.parametrize('distribution',[
    NormalDistribution(mean=5.0, standard_deviation=1.0),
    LognormalDistribution(log_mean=0.0, log_standard_deviation=0.5),
])
def test_unbounded_distributions_return_finite_values(distribution):
    values=distribution.sample(np.random.default_rng(42),1000)
    assert values.shape==(1000,)
    assert np.isfinite(values).all()

def test_distribution_sampling_is_reproducible():
    d=NormalDistribution(mean=10.0, standard_deviation=2.0)
    np.testing.assert_array_equal(d.sample(np.random.default_rng(123),20), d.sample(np.random.default_rng(123),20))

@pytest.mark.parametrize(('cls','kwargs'),[
    (UniformDistribution,{'lower':2.0,'upper':1.0}),
    (NormalDistribution,{'mean':0.0,'standard_deviation':0.0}),
    (LognormalDistribution,{'log_mean':0.0,'log_standard_deviation':-1.0}),
    (TriangularDistribution,{'lower':0.0,'mode':2.0,'upper':1.0}),
])
def test_invalid_distribution_parameters_are_rejected(cls, kwargs):
    with pytest.raises(ValidationError):
        cls(**kwargs)

def test_lognormal_samples_are_positive():
    values=LognormalDistribution(log_mean=0.0, log_standard_deviation=0.5).sample(np.random.default_rng(42),1000)
    assert np.all(values>0.0)
