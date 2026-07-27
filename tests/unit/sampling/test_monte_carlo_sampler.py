import numpy as np
import pytest
from opus.sampling import MonteCarloSampler, NormalDistribution, UniformDistribution, UncertainParameter, UncertaintySpecification

def make_uncertainty():
    return UncertaintySpecification(parameters=(
        UncertainParameter(name='Feed concentration',path='feed.concentration',distribution=NormalDistribution(mean=1000.0,standard_deviation=50.0)),
        UncertainParameter(name='Feed temperature',path='feed.temperature',distribution=UniformDistribution(lower=295.0,upper=305.0)),
    ))

def test_sampler_returns_expected_shape_and_metadata():
    s=MonteCarloSampler(make_uncertainty(),25,seed=42).sample()
    assert s.values.shape==(25,2)
    assert s.parameter_paths==('feed.concentration','feed.temperature')
    assert s.seed==42
    assert s.method=='monte_carlo'

def test_sampler_is_reproducible_for_same_seed():
    u=make_uncertainty()
    a=MonteCarloSampler(u,100,123).sample()
    b=MonteCarloSampler(u,100,123).sample()
    np.testing.assert_array_equal(a.values,b.values)

def test_different_seeds_produce_different_samples():
    u=make_uncertainty()
    assert not np.array_equal(MonteCarloSampler(u, 100, 1).sample().values,MonteCarloSampler(u,100,2).sample().values)

@pytest.mark.parametrize('n',[0,-1,True])
def test_sampler_rejects_invalid_sample_count(n):
    with pytest.raises(ValueError): 
        MonteCarloSampler(make_uncertainty(),n)

def test_sampler_rejects_non_integer_sample_count():
    with pytest.raises(TypeError):
        MonteCarloSampler(make_uncertainty(), 10.5)
