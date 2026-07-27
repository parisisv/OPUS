import numpy as np
import pandas as pd
import pytest
from opus.sampling import SampleSet

def make_sample_set():
    return SampleSet(values=np.array([[1000.0,300.0],[1050.0,302.0]]),parameter_names=('Feed concentration','Feed temperature'),parameter_paths=('feed.concentration','feed.temperature'),seed=42,method='monte_carlo',distribution_metadata=({'kind':'normal'},{'kind':'uniform'}))

def test_sample_set_properties():
    s=make_sample_set()
    assert len(s)==2
    assert s.number_of_samples==2
    assert s.number_of_parameters==2

def test_sample_set_indexing_returns_path_value_mapping():
    assert make_sample_set()[1]=={'feed.concentration':1050.0,'feed.temperature':302.0}

def test_sample_set_to_dataframe():
    f=make_sample_set().to_dataframe()
    assert isinstance(f,pd.DataFrame)
    assert list(f.columns)==['sample_id','feed.concentration','feed.temperature']
    assert f.loc[1,'feed.concentration']==1050.0

def test_sample_values_are_read_only():
    with pytest.raises(ValueError):
        make_sample_set().values[0,0]=0.0

def test_sample_set_rejects_inconsistent_dimensions():
    with pytest.raises(ValueError):
        SampleSet(values=np.ones((2,2)),parameter_names=('Only one',),parameter_paths=('first','second'),seed=None,method='monte_carlo',distribution_metadata=({'kind':'normal'},{'kind':'normal'}))
