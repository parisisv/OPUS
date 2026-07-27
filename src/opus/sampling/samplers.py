"""Sampling algorithms."""
from __future__ import annotations
import numpy as np
from .parameters import UncertaintySpecification
from .results import SampleSet

class MonteCarloSampler:
    method='monte_carlo'
    def __init__(self, uncertainty: UncertaintySpecification, number_of_samples: int, seed: int|None=None) -> None:
        if isinstance(number_of_samples, bool) or number_of_samples < 1:
            raise ValueError("number_of_samples must be a positive integer")
        if not isinstance(number_of_samples, int):
            raise TypeError("number_of_samples must be an integer")
        if seed is not None and not isinstance(seed, int):
            raise TypeError("seed must be an integer or None")
        self.uncertainty=uncertainty
        self.number_of_samples=number_of_samples
        self.seed=seed
    def sample(self) -> SampleSet:
        rng=np.random.default_rng(self.seed)
        columns=[p.distribution.sample(rng, self.number_of_samples) for p in self.uncertainty.parameters]
        return SampleSet(
            values=np.column_stack(columns),
            parameter_names=self.uncertainty.names,
            parameter_paths=self.uncertainty.paths,
            seed=self.seed,
            method=self.method,
            distribution_metadata=tuple(p.distribution.model_dump(mode='python') for p in self.uncertainty.parameters),
        )
