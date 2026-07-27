"""Structured sampling results."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd

@dataclass(frozen=True, slots=True)
class SampleSet:
    values: np.ndarray
    parameter_names: tuple[str, ...]
    parameter_paths: tuple[str, ...]
    seed: int | None
    method: str
    distribution_metadata: tuple[dict[str, Any], ...]
    def __post_init__(self) -> None:
        values=np.asarray(self.values, dtype=float)
        if values.ndim != 2:
            raise ValueError("values must be a two-dimensional array")
        if values.shape[0] < 1:
            raise ValueError("SampleSet must contain at least one sample")
        if values.shape[1] != len(self.parameter_paths):
            raise ValueError("number of value columns must match parameter_paths")
        if len(self.parameter_names) != len(self.parameter_paths):
            raise ValueError("parameter_names and parameter_paths must have equal length")
        if len(set(self.parameter_paths)) != len(self.parameter_paths):
            raise ValueError("parameter_paths must be unique")
        if len(self.distribution_metadata) != len(self.parameter_paths):
            raise ValueError("distribution_metadata must match the number of parameters")
        if not np.isfinite(values).all():
            raise ValueError("values must contain only finite numbers")
        immutable=values.copy()
        immutable.setflags(write=False)
        object.__setattr__(self, 'values', immutable)
    @property
    def number_of_samples(self) -> int: return self.values.shape[0]
    @property
    def number_of_parameters(self) -> int: return self.values.shape[1]
    def __len__(self) -> int: return self.number_of_samples
    def __getitem__(self, index: int) -> dict[str, float]:
        return {p: float(v) for p,v in zip(self.parameter_paths, self.values[index], strict=True)}
    def to_dataframe(self, include_sample_id: bool=True) -> pd.DataFrame:
        frame=pd.DataFrame(self.values.copy(), columns=self.parameter_paths)
        if include_sample_id:
            frame.insert(0, 'sample_id', np.arange(len(self), dtype=int))
        return frame
