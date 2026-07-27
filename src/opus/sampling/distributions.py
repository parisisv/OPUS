"""Probability distributions used by the OPUS sampling framework."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Annotated, Literal, Union
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

class ProbabilityDistribution(BaseModel, ABC):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: str
    @abstractmethod
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Generate ``size`` random samples using the supplied generator."""

class UniformDistribution(ProbabilityDistribution):
    kind: Literal["uniform"] = "uniform"
    lower: float
    upper: float
    @model_validator(mode="after")
    def validate_bounds(self) -> "UniformDistribution":
        if self.lower >= self.upper:
            raise ValueError("lower must be less than upper")
        return self
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.uniform(self.lower, self.upper, size=size)

class NormalDistribution(ProbabilityDistribution):
    kind: Literal["normal"] = "normal"
    mean: float
    standard_deviation: float = Field(gt=0.0)
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.normal(self.mean, self.standard_deviation, size=size)

class LognormalDistribution(ProbabilityDistribution):
    """Lognormal distribution parameterized in log space."""
    kind: Literal["lognormal"] = "lognormal"
    log_mean: float
    log_standard_deviation: float = Field(gt=0.0)
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.lognormal(self.log_mean, self.log_standard_deviation, size=size)

class TriangularDistribution(ProbabilityDistribution):
    kind: Literal["triangular"] = "triangular"
    lower: float
    mode: float
    upper: float
    @model_validator(mode="after")
    def validate_bounds(self) -> "TriangularDistribution":
        if self.lower >= self.upper:
            raise ValueError("lower must be less than upper")
        if not self.lower <= self.mode <= self.upper:
            raise ValueError("mode must lie between lower and upper")
        return self
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.triangular(self.lower, self.mode, self.upper, size=size)

Distribution = Annotated[
    Union[UniformDistribution, NormalDistribution, LognormalDistribution, TriangularDistribution],
    Field(discriminator="kind"),
]
