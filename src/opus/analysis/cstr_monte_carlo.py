"""Monte Carlo output extraction for the OPUS CSTR model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .monte_carlo_outputs import ScalarMetric


if TYPE_CHECKING:
    from opus.runners import CSTRRunResult


@dataclass(frozen=True, slots=True)
class CSTRMetricExtractor:
    """Extract scalar engineering metrics from a CSTR run result."""

    def extract(
        self,
        output: CSTRRunResult,
    ) -> dict[str, ScalarMetric]:
        """Return scalar CSTR performance metrics."""

        metrics = output.performance_metrics

        return {
            "residence_time": metrics.residence_time,
            "simulated_residence_times": (
                metrics.simulated_residence_times
            ),
            "initial_concentration": (
                metrics.initial_concentration
            ),
            "final_concentration": (
                metrics.final_concentration
            ),
            "feed_concentration": (
                metrics.feed_concentration
            ),
            "final_conversion": (
                metrics.final_conversion
            ),
            "initial_temperature": (
                metrics.initial_temperature
            ),
            "final_temperature": (
                metrics.final_temperature
            ),
            "minimum_temperature": (
                metrics.minimum_temperature
            ),
            "maximum_temperature": (
                metrics.maximum_temperature
            ),
            "time_of_maximum_temperature": (
                metrics.time_of_maximum_temperature
            ),
            "final_reaction_rate": (
                metrics.final_reaction_rate
            ),
            "final_reactant_consumption_rate": (
                metrics.final_reactant_consumption_rate
            ),
            "final_reaction_heat_rate": (
                metrics.final_reaction_heat_rate
            ),
            "maximum_reaction_heat_rate": (
                metrics.maximum_reaction_heat_rate
            ),
            "final_cooling_duty": (
                metrics.final_cooling_duty
            ),
            "peak_cooling_duty": (
                metrics.peak_cooling_duty
            ),
            "final_concentration_derivative": (
                metrics.final_concentration_derivative
            ),
            "final_temperature_derivative": (
                metrics.final_temperature_derivative
            ),
            "concentration_balance_residual": (
                metrics.concentration_balance_residual
            ),
            "energy_balance_residual": (
                metrics.energy_balance_residual
            ),
            "is_steady_state": (
                metrics.is_steady_state
            ),
        }