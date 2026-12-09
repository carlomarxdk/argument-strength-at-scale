"""
Relevance metrics for evaluating the relevance of evidence to a query. Each metric
implements a compute method that takes in the raw evidence (forward and backward scores,
null distribution) and returns a single float relevance score.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from scores import Evidence


class NullAggregation(StrEnum):
    """Defines how to aggregate the null distribution of PTP(X | Y')
    for Y' ≠ Y when computing relevance metrics.
    """

    MEAN = "mean"
    GMEAN = "gmean"
    MEDIAN = "median"
    MAX = "max"


class RelevanceMetric(ABC):
    """Abstract base class for relevance metrics. Each metric must implement the
    compute method, which takes in the evidence (forward and backward scores,
    null distribution) and returns a single float relevance score. The name property
    is used for logging and output purposes.
    """

    _name: str
    aggregation: NullAggregation | None = None

    @property
    def name(self) -> str:
        if self.aggregation:
            return f"{self._name}_{self.aggregation.value}"
        return self._name

    @abstractmethod
    def compute(self, evidence: Evidence) -> float:
        pass


@dataclass
class BayesFactor(RelevanceMetric):
    aggregation: NullAggregation = NullAggregation.MEAN  # type: ignore
    _name: str = "bayes_factor"

    def compute(self, evidence: Evidence) -> float:
        baseline = getattr(evidence.null_distribution, self.aggregation.value)
        return safe_bayes_factor(evidence.backward.ptp, baseline)


@dataclass
class RiskDifference(RelevanceMetric):
    aggregation: NullAggregation = NullAggregation.MEAN  # type: ignore
    _name: str = "risk_diff"

    def compute(self, evidence: Evidence) -> float:
        baseline: float = getattr(evidence.null_distribution, self.aggregation.value)
        return evidence.backward.ptp - baseline  # type: ignore


def safe_bayes_factor(
    target: float | np.ndarray,
    baseline: float | np.ndarray,
    eps: float = 1e-16,
) -> float:
    """
    Compute (target - baseline) / (target + baseline) safely with NumPy only.
    Args:
        target (float | np.ndarray): The target PTP (e.g., P(X|Y)).
        baseline (float | np.ndarray): The baseline PTP (e.g., mean of P(X|Y') for Y' ≠ Y).
        eps (float): Minimum absolute value for the denominator to avoid instability.
    Returns:
        float: The computed Bayes factor.

    Notes:
    - Preserves the sign of the denominator (no abs-trick).
    - Returns 0 where |target+baseline| <= eps or where denominator is NaN/Inf.

    """

    if not (np.isfinite(target) and np.isfinite(baseline)):
        return np.nan
    den = target + baseline
    if abs(den) <= eps:
        return 0.0
    return float((target - baseline) / den)
