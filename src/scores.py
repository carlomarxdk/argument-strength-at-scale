"""
Data structures for storing and aggregating scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import gmean

# -----------------------------------------------------
# Classes for storing and aggregating conditional scores
# ------------------------------------------------------


@dataclass
class Evidence:
    """
    All the raw evidence needed to compute any relevance metric.
    Separates collection from computation.

    Args:
        condition (str): statement X
        outcome (str): statement Y
        forward (ConditionalScores): PTP(Y | X)
        backward (ConditionalScores): PTP(X | Y)
        null_distribution (BaselineDistribution):  {PTP(X | Y')} for Y' ≠ Y (contains both scores and which Y' were sampled)
        stmt_id (str | None): Source dataset's stable statement id (e.g.
            PopQAQuadrantLoader's content hash), when the dataset provides one.
    """

    condition: str
    outcome: str

    forward: ConditionalScores
    backward: ConditionalScores
    null_distribution: BaselineDistribution
    stmt_id: str | None = None


@dataclass
class ConditionalScores:
    """
    Holds PTP/log-odds/prob for one direction of conditioning.

    Attributes:
        prob:       Joint conditional probability P(value | context)
        log_prob:   Log of prob (numerically stable)
        perplexity: Geometric mean of inverse token probabilities
        ptp:        Per-token probability (1 / perplexity); length-invariant summary
        num_tokens: Number of tokens in the value
    """

    prob: float
    log_prob: float
    perplexity: float
    ptp: float
    num_tokens: int

    # ------------------------------------------------------------------
    # Aggregation helpers
    # ------------------------------------------------------------------

    @classmethod
    def mean(cls, scores: list[ConditionalScores]) -> ConditionalScores:
        _check_nonempty(scores)
        return cls(
            prob=float(np.mean([s.prob for s in scores])),
            log_prob=float(np.mean([s.log_prob for s in scores])),
            perplexity=float(np.mean([s.perplexity for s in scores])),
            ptp=float(np.mean([s.ptp for s in scores])),
            num_tokens=int(max(s.num_tokens for s in scores)),
        )

    @classmethod
    def gmean(cls, scores: list[ConditionalScores]) -> ConditionalScores:
        """Geometric mean is more appropriate for probabilities, especially if they vary widely.
        Args:
            scores: List of ConditionalScores to aggregate.
        Returns:
            A new ConditionalScores instance where prob, perplexity, and ptp are aggregated using geometric mean,
            while log_prob is aggregated using arithmetic mean (since log of geometric mean is arithmetic mean of logs).
        """
        _check_nonempty(scores)
        log_probs = [s.log_prob for s in scores]
        return cls(
            prob=float(np.exp(np.mean(log_probs))),
            log_prob=float(np.mean(log_probs)),
            perplexity=float(gmean([s.perplexity for s in scores])),
            ptp=float(gmean([s.ptp for s in scores])),
            num_tokens=int(max(s.num_tokens for s in scores)),
        )

    @classmethod
    def max(cls, scores: list[ConditionalScores]) -> ConditionalScores:
        """Element-wise maximum over a list of scores.
        For probabilities, this captures the "best-case" scenario across samples.
        Args:
            scores: List of ConditionalScores to aggregate.
        Returns:
            A new ConditionalScores instance where each attribute is
            the maximum across the input scores.
        """
        _check_nonempty(scores)
        return cls(
            prob=max(s.prob for s in scores),
            log_prob=max(s.log_prob for s in scores),
            perplexity=max(s.perplexity for s in scores),
            ptp=max(s.ptp for s in scores),
            num_tokens=int(max(s.num_tokens for s in scores)),
        )


@dataclass
class BaselineDistribution:
    """
    Holds the sampled distribution of PTP(X | Y') where Y' ≠ Y.
    This is the null/reference distribution for relevance metrics.

    The raw samples are kept so that aggregation (mean, gmean, max)
    stays a downstream choice instead of being fixed at collection.

    Attributes:
        samples: List of ConditionalScores for each sampled Y' (i.e., PTP(X | Y'_i) for each Y'_i).
        sampled_outcomes: The specific Y' values that were sampled.
    """

    samples: list[ConditionalScores]  # raw PTP(X | Y'_i) for each sampled Y'_i
    sampled_outcomes: list[str]  # which Y' values were sampled

    def __post_init__(self) -> None:
        # Compute once, reuse across all properties
        self._ptp = np.array([s.ptp for s in self.samples])

    @property
    def mean(self) -> float:
        return float(np.mean(self._ptp))

    @property
    def gmean(self) -> float:
        return float(np.exp(np.mean(np.log(np.clip(self._ptp, 1e-300, None)))))

    @property
    def median(self) -> float:
        return float(np.median(self._ptp))

    @property
    def max(self) -> float:
        return float(np.max(self._ptp))

    @property
    def std(self) -> float:
        return float(np.std(self._ptp))

    def quantile(self, q: float) -> float:
        return float(np.quantile(self._ptp, q))


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _check_nonempty(scores: list[ConditionalScores]) -> None:
    if not scores:
        raise ValueError("Cannot aggregate an empty list of ConditionalScores.")
