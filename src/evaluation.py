"""Evaluation and rank-fusion utilities shared by project experiments.

These functions operate on article identifiers and do not depend on the
H&M dataset, making their behaviour straightforward to unit test.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def precision_at_k(recommended: Sequence[Any], relevant: set[Any], k: int) -> float:
    """Return precision among the items actually returned, up to k."""
    if k <= 0:
        raise ValueError("k must be a positive integer")
    top_items = list(recommended[:k])
    if not top_items:
        return 0.0
    return sum(item in relevant for item in top_items) / len(top_items)


def recall_at_k(recommended: Sequence[Any], relevant: set[Any], k: int) -> float:
    """Return the fraction of relevant items retrieved in the first k."""
    if k <= 0:
        raise ValueError("k must be a positive integer")
    if not relevant:
        return 0.0
    return sum(item in relevant for item in recommended[:k]) / len(relevant)


def average_precision_at_k(
    recommended: Sequence[Any], relevant: set[Any], k: int
) -> float:
    """Return average precision at k with the standard min(|R|, k) divisor."""
    if k <= 0:
        raise ValueError("k must be a positive integer")
    if not relevant:
        return 0.0

    hits = 0
    precision_sum = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            precision_sum += hits / rank

    return precision_sum / min(len(relevant), k)


def ndcg_at_k(
    recommended: Sequence[Any], relevant: set[Any], k: int
) -> float:
    """Return binary-relevance NDCG at k."""
    if k <= 0:
        raise ValueError("k must be a positive integer")
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0

    dcg = sum(
        1.0 / __import__("math").log2(rank + 1)
        for rank, item in enumerate(recommended[:k], start=1)
        if item in relevant
    )
    idcg = sum(
        1.0 / __import__("math").log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    return dcg / idcg


def ranking_metrics_at_k(
    recommended: Sequence[Any], relevant: set[Any], k: int
) -> dict[str, float]:
    """Return the four ranking metrics used throughout the notebooks."""
    return {
        "Precision@K": precision_at_k(recommended, relevant, k),
        "Recall@K": recall_at_k(recommended, relevant, k),
        "MAP@K": average_precision_at_k(recommended, relevant, k),
        "NDCG@K": ndcg_at_k(recommended, relevant, k),
    }


def rank_gain(rank: int) -> float:
    """Convert a one-based recommendation rank into a comparable gain."""
    if rank < 1:
        raise ValueError("rank must be one-based and greater than zero")
    import math

    return 1.0 / math.log2(rank + 1.0)


def weighted_rank_fusion(
    recommendation_lists: Mapping[str, Sequence[Any]],
    weights: Mapping[str, float],
    k: int = 12,
    excluded_items: set[Any] | None = None,
) -> list[Any]:
    """Fuse ranked recommendation lists using weighted logarithmic rank gain.

    The component lists are assumed to be pre-filtered for each customer.
    Missing component lists contribute no score. Ties are broken by the
    string form of the item identifier for deterministic output.
    """
    if k <= 0:
        raise ValueError("k must be a positive integer")
    if any(weight < 0 for weight in weights.values()):
        raise ValueError("weights must be non-negative")

    excluded = excluded_items or set()
    scores: dict[Any, float] = {}
    for model_name, weight in weights.items():
        if weight == 0:
            continue
        for rank, item in enumerate(recommendation_lists.get(model_name, ()), start=1):
            if item in excluded:
                continue
            scores[item] = scores.get(item, 0.0) + float(weight) * rank_gain(rank)

    ordered = sorted(scores, key=lambda item: (-scores[item], str(item)))
    return ordered[:k]
