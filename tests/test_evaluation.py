import math

import pytest

from src.evaluation import (
    average_precision_at_k,
    ndcg_at_k,
    precision_at_k,
    rank_gain,
    ranking_metrics_at_k,
    recall_at_k,
    weighted_rank_fusion,
)


def test_metrics_for_known_ranking():
    recommended = ["a", "b", "c"]
    relevant = {"b", "c"}

    assert precision_at_k(recommended, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(recommended, relevant, 3) == pytest.approx(1.0)
    assert average_precision_at_k(recommended, relevant, 3) == pytest.approx(7 / 12)

    expected_ndcg = (
        (1 / math.log2(3)) + (1 / math.log2(4))
    ) / (
        1 + (1 / math.log2(3))
    )
    assert ndcg_at_k(recommended, relevant, 3) == pytest.approx(expected_ndcg)


def test_metrics_handle_empty_inputs():
    assert precision_at_k([], {"a"}, 5) == 0.0
    assert recall_at_k(["a"], set(), 5) == 0.0
    assert average_precision_at_k(["a"], set(), 5) == 0.0
    assert ndcg_at_k(["a"], set(), 5) == 0.0


def test_precision_uses_returned_list_length():
    # A short list should not be penalized for positions the recommender did
    # not return; the number of returned recommendations is the denominator.
    assert precision_at_k(["a"], {"a"}, 5) == 1.0


def test_ranking_metrics_bundle():
    result = ranking_metrics_at_k(["x", "y"], {"y"}, 2)
    assert set(result) == {"Precision@K", "Recall@K", "MAP@K", "NDCG@K"}
    assert result["Recall@K"] == pytest.approx(1.0)


def test_weighted_rank_fusion_is_deterministic_and_filters_history():
    lists = {
        "als": ["a", "b", "c"],
        "content": ["b", "d", "a"],
    }
    fused = weighted_rank_fusion(
        lists,
        {"als": 0.5, "content": 0.5},
        k=3,
        excluded_items={"c"},
    )
    assert fused[0] == "a" or fused[0] == "b"
    assert len(fused) == 3
    assert "c" not in fused


def test_invalid_k_and_weights_raise():
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)
    with pytest.raises(ValueError):
        weighted_rank_fusion({"m": ["a"]}, {"m": -0.1})
    with pytest.raises(ValueError):
        rank_gain(0)
