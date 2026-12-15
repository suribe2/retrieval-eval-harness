"""Tests for metrics.py. Every expected value is worked out by hand in a comment,
so if a test fails you can redo the arithmetic on paper and compare."""

import math

import pytest

from metrics import dcg_at_k, ndcg_at_k, recall_at_k, reciprocal_rank

# Shared example used by several tests:
#   rank:      1     2     3     4
RETRIEVED = ["d3", "d1", "d7", "d2"]
RELEVANT = {"d1", "d2"}


# ---------- recall_at_k ----------

def test_recall_top1_misses():
    # top 1 = [d3] -> 0 of 2 relevant found -> 0 / 2
    assert recall_at_k(RETRIEVED, RELEVANT, 1) == 0.0


def test_recall_top2_finds_one():
    # top 2 = [d3, d1] -> found d1 -> 1 / 2
    assert recall_at_k(RETRIEVED, RELEVANT, 2) == 0.5


def test_recall_top4_finds_both():
    # top 4 = everything -> found d1 and d2 -> 2 / 2
    assert recall_at_k(RETRIEVED, RELEVANT, 4) == 1.0


def test_recall_k_bigger_than_list():
    # asking for top 10 of a 4-item list must not crash -> still 2 / 2
    assert recall_at_k(RETRIEVED, RELEVANT, 10) == 1.0


def test_recall_divides_by_relevant_not_k():
    # 3 relevant docs, top 2 = [d1, d2] finds 2 of them -> 2 / 3, NOT 2 / 2
    assert recall_at_k(["d1", "d2", "d9"], {"d1", "d2", "d3"}, 2) == pytest.approx(2 / 3)


def test_recall_empty_relevant_is_zero():
    assert recall_at_k(RETRIEVED, set(), 3) == 0.0


def test_recall_empty_retrieved_is_zero():
    assert recall_at_k([], RELEVANT, 3) == 0.0


# ---------- reciprocal_rank ----------

def test_rr_first_hit_at_rank_1():
    assert reciprocal_rank(["d1", "d3"], {"d1"}) == 1.0


def test_rr_first_hit_at_rank_2():
    # d1 is at rank 2 (position 1) -> 1 / 2
    assert reciprocal_rank(RETRIEVED, RELEVANT) == 0.5


def test_rr_only_first_hit_counts():
    # relevant at ranks 3 and 4 -> only rank 3 matters -> 1 / 3
    assert reciprocal_rank(["a", "b", "c", "d"], {"c", "d"}) == pytest.approx(1 / 3)


def test_rr_no_hit_is_zero():
    assert reciprocal_rank(["d3", "d7"], {"d1"}) == 0.0


def test_rr_empty_list_is_zero():
    assert reciprocal_rank([], {"d1"}) == 0.0


# ---------- dcg_at_k ----------

def test_dcg_single_hit_at_rank_1():
    # 1 / log2(1 + 1) = 1 / 1 = 1.0
    assert dcg_at_k(["d1"], {"d1"}, 1) == pytest.approx(1.0)


def test_dcg_example():
    # hits at rank 2 and rank 4:
    #   1/log2(3) + 1/log2(5) = 0.63093 + 0.43068 = 1.06161
    assert dcg_at_k(RETRIEVED, RELEVANT, 4) == pytest.approx(1.06161, abs=1e-4)


def test_dcg_respects_k():
    # top 2 only -> just the rank-2 hit -> 1/log2(3) = 0.63093
    assert dcg_at_k(RETRIEVED, RELEVANT, 2) == pytest.approx(0.63093, abs=1e-4)


# ---------- ndcg_at_k ----------

def test_ndcg_perfect_ranking_is_one():
    # both relevant docs at the very top = the ideal ranking itself
    assert ndcg_at_k(["d1", "d2", "d3"], RELEVANT, 3) == pytest.approx(1.0)


def test_ndcg_example_k4():
    # DCG  = 1/log2(3) + 1/log2(5)        = 1.06161
    # IDCG = 1/log2(2) + 1/log2(3)        = 1.63093
    # nDCG = 1.06161 / 1.63093            = 0.65092
    assert ndcg_at_k(RETRIEVED, RELEVANT, 4) == pytest.approx(0.65092, abs=1e-4)


def test_ndcg_example_k2():
    # DCG  = 1/log2(3)                    = 0.63093
    # IDCG: min(2 relevant, k=2) = 2 slots -> 1 + 0.63093 = 1.63093
    # nDCG = 0.63093 / 1.63093            = 0.38685
    assert ndcg_at_k(RETRIEVED, RELEVANT, 2) == pytest.approx(0.38685, abs=1e-4)


def test_ndcg_ideal_is_capped_at_k():
    # 3 relevant docs but k = 1, so the ideal list has only 1 slot: IDCG = 1.0
    # top 1 = [d1], a hit -> DCG = 1.0 -> nDCG = 1.0
    # (if you got 0.4693 here, your IDCG used all 3 relevant docs instead of min(3, k))
    assert ndcg_at_k(["d1", "x", "y"], {"d1", "d2", "d3"}, 1) == pytest.approx(1.0)


def test_ndcg_no_hits_is_zero():
    assert ndcg_at_k(["x", "y"], RELEVANT, 2) == 0.0


def test_ndcg_empty_relevant_is_zero():
    assert ndcg_at_k(RETRIEVED, set(), 3) == 0.0


def test_ndcg_rewards_higher_hits():
    # same single hit, but at rank 1 vs rank 3: rank 1 must score higher
    high = ndcg_at_k(["d1", "x", "y"], {"d1"}, 3)
    low = ndcg_at_k(["x", "y", "d1"], {"d1"}, 3)
    assert high > low
    assert low == pytest.approx(1 / math.log2(4))  # 0.5
