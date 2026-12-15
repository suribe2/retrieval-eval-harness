"""Tests for run_eval.py.

`evaluate` is tested with a stub retriever that returns canned results, so
these tests check your loop and averaging, not the word-overlap retriever.
They also need metrics.py to be finished, so do that first.
"""

import json

import pytest

from run_eval import evaluate, load_dataset, save_report


class StubRetriever:
    """Pretends to search: returns a fixed list per query text."""

    def __init__(self, canned):
        self.canned = canned
        self.calls = []

    def search(self, query, k):
        self.calls.append((query, k))
        return self.canned[query][:k]


QUERIES = [
    {"id": "q1", "text": "first", "relevant_ids": ["d1"]},
    {"id": "q2", "text": "second", "relevant_ids": ["d2", "d5"]},
    {"id": "q3", "text": "third", "relevant_ids": ["d9"]},
]

CANNED = {
    "first": ["d1", "d2", "d3"],   # hit at rank 1
    "second": ["d3", "d2", "d4"],  # one of two relevant, at rank 2
    "third": ["d1", "d2", "d3"],   # no hits
}

# Hand-computed with k = 3:
#   q1: recall 1/1 = 1.0   rr 1/1 = 1.0   ndcg 1.0 / 1.0 = 1.0
#   q2: recall 1/2 = 0.5   rr 1/2 = 0.5   ndcg (1/log2 3) / (1 + 1/log2 3) = 0.38685
#   q3: recall 0.0         rr 0.0         ndcg 0.0
#   averages: recall (1 + 0.5 + 0) / 3 = 0.5
#             mrr    (1 + 0.5 + 0) / 3 = 0.5
#             ndcg   (1 + 0.38685 + 0) / 3 = 0.46228


@pytest.fixture
def results():
    return evaluate(StubRetriever(CANNED), QUERIES, 3)


def test_evaluate_passes_query_text_and_k():
    stub = StubRetriever(CANNED)
    evaluate(stub, QUERIES, 3)
    assert stub.calls == [("first", 3), ("second", 3), ("third", 3)]


def test_evaluate_shape(results):
    assert results["k"] == 3
    assert [row["id"] for row in results["per_query"]] == ["q1", "q2", "q3"]
    assert set(results["averages"]) == {"recall", "mrr", "ndcg"}


def test_evaluate_per_query_values(results):
    q1, q2, q3 = results["per_query"]
    assert q1["retrieved"] == ["d1", "d2", "d3"]
    assert (q1["recall"], q1["rr"], q1["ndcg"]) == (1.0, 1.0, pytest.approx(1.0))
    assert q2["recall"] == 0.5
    assert q2["rr"] == 0.5
    assert q2["ndcg"] == pytest.approx(0.38685, abs=1e-4)
    assert (q3["recall"], q3["rr"], q3["ndcg"]) == (0.0, 0.0, 0.0)


def test_evaluate_averages(results):
    avg = results["averages"]
    assert avg["recall"] == pytest.approx(0.5)
    assert avg["mrr"] == pytest.approx(0.5)
    assert avg["ndcg"] == pytest.approx(0.46228, abs=1e-4)


def test_evaluate_no_queries_does_not_crash():
    out = evaluate(StubRetriever({}), [], 3)
    assert out["per_query"] == []
    assert out["averages"] == {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0}


def test_load_dataset_real_file():
    data = load_dataset("data/dataset.json")
    assert len(data["documents"]) == 10
    assert len(data["queries"]) == 8
    # every label must point at a document that exists
    doc_ids = {d["id"] for d in data["documents"]}
    for q in data["queries"]:
        assert set(q["relevant_ids"]) <= doc_ids, q["id"]


def test_save_report_round_trip(tmp_path, results):
    path = tmp_path / "reports" / "run.json"  # folder doesn't exist yet
    save_report(results, str(path))
    with open(path) as f:
        assert json.load(f) == json.loads(json.dumps(results))
