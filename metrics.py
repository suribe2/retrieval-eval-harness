"""Retrieval metrics.

Every function here takes plain Python lists and sets of document IDs and
returns a float between 0.0 and 1.0. No libraries needed beyond `math`.

Vocabulary used below:
  retrieved  -- the ranked list your retriever returned, best first,
                e.g. ["d3", "d1", "d7"]. Position 0 is rank 1.
  relevant   -- the set of IDs that SHOULD have come back (the labels),
                e.g. {"d1", "d2"}.
  k          -- only look at the first k items of `retrieved`.

Your job: replace each `raise NotImplementedError(...)` with real code.
Run `pytest tests/test_metrics.py -v` after each one.
"""

import math


def recall_at_k(retrieved, relevant, k):
    """Return the fraction of relevant documents found in the top k results.

    Args:
        retrieved: Ranked list of document IDs, best first.
        relevant: Set of document IDs that should be retrieved.
        k: Number of top results to consider.

    Returns:
        A float between 0.0 and 1.0. Returns 0.0 if `relevant` is empty.
    """
    if len(relevant) == 0:
        return 0.0

    top_k = retrieved[:k]
    count = 0

    for doc_id in top_k:
        if doc_id in relevant:
            count += 1

    return count / len(relevant)


def reciprocal_rank(retrieved, relevant):

    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1 / i
    return 0.0
            


def dcg_at_k(retrieved, relevant, k):
    """Discounted cumulative gain: a helper for ndcg_at_k.

    Walk the top k results. Each relevant doc adds 1 / log2(rank + 1) to a
    running total; non-relevant docs add nothing.

        rank 1 -> 1 / log2(2) = 1.0
        rank 2 -> 1 / log2(3) = 0.6309
        rank 3 -> 1 / log2(4) = 0.5
        rank 4 -> 1 / log2(5) = 0.4307

    So a hit near the top is worth more than a hit near the bottom."""

    top_k = retrieved[:k]
    total = 0


    for i, doc_id in enumerate(top_k, start=1):     
        if doc_id in relevant:
            total += 1 / math.log2(i + 1)
    return total 


def ndcg_at_k(retrieved, relevant, k):
    """Normalized DCG: your DCG divided by the best DCG you could have had.

    The "ideal" ranking puts every relevant doc at the very top. Its DCG
    (the IDCG) is the maximum possible score, so dividing by it squeezes
    the result into 0.0 .. 1.0.

    Example:
        retrieved = ["d3", "d1", "d7", "d2"], relevant = {"d1", "d2"}, k = 4
        DCG  = 1/log2(3) + 1/log2(5)       (hits at rank 2 and rank 4)
        IDCG = 1/log2(2) + 1/log2(3)       (ideal: hits at rank 1 and rank 2)
        nDCG = DCG / IDCG ~= 0.6509

    Edge case: if `relevant` is empty, return 0.0.

    Hints:
      1. Call your dcg_at_k for the actual DCG.
      2. For the ideal case: how many relevant docs can fit in the top k?
         That's min(len(relevant), k). The ideal list is that many hits in
         a row starting at rank 1. You can build a fake "perfect" retrieved
         list and reuse dcg_at_k, or just sum the terms in a loop.
      3. Guard against dividing by zero.
    """
    raise NotImplementedError("Write dcg_at_k first, then divide by the ideal DCG.")
