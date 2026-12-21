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
# recall_at_k
    if len(relevant) == 0:
        return 0.0  # nothing to find; also avoids dividing by zero

    top_k = retrieved[:k]  # only the first k results count
    count = 0  # how many relevant docs we found

    for doc_id in top_k:
        if doc_id in relevant:  # set lookup is fast
            count += 1

    return count / len(relevant)  # fraction of relevant docs found


def reciprocal_rank(retrieved, relevant):
# reciprocal_rank
    for i, doc_id in enumerate(retrieved, start=1):  # i = rank, starting at 1
        if doc_id in relevant:
            return 1 / i  # score the FIRST hit only, then stop
    return 0.0  # no relevant doc anywhere in the list
            


def dcg_at_k(retrieved, relevant, k):
   # dcg_at_k
    top_k = retrieved[:k]  # only the first k results count
    total = 0  # running sum, set once before the loop

    for i, doc_id in enumerate(top_k, start=1):  # i = rank
        if doc_id in relevant:
            total += 1 / math.log2(i + 1)  # higher rank = more points
    return total  # sum of points for every hit in the top k


def ndcg_at_k(retrieved, relevant, k):
    if len(relevant) == 0:
        return 0.0  # no relevant docs, nothing to grade

    idcg = 0  # best possible DCG, built up below
    n = min(len(relevant), k)  # how many hits can fit in the top k
    dcg = dcg_at_k(retrieved, relevant, k)  # the retriever's actual score

    for i in range(1, n + 1):  # ranks 1..n, as if all were hits
        idcg += 1 / math.log2(i + 1)

    if idcg == 0:
        return 0.0  # e.g. k=0; avoids dividing by zero
    return dcg / idcg  # actual / ideal = a 0-1 grade