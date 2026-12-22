
import argparse
import json
import os

from metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from retriever import WordOverlapRetriever


def load_dataset(path):
    with open(path) as f:
        data = json.load(f)
    return data
    

def evaluate(retriever, queries, k):
    """Score the retriever on every query and average the results.

    `retriever` is anything with a .search(query_text, k) method.
    `queries` is the list under dataset["queries"]; each item looks like
        {"id": "q1", "text": "...", "relevant_ids": ["d1", "d4"]}

    Must return a dict shaped exactly like this (the tests check it):
        {
            "k": 3,
            "per_query": [
                {"id": "q1", "retrieved": [...], "recall": 0.5, "rr": 1.0, "ndcg": 0.61},
                ...one dict per query, in the same order as `queries`...
            ],
            "averages": {"recall": 0.42, "mrr": 0.73, "ndcg": 0.55},
        }

    Note "rr" per query becomes "mrr" in the averages: the mean of the
    reciprocal ranks IS the mean reciprocal rank.
    """
    per_query = []

    # TODO 1: loop over `queries`.
    #   for q in queries:
    # TODO 2: call retriever.search(...) with the query text and k.
    # TODO 3: turn q["relevant_ids"] into a set (the metric functions expect one).
    # TODO 4: compute recall_at_k, reciprocal_rank and ndcg_at_k.
    #         Think about it: should reciprocal_rank look at all retrieved
    #         docs or only the top k? (search already returned at most k.)
    # TODO 5: append a dict with id, retrieved, recall, rr, ndcg to per_query.

    # TODO 6: compute the three averages. sum(...) / len(...) is enough.
    #         What should happen if `queries` is empty? (Return 0.0 averages
    #         rather than crashing.)

    raise NotImplementedError("Fill in the loop above, then build and return the result dict.")


def print_table(results):
    """Print one row per query plus an averages row, lined up in columns.

    Something like:
        query   recall@3   rr      ndcg@3
        q1      1.000      1.000   1.000
        q2      0.500      0.500   0.387
        ...
        MEAN    0.750      0.750   0.694

    Hint: f-strings can pad and round for you. Try these in a shell:
        f"{'q1':<8}"      -> left-align in 8 characters
        f"{0.5:<10.3f}"   -> 3 decimals, left-aligned in 10 characters
    """
    # TODO: print a header line, one line per entry in results["per_query"],
    #       then a MEAN line from results["averages"].
    raise NotImplementedError("Print a header, the rows, then the averages.")


def save_report(results, path):
    """Write `results` to `path` as pretty-printed JSON.

    Hints:
      - os.makedirs(os.path.dirname(path), exist_ok=True) creates the
        reports/ folder if it doesn't exist yet.
      - json.dump(results, f, indent=2) makes it readable.
    """
    # TODO: make the folder, open the file for writing, dump the JSON.
    raise NotImplementedError("makedirs, open with 'w', json.dump.")


# Stretch goal (build-order step 4), once everything above passes:
# def compare_reports(old_path, new_path):
#     """Load two saved reports and print how each average changed,
#     e.g. "recall: 0.583 -> 0.667 (+0.083)"."""


def main():
    parser = argparse.ArgumentParser(description="Score a retriever on a labeled dataset.")
    parser.add_argument("--data", default="data/dataset.json")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--report", default="reports/latest.json")
    args = parser.parse_args()

    dataset = load_dataset(args.data)
    retriever = WordOverlapRetriever(dataset["documents"])
    results = evaluate(retriever, dataset["queries"], args.k)
    print_table(results)
    save_report(results, args.report)
    print(f"\nSaved report to {args.report}")


if __name__ == "__main__":
    main()