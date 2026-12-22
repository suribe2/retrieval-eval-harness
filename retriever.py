"""A deliberately simple fake retriever.

It scores each document by how many distinct words it shares with the query,
then returns document IDs best-first. It's dumb on purpose: it gives the
harness something real to measure, and later you swap in your actual
study-assistant retriever with the same `search(query, k)` method.

Your job: fill in `tokenize` and `WordOverlapRetriever.search`.
Run `pytest tests/test_retriever.py -v` to check.
"""

import string

# Very common words that would make every document "overlap" with every query.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "of", "on", "or", "that", "the",
    "to", "what", "when", "which", "why", "with", "you", "your",
}


def tokenize(text):
    """Turn a string into a set of lowercase words, minus punctuation and stopwords.

    Example:
        tokenize("What is a Python list?")  ->  {"python", "list"}

    Hints:
      1. text.lower()
      2. string.punctuation is a string of every punctuation character.
         One way to remove them: str.maketrans("", "", string.punctuation)
         together with text.translate(...). A loop that keeps only
         characters not in string.punctuation also works.
      3. .split() with no arguments splits on any whitespace.
      4. Return a set, and skip any word that is in STOPWORDS.
    """
    raise NotImplementedError("lowercase -> strip punctuation -> split -> drop stopwords -> set")


class WordOverlapRetriever:
    """Ranks documents by word overlap with the query."""

    def __init__(self, documents):
        """`documents` is a list of dicts like {"id": "d1", "text": "..."}.

        Tokenizing every document once here (instead of on every search)
        is a small but real optimization. This part is done for you.
        """
        self.doc_tokens = {doc["id"]: tokenize(doc["text"]) for doc in documents}

    def search(self, query, k):
        """Return up to k document IDs, best match first.

        Rules (the tests rely on these):
          - score = number of words shared by the query and the document
          - documents with score 0 are left out entirely
          - ties are broken by document ID, alphabetically ("d1" before "d2")
          - return at most k IDs

        Hints:
          1. Tokenize the query once.
          2. Build a list of (score, doc_id) pairs. Set intersection (&)
             gives you the shared words; len() gives you the count.
          3. Sorting by "score high to low, then id low to high" in one go:
             sorted(pairs, key=lambda p: (-p[0], p[1]))
             Try it in a Python shell on a small list to see why the minus
             sign works.
          4. Keep only the IDs, and only the first k.
        """
        raise NotImplementedError("Score every doc, drop zeros, sort, take the top k IDs.")