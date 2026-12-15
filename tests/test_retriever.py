"""Tests for retriever.py, using a tiny corpus you can score in your head."""

from retriever import WordOverlapRetriever, tokenize

DOCS = [
    {"id": "a", "text": "Cats chase mice."},
    {"id": "b", "text": "Dogs chase cats!"},
    {"id": "c", "text": "Birds sing songs."},
    {"id": "d", "text": "Cats sleep a lot."},
]


# ---------- tokenize ----------

def test_tokenize_lowercases_and_drops_stopwords():
    # "what", "is", "a" are stopwords; "?" is punctuation
    assert tokenize("What is a Python list?") == {"python", "list"}


def test_tokenize_strips_punctuation():
    assert tokenize("Hello, WORLD!!") == {"hello", "world"}


def test_tokenize_returns_a_set():
    # repeated words count once
    assert tokenize("loop loop LOOP") == {"loop"}


def test_tokenize_empty_string():
    assert tokenize("") == set()


# ---------- search ----------
# Query "Do cats chase dogs?" -> tokens {cats, chase, dogs} ("do" is a stopword)
#   a: {cats, chase, mice}      shares cats, chase        -> 2
#   b: {dogs, chase, cats}      shares dogs, chase, cats  -> 3
#   c: {birds, sing, songs}     shares nothing            -> 0 (dropped)
#   d: {cats, sleep, lot}       shares cats               -> 1

def test_search_orders_by_overlap():
    r = WordOverlapRetriever(DOCS)
    assert r.search("Do cats chase dogs?", 10) == ["b", "a", "d"]


def test_search_respects_k():
    r = WordOverlapRetriever(DOCS)
    assert r.search("Do cats chase dogs?", 2) == ["b", "a"]


def test_search_breaks_ties_by_id():
    # "cats" scores 1 for a, b and d -> tie -> alphabetical by id
    r = WordOverlapRetriever(DOCS)
    assert r.search("cats", 10) == ["a", "b", "d"]


def test_search_drops_zero_overlap():
    r = WordOverlapRetriever(DOCS)
    assert r.search("fish", 10) == []
