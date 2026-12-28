import numpy as np
import pytest

from app import search as search_module
from app.search import correct_query, did_you_mean, search


@pytest.fixture
def encoded(monkeypatch):
    """Fake the model, and record every text that gets embedded."""
    texts = []

    class FakeModel:
        def encode(self, batch, **kwargs):
            texts.extend(batch)
            return np.ones((len(batch), search_module.index.d), dtype="float32")

    monkeypatch.setattr(search_module, "model", FakeModel())
    monkeypatch.setattr(search_module, "queries_log", {})
    return texts


@pytest.mark.parametrize("query", [
    "black holes",
    "Neural NETWORKS",
    "DNA",
    "What is a singularity?",
    "",
])
def test_correct_query_is_unchanged_and_has_no_suggestion(query):
    assert correct_query(query) == query
    assert did_you_mean(query) is None


@pytest.mark.parametrize("query, expected", [
    ("quantm mechanics", "quantum mechanics"),
    ("singularty", "singularity"),
    ("What is Gravty?", "What is gravity?"),
])
def test_typo_suggests_full_phrase(query, expected):
    assert did_you_mean(query) == expected


def test_multi_word_typo():
    assert did_you_mean("machin lerning models") == "machine learning models"


@pytest.mark.parametrize("query, expected", [
    ("nueral netwroks", "neural networks"),
    ("computer visoin", "computer vision"),
])
def test_swapped_letters_are_corrected(query, expected):
    assert did_you_mean(query) == expected


@pytest.mark.parametrize("word", ["code", "what", "bank", "word", "lap"])
def test_short_normal_word_is_not_swapped(word):
    assert word not in search_module.KNOWN_WORDS
    assert did_you_mean(word) is None


def test_one_letter_substitution_is_not_treated_as_a_swap():
    assert "brain" in search_module.KNOWN_WORDS
    assert did_you_mean("train") is None


@pytest.mark.parametrize("word", ["planet", "brains"])
def test_singular_or_plural_of_known_word_is_not_a_typo(word):
    assert word not in search_module.KNOWN_WORDS
    assert did_you_mean(word) is None


def test_unknown_words_and_identifiers_are_left_alone():
    assert did_you_mean("laptop gravity2") is None


def test_past_query_is_preferred():
    assert did_you_mean("vacine") == "vaccine"
    assert did_you_mean("vacine", {"vaccines ": 1}) == "vaccines"


def test_history_ignores_past_typos_and_unrelated_queries():
    history = {"quantm": 9, "quantun": 9, "black holes": 9}
    assert did_you_mean("quantm", history) == "quantum"


@pytest.mark.parametrize("query", ["black holes", "laptop", "Planet"])
def test_query_is_never_suggested_back(query):
    history = {query: 3, query.upper(): 3, query.lower(): 3}
    assert did_you_mean(query, history) is None


def test_typo_never_suggests_a_case_variant_of_itself():
    assert did_you_mean("Quantm", {"QUANTM": 5, "quantm": 5}) == "quantum"


def test_search_uses_original_query(encoded):
    output = search("Quantm mechanics")

    assert set(encoded) == {"Quantm mechanics"}
    assert output["query"] == "Quantm mechanics"
    assert output["results"]
    assert output["suggestions"]["did_you_mean"] == "quantum mechanics"
    assert "corrected_query" not in output["suggestions"]


def test_related_searches_use_original_query(encoded):
    # Filtering everything out triggers the related-search fallback
    search("quantm mechanics", filters={"type": "none"})

    assert encoded == ["quantm mechanics", "quantm mechanics"]


def test_search_reads_query_history(encoded, monkeypatch):
    monkeypatch.setattr(search_module, "queries_log", {"vacine": 5, "vaccines": 1})

    assert search("vacine")["suggestions"]["did_you_mean"] == "vaccines"
