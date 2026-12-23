import unittest

from app.search import expand_query


class QueryExpansionTests(unittest.TestCase):
    def test_partial_matches_do_not_expand(self):
        for query in (
            "training", "available", "said", "main", "html", "deeply",
            "indeep", "black holes", "pitchblack hole", "black massive hole",
            "ai2", "deep_sea", "",
        ):
            with self.subTest(query=query):
                self.assertEqual(expand_query(query), [query])

    def test_whole_words_and_phrases_preserve_original_query(self):
        cases = {
            "AI?": ["artificial intelligence", "machine learning"],
            "using (ML)": ["machine learning"],
            "training deep models": ["deep learning", "neural networks"],
            "a Black \t HOLE!": ["singularity", "event horizon"],
            "AI, ML and AI": ["artificial intelligence", "machine learning"],
        }
        for query, synonyms in cases.items():
            with self.subTest(query=query):
                self.assertCountEqual(expand_query(query), [query, *synonyms])
