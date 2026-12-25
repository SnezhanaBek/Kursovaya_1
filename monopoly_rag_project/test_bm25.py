import unittest
from bm25 import bm25_search, query_tokens, tokenize


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"text": "The bank auctions unowned property to the highest bidder."},
            {"text": "Players pay rent when they land on owned property."},
            {"text": "Houses may be built when a player owns the full color group."},
        ]

    def test_tokenization_is_deterministic(self):
        self.assertEqual(tokenize("Property PROPERTY"), ["property", "property"])

    def test_query_expansion_adds_english_terms(self):
        terms = query_tokens("собственности")
        self.assertIn("property", terms)

    def test_search_returns_ranked_matching_documents(self):
        results = bm25_search("покупка собственности auction", self.records, 3)
        self.assertTrue(results)
        self.assertEqual(results[0][0], 0)
        self.assertGreater(results[0][1], 0)

    def test_no_lexical_match_returns_empty(self):
        self.assertEqual(bm25_search("zzzxxyy", self.records, 5), [])

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            bm25_search("property", self.records, 0)


if __name__ == "__main__":
    unittest.main()
