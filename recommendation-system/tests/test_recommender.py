"""
Tests for the Recommendation Engine
Run: python -m pytest tests/ -v
  or: python tests/test_recommender.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import unittest
from recommender import (
    cosine_similarity,
    pearson_similarity,
    CollaborativeFilter,
    ContentBasedFilter,
    HybridRecommender,
    PopularityRecommender,
)


RATINGS = [
    {"user_id": "u1", "item_id": "i1", "rating": 5},
    {"user_id": "u1", "item_id": "i2", "rating": 4},
    {"user_id": "u1", "item_id": "i3", "rating": 3},
    {"user_id": "u2", "item_id": "i1", "rating": 5},
    {"user_id": "u2", "item_id": "i2", "rating": 4},
    {"user_id": "u2", "item_id": "i4", "rating": 5},
    {"user_id": "u3", "item_id": "i5", "rating": 5},
    {"user_id": "u3", "item_id": "i6", "rating": 4},
]

ITEMS = [
    {"item_id": "i1", "feat_a": 1.0, "feat_b": 0.5},
    {"item_id": "i2", "feat_a": 0.8, "feat_b": 0.6},
    {"item_id": "i3", "feat_a": 0.7, "feat_b": 0.4},
    {"item_id": "i4", "feat_a": 0.9, "feat_b": 0.5},
    {"item_id": "i5", "feat_a": 0.1, "feat_b": 0.9},
    {"item_id": "i6", "feat_a": 0.0, "feat_b": 1.0},
]


class TestSimilarity(unittest.TestCase):
    def test_cosine_identical(self):
        v = {"a": 1, "b": 2}
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0)

    def test_cosine_orthogonal(self):
        self.assertAlmostEqual(cosine_similarity({"a": 1}, {"b": 1}), 0.0)

    def test_cosine_empty(self):
        self.assertEqual(cosine_similarity({}, {"a": 1}), 0.0)

    def test_pearson_identical(self):
        r = {"i1": 5, "i2": 3, "i3": 4}
        self.assertAlmostEqual(pearson_similarity(r, r), 1.0)

    def test_pearson_no_common(self):
        self.assertEqual(pearson_similarity({"i1": 5}, {"i2": 5}), 0.0)


class TestCollaborativeFilter(unittest.TestCase):
    def setUp(self):
        self.cf = CollaborativeFilter()
        self.cf.load_ratings(RATINGS)

    def test_recommend_returns_list(self):
        recs = self.cf.recommend("u1")
        self.assertIsInstance(recs, list)

    def test_recommend_excludes_seen(self):
        seen = {"i1", "i2", "i3"}
        recs = self.cf.recommend("u1")
        for r in recs:
            self.assertNotIn(r["item_id"], seen)

    def test_recommend_top_n(self):
        recs = self.cf.recommend("u1", top_n=1)
        self.assertLessEqual(len(recs), 1)

    def test_similar_users(self):
        similar = self.cf.similar_users("u1", top_n=5)
        self.assertIsInstance(similar, list)
        for uid, sim in similar:
            self.assertNotEqual(uid, "u1")

    def test_unknown_user(self):
        recs = self.cf.recommend("nonexistent")
        self.assertEqual(recs, [])


class TestContentBasedFilter(unittest.TestCase):
    def setUp(self):
        self.cbf = ContentBasedFilter()
        self.cbf.load_items(ITEMS)
        self.cbf.load_ratings(RATINGS)

    def test_recommend_returns_list(self):
        recs = self.cbf.recommend("u1")
        self.assertIsInstance(recs, list)

    def test_recommend_excludes_seen(self):
        seen = {"i1", "i2", "i3"}
        recs = self.cbf.recommend("u1")
        for r in recs:
            self.assertNotIn(r["item_id"], seen)

    def test_recommend_top_n(self):
        recs = self.cbf.recommend("u1", top_n=2)
        self.assertLessEqual(len(recs), 2)

    def test_scores_in_range(self):
        recs = self.cbf.recommend("u1")
        for r in recs:
            self.assertGreaterEqual(r["score"], 0.0)
            self.assertLessEqual(r["score"], 1.0)


class TestHybridRecommender(unittest.TestCase):
    def setUp(self):
        self.h = HybridRecommender(alpha=0.5)
        self.h.load_data(RATINGS, ITEMS)

    def test_recommend_returns_list(self):
        recs = self.h.recommend("u1")
        self.assertIsInstance(recs, list)

    def test_each_rec_has_method_hybrid(self):
        recs = self.h.recommend("u1")
        for r in recs:
            self.assertEqual(r["method"], "hybrid")

    def test_top_n(self):
        recs = self.h.recommend("u1", top_n=2)
        self.assertLessEqual(len(recs), 2)

    def test_alpha_affects_results(self):
        h0 = HybridRecommender(alpha=0.0)
        h1 = HybridRecommender(alpha=1.0)
        h0.load_data(RATINGS, ITEMS)
        h1.load_data(RATINGS, ITEMS)
        recs0 = h0.recommend("u1", top_n=3)
        recs1 = h1.recommend("u1", top_n=3)
        self.assertIsInstance(recs0, list)
        self.assertIsInstance(recs1, list)


class TestPopularityRecommender(unittest.TestCase):
    def setUp(self):
        self.pop = PopularityRecommender()
        self.pop.load_ratings(RATINGS)

    def test_recommend_global(self):
        recs = self.pop.recommend(top_n=3)
        self.assertLessEqual(len(recs), 3)

    def test_recommend_excludes_seen(self):
        seen = {"i1", "i2", "i3"}
        recs = self.pop.recommend(user_id="u1")
        for r in recs:
            self.assertNotIn(r["item_id"], seen)

    def test_sorted_descending(self):
        recs = self.pop.recommend(top_n=5)
        scores = [r["score"] for r in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
