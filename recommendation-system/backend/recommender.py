"""
Recommendation Engine
Supports: Collaborative Filtering, Content-Based Filtering, Hybrid Approach
"""

import json
import math
from collections import defaultdict


# ─────────────────────────────────────────────
#  Utility: Cosine Similarity
# ─────────────────────────────────────────────

def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """Compute cosine similarity between two sparse vectors (dicts)."""
    common = set(vec_a) & set(vec_b)
    if not common:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    norm_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def pearson_similarity(ratings_a: dict, ratings_b: dict) -> float:
    """Pearson correlation between two users' ratings."""
    common = set(ratings_a) & set(ratings_b)
    n = len(common)
    if n == 0:
        return 0.0
    mean_a = sum(ratings_a[i] for i in common) / n
    mean_b = sum(ratings_b[i] for i in common) / n
    num = sum((ratings_a[i] - mean_a) * (ratings_b[i] - mean_b) for i in common)
    den_a = math.sqrt(sum((ratings_a[i] - mean_a) ** 2 for i in common))
    den_b = math.sqrt(sum((ratings_b[i] - mean_b) ** 2 for i in common))
    if den_a == 0 or den_b == 0:
        return 0.0
    return num / (den_a * den_b)


# ─────────────────────────────────────────────
#  Collaborative Filtering (User-Based)
# ─────────────────────────────────────────────

class CollaborativeFilter:
    """
    User-based collaborative filtering.
    Recommends items liked by similar users.
    """

    def __init__(self):
        # {user_id: {item_id: rating}}
        self.ratings: dict[str, dict[str, float]] = {}

    def add_rating(self, user_id: str, item_id: str, rating: float):
        self.ratings.setdefault(user_id, {})[item_id] = rating

    def load_ratings(self, ratings_data: list[dict]):
        """Load from list of {user_id, item_id, rating}."""
        for r in ratings_data:
            self.add_rating(r["user_id"], r["item_id"], r["rating"])

    def similar_users(self, user_id: str, top_n: int = 5) -> list[tuple[str, float]]:
        if user_id not in self.ratings:
            return []
        target = self.ratings[user_id]
        sims = []
        for uid, ratings in self.ratings.items():
            if uid == user_id:
                continue
            sim = pearson_similarity(target, ratings)
            if sim > 0:
                sims.append((uid, sim))
        sims.sort(key=lambda x: x[1], reverse=True)
        return sims[:top_n]

    def recommend(self, user_id: str, top_n: int = 5) -> list[dict]:
        """Return top-N recommended items with predicted scores."""
        if user_id not in self.ratings:
            return []

        seen = set(self.ratings[user_id])
        similar = self.similar_users(user_id, top_n=10)
        if not similar:
            return []

        score_sum = defaultdict(float)
        weight_sum = defaultdict(float)

        for sim_user, sim_score in similar:
            for item, rating in self.ratings[sim_user].items():
                if item not in seen:
                    score_sum[item] += sim_score * rating
                    weight_sum[item] += abs(sim_score)

        predictions = []
        for item, total in score_sum.items():
            if weight_sum[item] > 0:
                pred = total / weight_sum[item]
                predictions.append({"item_id": item, "score": round(pred, 4), "method": "collaborative"})

        predictions.sort(key=lambda x: x["score"], reverse=True)
        return predictions[:top_n]


# ─────────────────────────────────────────────
#  Content-Based Filtering
# ─────────────────────────────────────────────

class ContentBasedFilter:
    """
    Content-based filtering using item feature vectors.
    Recommends items similar to what the user already likes.
    """

    def __init__(self):
        # {item_id: {feature: value}}
        self.item_features: dict[str, dict[str, float]] = {}
        # {user_id: {item_id: rating}}
        self.user_ratings: dict[str, dict[str, float]] = {}

    def add_item(self, item_id: str, features: dict[str, float]):
        self.item_features[item_id] = features

    def add_rating(self, user_id: str, item_id: str, rating: float):
        self.user_ratings.setdefault(user_id, {})[item_id] = rating

    def load_items(self, items: list[dict]):
        for item in items:
            features = {k: v for k, v in item.items()
                        if k not in ("item_id", "title") and isinstance(v, (int, float))}
            self.add_item(item["item_id"], features)

    def load_ratings(self, ratings_data: list[dict]):
        for r in ratings_data:
            self.add_rating(r["user_id"], r["item_id"], r["rating"])

    def _user_profile(self, user_id: str) -> dict[str, float]:
        """Build a weighted feature profile for a user."""
        if user_id not in self.user_ratings:
            return {}
        profile: dict[str, float] = defaultdict(float)
        total_weight = 0.0
        for item_id, rating in self.user_ratings[user_id].items():
            if item_id in self.item_features:
                for feat, val in self.item_features[item_id].items():
                    profile[feat] += rating * val
                total_weight += rating
        if total_weight > 0:
            for feat in profile:
                profile[feat] /= total_weight
        return dict(profile)

    def recommend(self, user_id: str, top_n: int = 5) -> list[dict]:
        profile = self._user_profile(user_id)
        if not profile:
            return []

        seen = set(self.user_ratings.get(user_id, {}))
        scores = []
        for item_id, features in self.item_features.items():
            if item_id in seen:
                continue
            sim = cosine_similarity(profile, features)
            scores.append({"item_id": item_id, "score": round(sim, 4), "method": "content-based"})

        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_n]


# ─────────────────────────────────────────────
#  Hybrid Recommender
# ─────────────────────────────────────────────

class HybridRecommender:
    """
    Combines collaborative + content-based filtering.
    Weighted blend: alpha * CF + (1-alpha) * CBF
    """

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha  # weight for collaborative
        self.cf = CollaborativeFilter()
        self.cbf = ContentBasedFilter()

    def load_data(self, ratings: list[dict], items: list[dict]):
        self.cf.load_ratings(ratings)
        self.cbf.load_items(items)
        self.cbf.load_ratings(ratings)

    def recommend(self, user_id: str, top_n: int = 5) -> list[dict]:
        cf_recs = {r["item_id"]: r["score"] for r in self.cf.recommend(user_id, top_n=20)}
        cbf_recs = {r["item_id"]: r["score"] for r in self.cbf.recommend(user_id, top_n=20)}

        all_items = set(cf_recs) | set(cbf_recs)
        blended = []
        for item in all_items:
            cf_score = cf_recs.get(item, 0.0)
            cbf_score = cbf_recs.get(item, 0.0)
            # Normalize CF score to [0,1] assuming max rating 5
            cf_norm = cf_score / 5.0
            combined = self.alpha * cf_norm + (1 - self.alpha) * cbf_score
            blended.append({
                "item_id": item,
                "score": round(combined, 4),
                "cf_score": round(cf_score, 4),
                "cbf_score": round(cbf_score, 4),
                "method": "hybrid"
            })

        blended.sort(key=lambda x: x["score"], reverse=True)
        return blended[:top_n]


# ─────────────────────────────────────────────
#  Popularity-Based Fallback
# ─────────────────────────────────────────────

class PopularityRecommender:
    """Fallback for cold-start: recommends most-rated/highest-rated items."""

    def __init__(self):
        self.ratings: list[dict] = []

    def load_ratings(self, ratings: list[dict]):
        self.ratings = ratings

    def recommend(self, user_id: str = None, top_n: int = 5) -> list[dict]:
        item_stats: dict[str, dict] = defaultdict(lambda: {"count": 0, "total": 0.0})
        seen = set()
        if user_id:
            seen = {r["item_id"] for r in self.ratings if r["user_id"] == user_id}

        for r in self.ratings:
            if r["item_id"] not in seen:
                item_stats[r["item_id"]]["count"] += 1
                item_stats[r["item_id"]]["total"] += r["rating"]

        results = []
        for item_id, stats in item_stats.items():
            avg = stats["total"] / stats["count"]
            # Wilson score-like: balance avg rating with popularity
            score = avg * math.log1p(stats["count"])
            results.append({"item_id": item_id, "score": round(score, 4), "method": "popularity"})

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_n]
