"""
Command-line demo of the Recommendation Engine
Run: python demo.py
"""

import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from recommender import (
    CollaborativeFilter,
    ContentBasedFilter,
    HybridRecommender,
    PopularityRecommender,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "dataset.json")

def load_data():
    with open(DATA_PATH) as f:
        return json.load(f)

def item_lookup(data):
    lookup = {}
    for cat, t in [("movies", "movie"), ("books", "book"), ("products", "product")]:
        for item in data[cat]:
            lookup[item["item_id"]] = {"title": item["title"], "type": t}
    return lookup

def fmt_recs(recs, lookup, width=60):
    for i, r in enumerate(recs, 1):
        info = lookup.get(r["item_id"], {})
        title = info.get("title", r["item_id"])
        kind  = info.get("type", "?")
        score = r["score"]
        bar_len = int(score * 20 / max(recs[0]["score"], 1))
        bar = "█" * bar_len + "░" * (20 - bar_len)
        print(f"  {i:2}. [{kind:8}] {title:<28} {bar}  {score:.4f}")

def divider(char="─", n=70): print(char * n)

def section(title):
    divider()
    print(f"  {title}")
    divider()

def main():
    data = load_data()
    lookup = item_lookup(data)
    ratings = data["ratings"]
    all_items = data["movies"] + data["books"] + data["products"]

    print("\n" + "═" * 70)
    print("   R E C O S Y S  —  Recommendation Engine Demo")
    print("═" * 70)
    print(f"  Dataset: {len(data['users'])} users | {len(all_items)} items | {len(ratings)} ratings\n")

    # Choose demo user
    USER = "u1"
    user_name = next((u["name"] for u in data["users"] if u["user_id"] == USER), USER)
    user_ratings = [r for r in ratings if r["user_id"] == USER]

    print(f"  Demo user: {user_name} ({USER})")
    print(f"  Rated {len(user_ratings)} items:")
    for r in sorted(user_ratings, key=lambda x: x["rating"], reverse=True):
        info = lookup[r["item_id"]]
        print(f"    ★ {r['rating']:3.1f}  {info['title']} ({info['type']})")

    # ── Collaborative Filtering ──────────────────
    section("1. COLLABORATIVE FILTERING  (user-based)")
    cf = CollaborativeFilter()
    cf.load_ratings(ratings)
    similar = cf.similar_users(USER, top_n=3)
    print(f"  Similar users to {user_name}:")
    for uid, sim in similar:
        uname = next((u["name"] for u in data["users"] if u["user_id"] == uid), uid)
        print(f"    {uname:<10}  similarity = {sim:.4f}")
    print()
    recs_cf = cf.recommend(USER, top_n=5)
    print(f"  Top-5 recommendations:")
    fmt_recs(recs_cf, lookup)

    # ── Content-Based Filtering ──────────────────
    section("2. CONTENT-BASED FILTERING")
    cbf = ContentBasedFilter()
    cbf.load_items(all_items)
    cbf.load_ratings(ratings)
    recs_cbf = cbf.recommend(USER, top_n=5)
    print(f"  Top-5 recommendations:")
    fmt_recs(recs_cbf, lookup)

    # ── Hybrid ───────────────────────────────────
    section("3. HYBRID  (0.6 CF + 0.4 CBF)")
    hybrid = HybridRecommender(alpha=0.6)
    hybrid.load_data(ratings, all_items)
    recs_h = hybrid.recommend(USER, top_n=5)
    print(f"  Top-5 recommendations:")
    fmt_recs(recs_h, lookup)

    # ── Popularity ───────────────────────────────
    section("4. POPULARITY FALLBACK  (cold-start)")
    pop = PopularityRecommender()
    pop.load_ratings(ratings)
    recs_p = pop.recommend(USER, top_n=5)
    print(f"  Top-5 most popular unseen items:")
    fmt_recs(recs_p, lookup)

    divider("═")
    print("  Run `python server.py` to launch the web UI at http://localhost:8000")
    divider("═")
    print()

if __name__ == "__main__":
    main()
