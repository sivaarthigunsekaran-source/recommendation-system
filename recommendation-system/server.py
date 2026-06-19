"""
Recommendation System — Simple HTTP API Server
Run: python server.py
Then open: http://localhost:8000
"""

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

# Add backend to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from recommender import (
    CollaborativeFilter,
    ContentBasedFilter,
    HybridRecommender,
    PopularityRecommender,
)

# ─────────────────────────────────────────────
#  Load Data
# ─────────────────────────────────────────────

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "dataset.json")

with open(DATA_PATH) as f:
    DATA = json.load(f)

RATINGS = DATA["ratings"]
ALL_ITEMS = DATA["movies"] + DATA["books"] + DATA["products"]
USERS = {u["user_id"]: u for u in DATA["users"]}

# Build item lookup for enriched responses
ITEM_LOOKUP = {}
for item in DATA["movies"]:
    ITEM_LOOKUP[item["item_id"]] = {"title": item["title"], "type": "movie"}
for item in DATA["books"]:
    ITEM_LOOKUP[item["item_id"]] = {"title": item["title"], "type": "book"}
for item in DATA["products"]:
    ITEM_LOOKUP[item["item_id"]] = {"title": item["title"], "type": "product"}

# Initialize engines
cf = CollaborativeFilter()
cf.load_ratings(RATINGS)

cbf = ContentBasedFilter()
cbf.load_items(ALL_ITEMS)
cbf.load_ratings(RATINGS)

hybrid = HybridRecommender(alpha=0.6)
hybrid.load_data(RATINGS, ALL_ITEMS)

popularity = PopularityRecommender()
popularity.load_ratings(RATINGS)


def enrich(recs: list[dict]) -> list[dict]:
    """Add title and type to recommendation results."""
    enriched = []
    for r in recs:
        info = ITEM_LOOKUP.get(r["item_id"], {})
        enriched.append({**r, "title": info.get("title", r["item_id"]), "type": info.get("type", "unknown")})
    return enriched


# ─────────────────────────────────────────────
#  Request Handler
# ─────────────────────────────────────────────

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")

MIME_TYPES = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "application/javascript",
    ".json": "application/json",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # Suppress verbose server logs
        pass

    def send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, indent=2).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        # ── API Routes ──────────────────────────────

        if path == "/api/users":
            self.send_json({"users": DATA["users"]})

        elif path == "/api/items":
            self.send_json({
                "movies": [{"item_id": i["item_id"], "title": i["title"]} for i in DATA["movies"]],
                "books": [{"item_id": i["item_id"], "title": i["title"]} for i in DATA["books"]],
                "products": [{"item_id": i["item_id"], "title": i["title"]} for i in DATA["products"]],
            })

        elif path == "/api/recommend":
            user_id = params.get("user_id", [None])[0]
            method = params.get("method", ["hybrid"])[0]
            top_n = int(params.get("top_n", [5])[0])

            if not user_id:
                self.send_json({"error": "user_id required"}, 400)
                return

            if method == "collaborative":
                recs = cf.recommend(user_id, top_n)
            elif method == "content":
                recs = cbf.recommend(user_id, top_n)
            elif method == "popularity":
                recs = popularity.recommend(user_id, top_n)
            else:
                recs = hybrid.recommend(user_id, top_n)

            if not recs:
                recs = popularity.recommend(user_id, top_n)

            self.send_json({
                "user_id": user_id,
                "user_name": USERS.get(user_id, {}).get("name", user_id),
                "method": method,
                "recommendations": enrich(recs),
            })

        elif path == "/api/user-ratings":
            user_id = params.get("user_id", [None])[0]
            if not user_id:
                self.send_json({"error": "user_id required"}, 400)
                return
            user_ratings = [r for r in RATINGS if r["user_id"] == user_id]
            enriched = [{
                **r,
                "title": ITEM_LOOKUP.get(r["item_id"], {}).get("title", r["item_id"]),
                "type": ITEM_LOOKUP.get(r["item_id"], {}).get("type", "unknown"),
            } for r in user_ratings]
            self.send_json({"user_id": user_id, "ratings": enriched})

        elif path == "/api/stats":
            self.send_json({
                "total_users": len(DATA["users"]),
                "total_items": len(ALL_ITEMS),
                "total_ratings": len(RATINGS),
                "movies": len(DATA["movies"]),
                "books": len(DATA["books"]),
                "products": len(DATA["products"]),
            })

        # ── Static Files ────────────────────────────

        else:
            if path == "/" or path == "":
                path = "/index.html"
            file_path = os.path.join(FRONTEND_DIR, path.lstrip("/"))
            if os.path.isfile(file_path):
                ext = os.path.splitext(file_path)[1]
                mime = MIME_TYPES.get(ext, "application/octet-stream")
                with open(file_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            else:
                self.send_json({"error": "Not found"}, 404)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.end_headers()


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    PORT = 8000
    server = HTTPServer(("", PORT), Handler)
    print(f"✅  Recommendation System running at http://localhost:{PORT}")
    print(f"   Press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑  Server stopped.")
