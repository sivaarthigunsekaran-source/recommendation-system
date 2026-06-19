# RecoSys — Smart Recommendation Engine

A complete recommendation system supporting **Collaborative Filtering**, **Content-Based Filtering**, **Hybrid**, and **Popularity-Based** methods — with a beautiful dark-themed web UI and a CLI demo.

---

## 🗂️ Project Structure

```
recommendation-system/
├── backend/
│   └── recommender.py       # Core engine (all 4 algorithms)
├── frontend/
│   └── index.html           # Web UI (dark theme, no dependencies)
├── data/
│   └── dataset.json         # Sample users, items, and ratings
├── tests/
│   └── test_recommender.py  # Unit tests
├── server.py                # HTTP server + REST API
├── demo.py                  # CLI demo
└── README.md
```

---

## 🚀 Quick Start

### Requirements
- Python 3.8+ (standard library only — no pip installs needed!)

### 1. Run the Web UI

```bash
python server.py
```

Then open **http://localhost:8000** in your browser.

### 2. Run the CLI Demo

```bash
python demo.py
```

### 3. Run Tests

```bash
python -m pytest tests/ -v
# or
python tests/test_recommender.py
```

---

## 🧠 Algorithms

### 1. Collaborative Filtering (User-Based)
Finds users with similar rating patterns using **Pearson correlation**, then predicts ratings for unseen items.

**Best for:** Users who have rated several items.

### 2. Content-Based Filtering
Builds a user preference profile from rated item features, then finds unseen items with similar feature vectors using **cosine similarity**.

**Best for:** Users with a clear genre/feature preference.

### 3. Hybrid (Default)
Blends both methods: `score = α × CF_score + (1-α) × CBF_score`

Default alpha = 0.6 (slightly favors collaborative).

**Best for:** Most scenarios — balances personalization and exploration.

### 4. Popularity-Based (Fallback)
Uses a Wilson-score-inspired formula: `score = avg_rating × log(1 + count)`. Used automatically when other methods return no results (cold-start).

**Best for:** New users with no history.

---

## 🌐 REST API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/users` | GET | List all users |
| `/api/items` | GET | List all items by category |
| `/api/stats` | GET | Dataset statistics |
| `/api/user-ratings?user_id=u1` | GET | Ratings for a user |
| `/api/recommend?user_id=u1&method=hybrid&top_n=5` | GET | Get recommendations |

**`method` options:** `hybrid`, `collaborative`, `content`, `popularity`

### Example

```bash
curl "http://localhost:8000/api/recommend?user_id=u1&method=hybrid&top_n=5"
```

```json
{
  "user_id": "u1",
  "user_name": "Alice",
  "method": "hybrid",
  "recommendations": [
    {
      "item_id": "m9",
      "score": 0.7821,
      "cf_score": 4.1,
      "cbf_score": 0.88,
      "method": "hybrid",
      "title": "Dune",
      "type": "movie"
    }
  ]
}
```

---

## 📊 Dataset

The sample dataset (`data/dataset.json`) contains:

- **7 users** (Alice, Bob, Carol, Dave, Eve, Frank, Grace)
- **26 items**: 10 movies, 8 books, 8 products
- **42 ratings** (scale 1–5)

Items are represented as feature vectors (genre weights, categories, etc.) for content-based filtering.

---

## 🔧 Extending the System

### Adding a New User

```python
cf.add_rating("u8", "m1", 4.5)
cbf.add_rating("u8", "m1", 4.5)
```

### Adding a New Item

Add to `data/dataset.json` under the appropriate category with feature values between 0 and 1.

### Changing the Hybrid Weight

```python
hybrid = HybridRecommender(alpha=0.7)  # 70% collaborative, 30% content-based
```

---

## 📝 License

MIT — free to use and modify.
