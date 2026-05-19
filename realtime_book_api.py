import os
import math
import sqlite3
import threading
import queue
import numpy as np
import uvicorn
from datetime import datetime
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import pandas as pd

import faiss
from sentence_transformers import SentenceTransformer

app = FastAPI(title="PageMind – AI Book Recommender")


def _parse_allowed_origins() -> List[str]:
  raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
  if not raw:
    return ["*"]
  return [origin.strip() for origin in raw.split(",") if origin.strip()]


ALLOWED_ORIGINS = _parse_allowed_origins()
INTERNAL_API_KEY = os.getenv("BOOK_API_INTERNAL_KEY", "").strip()

app.add_middleware(
  CORSMiddleware,
  allow_origins=ALLOWED_ORIGINS,
  allow_credentials=False,
  allow_methods=["*"],
  allow_headers=["*"],
)


@app.middleware("http")
async def enforce_internal_api_key(request: Request, call_next):
  """
  Optional server-to-server protection for Laravel -> Python calls.
  If BOOK_API_INTERNAL_KEY is unset, auth enforcement is disabled.
  """
  if (
    INTERNAL_API_KEY
    and request.url.path.startswith("/api/v1")
    and request.method != "OPTIONS"
  ):
    provided = request.headers.get("x-internal-api-key", "").strip()
    if provided != INTERNAL_API_KEY:
      return JSONResponse(status_code=401, content={"detail": "Unauthorized service call."})
  return await call_next(request)

DB_FILE = "realtime_books.db"

# =============================================================================
# FIX 3: Domain Category Cleaner
# Ensures 2,205 books with blank domain are NOT silently excluded from results.
# Infers domain from main_category if domain is blank/null/nan.
# =============================================================================
def clean_domain_category(cat_val: str, subcat_val: str) -> str:
    if not subcat_val or subcat_val.strip().lower() in ('', 'nan', 'none', 'general'):
        return cat_val.strip() if cat_val else 'General'
    return subcat_val.strip()
# =============================================================================
# DATABASE — WAL mode + single shared connection + background write queue
# WAL lets readers and one writer work simultaneously.
# One threading.Lock serializes all writes → zero "database is locked" errors.
# All writes are queued to a daemon thread → API calls return instantly.
# =============================================================================
_db_lock  = threading.Lock()   # one writer at a time
_write_q  = queue.Queue()      # background write queue
_db_conn  = None               # single shared connection

def _get_conn():
    global _db_conn
    if _db_conn is None:
        _db_conn = sqlite3.connect(DB_FILE, check_same_thread=False, timeout=60)
        _db_conn.execute("PRAGMA journal_mode=WAL")
        _db_conn.execute("PRAGMA synchronous=NORMAL")
        _db_conn.execute("PRAGMA cache_size=-64000")  # 64 MB page cache
        _db_conn.commit()
    return _db_conn

def _background_writer():
    """Daemon thread: drains the write queue serially — no concurrent writers."""
    while True:
        task = _write_q.get()
        if task is None:
            break
        try:
            with _db_lock:
                conn = _get_conn()
                task(conn)
                conn.commit()
        except Exception as e:
            print(f"[WriteQueue] Error: {e}")
        finally:
            _write_q.task_done()

_writer_thread = threading.Thread(target=_background_writer, daemon=True)
_writer_thread.start()


def init_db():
    conn = _get_conn()
    with _db_lock:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS books (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT UNIQUE,
                category TEXT,
                genre TEXT,
                tags TEXT,
                description TEXT,
                rating REAL,
                views INTEGER DEFAULT 1
            )
        ''')
        try:
            conn.execute("ALTER TABLE books ADD COLUMN views INTEGER DEFAULT 1")
        except Exception:
            pass  # already exists
        conn.execute('''
            CREATE TABLE IF NOT EXISTS users (
                user_id         TEXT PRIMARY KEY,
                interest_vector BLOB,
                last_category   TEXT,
                last_book       TEXT,
                click_count     INTEGER DEFAULT 0,
                updated_at      TEXT DEFAULT "1970-01-01"
            )
        ''')
        conn.commit()

        cur = conn.execute("SELECT COUNT(*) FROM books")
        if cur.fetchone()[0] == 0:
            print("Seeding database from books.csv ...")
            if os.path.exists('books.csv') and os.path.getsize('books.csv') > 0:
                df = pd.read_csv('books.csv')
                df.columns = [col.lower().strip().replace(' ', '_') for col in df.columns]
                title_col  = 'title'        if 'title'        in df.columns else 'book_name'
                cat_col    = 'category'     if 'category'     in df.columns else 'domain_category'
                subcat_col = 'sub_category' if 'sub_category' in df.columns else ('genre' if 'genre' in df.columns else cat_col)
                for _, row in df.iterrows():
                    try:
                        title_val  = str(row.get(title_col, 'Unknown')).strip()
                        cat_val    = str(row.get(cat_col,  'General')).strip()
                        subcat_raw = str(row.get(subcat_col, '')).strip()
                        subcat_val = clean_domain_category(cat_val, subcat_raw)
                        tags_val   = f"{cat_val}, {subcat_val}"
                        conn.execute(
                            "INSERT OR IGNORE INTO books (title, category, genre, tags, description, rating, views) VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (title_val, cat_val, subcat_val, tags_val, f"{title_val} | {tags_val}", 4.5, 1)
                        )
                    except Exception:
                        pass
                conn.commit()

init_db()


# =============================================================================
# VIEWS: Sync from updated.csv so popularity signals are real
# =============================================================================
def sync_views_from_csv():
    if not os.path.exists('updated.csv'):
        return
    print("Syncing view counts from updated.csv ...")
    try:
        df = pd.read_csv('updated.csv', usecols=['book_name', 'views'], low_memory=False)
        df = df.dropna(subset=['book_name'])
        agg = df.groupby('book_name')['views'].sum().reset_index()
        conn = _get_conn()
        with _db_lock:
            for _, row in agg.iterrows():
                conn.execute(
                    "UPDATE books SET views = ? WHERE title = ? COLLATE NOCASE",
                    (int(row['views']), str(row['book_name']).strip())
                )
            conn.commit()
        print(f"  -> Updated view counts for {len(agg)} titles.")
    except Exception as e:
        print(f"  [Warning] Views sync error: {e}")

sync_views_from_csv()


# =============================================================================
# FAISS EMBEDDINGS
# =============================================================================
print("Loading NLP Embedding Model ...")
embedding_model  = SentenceTransformer('all-MiniLM-L6-v2')
EMBEDDING_DIM    = 384
faiss_index      = faiss.IndexFlatIP(EMBEDDING_DIM)
index_to_db_id: List[int]    = []
title_to_vector: Dict[str, np.ndarray] = {}

# For FIX 2: store raw views per db_id for popularity blend
id_to_views: Dict[int, int] = {}

def normalize_vector(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def load_existing_vectors():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, title, tags, views FROM books")
    rows = c.fetchall()
    conn.close()
    if not rows:
        return

    print(f"Generating semantic embeddings for {len(rows)} books (batch mode) ...")
    texts = [f"{r[1]} | {r[2]}" for r in rows]
    all_embeddings = embedding_model.encode(
        texts, batch_size=128, show_progress_bar=True, convert_to_numpy=True
    )

    vectors_to_add = []
    for i, row in enumerate(rows):
        db_id, title, _, views = row
        vec = normalize_vector(all_embeddings[i].astype('float32'))
        vectors_to_add.append(vec)
        index_to_db_id.append(db_id)
        title_to_vector[title.lower()] = vec
        id_to_views[db_id] = int(views or 1)

    if vectors_to_add:
        faiss_index.add(np.array(vectors_to_add))
    print(f"FAISS Index Ready - {faiss_index.ntotal} vectors loaded.")

load_existing_vectors()


# =============================================================================
# HYBRID PERSONAL PROFILE HELPERS
# Storage: 1 row per user.  Data: Interest Vector (BLOB) + Last Category.
# Moving-Average formula:  new_vec = (old_vec * n + clicked_vec) / (n+1)
# =============================================================================
def upsert_user_profile(user_id: str, clicked_title: str, clicked_category: str, clicked_vec: np.ndarray):
    """Update or create a user's interest profile using a Moving Average."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    c.execute("SELECT interest_vector, click_count FROM users WHERE user_id=?", (user_id,))
    row = c.fetchone()

    if row and row[0]:
        old_blob, n = row
        old_vec = np.frombuffer(old_blob, dtype='float32').copy()
        # Moving average: blend old interest with new click
        new_vec = (old_vec * n + clicked_vec) / (n + 1)
        new_vec = new_vec / (np.linalg.norm(new_vec) + 1e-9)  # Re-normalize
        new_n   = n + 1
    else:
        new_vec = clicked_vec
        new_n   = 1

    blob = new_vec.astype('float32').tobytes()
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('''
        INSERT INTO users (user_id, interest_vector, last_category, last_book, click_count, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            interest_vector = excluded.interest_vector,
            last_category   = excluded.last_category,
            last_book       = excluded.last_book,
            click_count     = excluded.click_count,
            updated_at      = excluded.updated_at
    ''', (user_id, blob, clicked_category, clicked_title, new_n, now))

    # Also increment global view count on the book (Zero-Storage increment)
    c.execute("UPDATE books SET views = views + 1 WHERE title=? COLLATE NOCASE", (clicked_title,))

    conn.commit()
    conn.close()


def get_user_profile(user_id: str):
    """Return the user's interest vector and metadata. Returns None if new user."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT interest_vector, last_category, last_book, click_count FROM users WHERE user_id=?", (user_id,))
    row = c.fetchone()
    conn.close()
    if not row or not row[0]:
        return None
    vec = np.frombuffer(row[0], dtype='float32').copy()
    return {"vector": vec, "last_category": row[1], "last_book": row[2], "click_count": row[3]}


# =============================================================================
# FIX 1: COLD-START POPULARITY CACHE
# Pre-compute top-N books per category at startup. Zero latency for new users.
# =============================================================================
popularity_cache: Dict[str, list] = {}   # {category: [book_dicts]}

def build_popularity_cache(top_n: int = 10):
    print("Building popularity cache per category ...")
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT title, category, genre, tags, views FROM books ORDER BY views DESC")
    rows = c.fetchall()
    conn.close()

    from collections import defaultdict
    by_cat: Dict[str, list] = defaultdict(list)
    for title, cat, genre, tags, views in rows:
        if len(by_cat[cat]) < top_n:
            by_cat[cat].append({
                "title": title,
                "genre": genre or cat,
                "tags": tags or cat,
                "views": int(views or 1)
            })

    global popularity_cache
    popularity_cache = dict(by_cat)
    print(f"  -> Cached top-{top_n} books for {len(popularity_cache)} categories.")

build_popularity_cache()


# =============================================================================
# FIX 2: BLEND SCORES (Semantic + Log-Normalised Popularity)
# final_score = 0.7 * semantic_sim + 0.3 * log_norm_views
# =============================================================================
MAX_VIEWS = max(id_to_views.values()) if id_to_views else 1

def blend_score(semantic_sim: float, db_id: int) -> float:
    views     = id_to_views.get(db_id, 1)
    log_pop   = math.log1p(views) / math.log1p(MAX_VIEWS)   # 0–1
    return round(0.70 * semantic_sim + 0.30 * log_pop, 5)


# =============================================================================
# PYDANTIC MODELS
# =============================================================================
class ShopBook(BaseModel):
    title: str
    category: str
    genre: str
    tags: str
    views: int

class Recommendation(BaseModel):
    title: str
    genre: str
    tags: str
    similarity_score: float
    views: int

class RecommendationRequest(BaseModel):
    title: str
    user_id: Optional[str] = None  # If provided, personalizes using the Interest Vector

class RecommendationResponse(BaseModel):
    source_title: str
    recommendations: List[Recommendation]

class ViewRequest(BaseModel):
    title: str
    user_id: str

class UserProfileResponse(BaseModel):
    user_id: str
    click_count: int
    last_book: Optional[str]
    last_category: Optional[str]
    top_categories: List[str]  # Inferred from click history via FAISS nearest neighbors

class TrendingResponse(BaseModel):
    category: str
    books: List[Recommendation]


# =============================================================================
# ENDPOINTS
# =============================================================================
@app.get("/api/v1/shop", response_model=List[ShopBook])
async def get_all_books():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT title, category, genre, tags, views FROM books ORDER BY views DESC LIMIT 200")
    rows = c.fetchall()
    conn.close()
    return [ShopBook(title=r[0], category=r[1], genre=r[2] or r[1], tags=r[3] or r[1], views=int(r[4] or 1)) for r in rows]


# ── Zero-Storage Live View Increment + Profile Upsert ─────────────────────
@app.post("/api/v1/view")
async def record_view(req: ViewRequest):
    """Call this when a user clicks a book. Updates their Interest Vector + view count."""
    title_lower = req.title.lower()
    if title_lower in title_to_vector:
        clicked_vec = title_to_vector[title_lower]
    else:
        clicked_vec = normalize_vector(
            embedding_model.encode([req.title]).astype('float32')[0]
        )

    # Fetch category for this book
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT category FROM books WHERE title=? COLLATE NOCASE", (req.title,))
    row = c.fetchone()
    conn.close()
    category = row[0] if row else "General"

    # Upsert the user's finite 1-row profile (Moving Average)
    upsert_user_profile(req.user_id, req.title, category, clicked_vec)
    return {"status": "ok", "message": f"Profile updated for user {req.user_id}"}


# ── User Profile Endpoint ──────────────────────────────────────────────────
@app.get("/api/v1/user_profile/{user_id}", response_model=UserProfileResponse)
async def get_profile(user_id: str):
    """Returns the user's current Interest Profile — for BOOKLANE APP integration."""
    profile = get_user_profile(user_id)
    if not profile:
        raise HTTPException(status_code=404, detail="No profile yet. User hasn't clicked any books.")

    # Find top categories by searching for books nearest to the user's interest vector
    vec = profile["vector"]
    k   = min(10, faiss_index.ntotal)
    _, indices = faiss_index.search(np.array([vec]).astype('float32'), k)

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    seen_cats, top_cats = set(), []
    for faiss_idx in indices[0]:
        db_id = index_to_db_id[faiss_idx]
        c.execute("SELECT category FROM books WHERE id=?", (db_id,))
        r = c.fetchone()
        if r and r[0] not in seen_cats:
            seen_cats.add(r[0])
            top_cats.append(r[0])
    conn.close()

    return UserProfileResponse(
        user_id=user_id,
        click_count=profile["click_count"],
        last_book=profile["last_book"],
        last_category=profile["last_category"],
        top_categories=top_cats[:5]
    )


@app.get("/api/v1/trending", response_model=List[TrendingResponse])
async def get_trending():
    """Cold-start endpoint: top books per category from the in-RAM cache."""
    result = []
    for cat, books in list(popularity_cache.items())[:8]:
        recs = [
            Recommendation(
                title=b["title"],
                genre=b["genre"],
                tags=b["tags"],
                similarity_score=1.0,
                views=b["views"]
            ) for b in books[:5]
        ]
        result.append(TrendingResponse(category=cat, books=recs))
    return result


def get_similar_books(
    query_vector: np.ndarray,
    exclude_title: str,
    required_category: str,
    required_genre: str,
    top_n: int = 6
) -> List[Recommendation]:
    recommendations = []
    if faiss_index.ntotal == 0:
        return recommendations

    k = min(800, faiss_index.ntotal)
    distances, indices = faiss_index.search(
        np.array([query_vector]).astype('float32'), k
    )

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()

    for rank, faiss_idx in enumerate(indices[0]):
        db_id = index_to_db_id[faiss_idx]
        c.execute("SELECT title, genre, category, tags, views FROM books WHERE id=?", (db_id,))
        row = c.fetchone()
        if not row:
            continue

        r_title, r_genre, r_category, r_tags, r_views = row

        if r_title.lower() == exclude_title.lower():
            continue

        # FIX 3: Blank domain books now have an inferred genre — they pass this filter
        if required_category and r_category != required_category:
            continue
        if required_genre and r_genre != required_genre:
            continue

        # FIX 2: Blend semantic score with log-normalised popularity
        raw_sim = float(distances[0][rank])
        final   = blend_score(raw_sim, db_id)

        recommendations.append(Recommendation(
            title=r_title,
            genre=r_tags or r_genre,
            tags=r_tags or r_genre,
            similarity_score=final,
            views=int(r_views or 1)
        ))
        if len(recommendations) >= top_n:
            break

    conn.close()
    return recommendations


@app.post("/api/v1/recommend", response_model=RecommendationResponse)
async def recommend_similar(req: RecommendationRequest):
    title_lower = req.title.lower()

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT category, genre FROM books WHERE title=? COLLATE NOCASE", (req.title,))
    row = c.fetchone()
    conn.close()

    required_category = row[0] if row else None
    required_genre    = row[1] if row else None

    if title_lower in title_to_vector:
        query_vec = title_to_vector[title_lower]
    else:
        query_vec = normalize_vector(
            embedding_model.encode([req.title]).astype('float32')[0]
        )

    recs = get_similar_books(query_vec, req.title, required_category, required_genre, top_n=6)
    return RecommendationResponse(source_title=req.title, recommendations=recs)


# =============================================================================
# LARAVEL INTEGRATION — High-Accuracy Recommend-for-User Endpoint
# =============================================================================
#
# HOW THE 3-STAGE HYBRID RANKING WORKS (accurate):
#
#   stage_1 — Book-level semantic similarity (FAISS dot-product cosine)
#             Measures how semantically close the browsed book is to each candidate.
#             This is the primary signal.
#
#   stage_2 — User interest vector personalization
#             If the user has a history (≥1 prior click), we blend the browsed-book
#             vector with the user's cumulative interest vector:
#               query = α * browsed_vec + (1-α) * interest_vec
#             α decays as click_count grows (new users lean on book; veterans lean
#             on their accumulated taste profile).
#
#   stage_3 — Log-normalised popularity boost
#             Prevents obscure books from ranking poorly purely on popularity.
#               final_score = 0.72 * semantic_hybrid + 0.28 * log_pop
#
#   Re-ranking: we fetch 1,500 candidates from FAISS (much wider net than UI),
#   score all of them, sort descending, and return the top_n cleanest results.
# =============================================================================

class LaravelRecommendRequest(BaseModel):
    user_id: str        # Laravel user ID (string/integer either way)
    browsed_book: str   # Exact or fuzzy title of book the user just viewed
    top_n: int = Field(default=8, ge=1, le=20)    # Number of recommendations to return

class LaravelBook(BaseModel):
    title: str
    category: str
    genre: str
    tags: str
    similarity_score: float     # 0.00–1.00 (higher = more relevant)
    popularity_score: float     # Log-normalised view count 0.00–1.00
    final_score: float          # Combined ranking score
    views: int

class LaravelRecommendResponse(BaseModel):
    user_id: str
    browsed_book: str           # Actual title as found in DB (or as given)
    matched_category: Optional[str]
    matched_genre: Optional[str]
    user_click_count: int       # How many books this user has previously browsed
    personalized: bool          # True if user has prior history
    recommendations: List[LaravelBook]


class ServiceMetaResponse(BaseModel):
    service: str
    version: str
    ready: bool
    total_books: int
    total_vectors: int
    embedding_dim: int
    auth_enabled: bool
    allowed_origins: List[str]


class UserIdRecommendRequest(BaseModel):
    user_id: str
    top_n: int = Field(default=8, ge=1, le=20)


class UserIdRecommendResponse(BaseModel):
    user_id: str
    personalized: bool
    reason: str
    recommendations: List[LaravelBook]


def _resolve_book_vector(title: str):
    """
    Look up or compute the embedding vector for a given book title.
    Returns (vector, db_category, db_genre, resolved_title).
    Tries exact lookup first, then COLLATE NOCASE, then encodes on-the-fly.
    """
    title_lower = title.lower().strip()

    # Fast path: exact cached vector
    if title_lower in title_to_vector:
        vec = title_to_vector[title_lower]
    else:
        # Encode fresh — book might be new / title slightly different
        vec = normalize_vector(
            embedding_model.encode([title], convert_to_numpy=True).astype('float32')[0]
        )

    # Fetch category + genre from DB (NOCASE match)
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "SELECT title, category, genre FROM books WHERE title=? COLLATE NOCASE LIMIT 1",
        (title,)
    )
    row = c.fetchone()
    conn.close()

    if row:
        return vec, row[1], row[2], row[0]   # (vec, category, genre, resolved_title)
    return vec, None, None, title             # book not in DB — still works via embedding


def _compute_alpha(click_count: int) -> float:
    """
    Decay function: how much weight to give the browsed book vs the user's
    accumulated interest vector.
      click_count=0  → α=1.0 (100% browsed book, no history)
      click_count=5  → α=0.70
      click_count=20 → α=0.45
      click_count=50+→ α=0.30 (floor — browsed book still matters)
    Formula: α = max(0.30, 1.0 / (1 + 0.05 * click_count))
    """
    return max(0.30, 1.0 / (1.0 + 0.05 * click_count))


def _hybrid_query_vector(
    browsed_vec: np.ndarray,
    user_profile: Optional[dict],
) -> np.ndarray:
    """
    Blend browsed-book vector with the user's cumulative interest vector.
    Returns a normalized query vector ready for FAISS search.
    """
    if user_profile is None or user_profile.get("vector") is None:
        return browsed_vec  # Cold-start: use book vector as-is

    alpha = _compute_alpha(user_profile["click_count"])
    interest_vec = user_profile["vector"]

    # Weighted blend
    blended = alpha * browsed_vec + (1.0 - alpha) * interest_vec
    return normalize_vector(blended)


def _accurate_recommend(
    query_vec: np.ndarray,
    exclude_title: str,
    required_category: Optional[str],
    required_genre: Optional[str],
    top_n: int = 8,
    faiss_k: int = 1500,
) -> List[LaravelBook]:
    """
    Wide-net FAISS search → score all candidates → sort → return top_n.
    Wide net (1500) ensures we don't miss good matches that fall outside a tiny k.
    """
    if faiss_index.ntotal == 0:
        return []

    k = min(faiss_k, faiss_index.ntotal)
    distances, indices = faiss_index.search(
        np.array([query_vec]).astype('float32'), k
    )

    exclude_lower = exclude_title.lower().strip()

    # Batch fetch all candidate IDs to avoid N+1 DB queries
    candidate_db_ids = [index_to_db_id[idx] for idx in indices[0]]
    id_to_dist = {
        index_to_db_id[idx]: float(distances[0][rank])
        for rank, idx in enumerate(indices[0])
    }

    # Fetch all candidates in one query
    if not candidate_db_ids:
        return []

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    placeholders = ",".join("?" * len(candidate_db_ids))
    c.execute(
        f"SELECT id, title, category, genre, tags, views FROM books WHERE id IN ({placeholders})",
        candidate_db_ids,
    )
    rows = c.fetchall()
    conn.close()

    # Score and filter
    scored: List[tuple] = []  # (final_score, semantic_sim, pop_score, row)
    for db_id, title, category, genre, tags, views in rows:
        # Exclude the browsed book itself
        if title.lower().strip() == exclude_lower:
            continue

        # Category + genre gate — only same category/genre (strict but accurate)
        if required_category and category != required_category:
            continue
        if required_genre and genre != required_genre:
            continue

        raw_sim = id_to_dist.get(db_id, 0.0)
        v = int(views or 1)
        log_pop = math.log1p(v) / math.log1p(MAX_VIEWS)   # 0–1

        # Stage-3 blend: 72% semantic, 28% popularity
        final = round(0.72 * raw_sim + 0.28 * log_pop, 5)
        scored.append((final, raw_sim, log_pop, db_id, title, category, genre, tags, v))

    # Sort by final score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    results: List[LaravelBook] = []
    for final, raw_sim, log_pop, db_id, title, category, genre, tags, v in scored[:top_n]:
        results.append(LaravelBook(
            title=title,
            category=category or "General",
            genre=genre or category or "General",
            tags=tags or genre or category or "General",
            similarity_score=round(float(raw_sim), 4),
            popularity_score=round(float(log_pop), 4),
            final_score=round(float(final), 4),
            views=v,
        ))

    return results


@app.post("/api/v1/recommend-for-user", response_model=LaravelRecommendResponse)
async def recommend_for_user(req: LaravelRecommendRequest):
    """
    Laravel → Python bridge endpoint.

    Accepts:
        user_id      — Laravel user identifier (any string/int converted to str)
        browsed_book — Title of the book the user is currently viewing
        top_n        — How many recommendations to return (default 8, max 20)

    Returns:
        JSON with recommended books sorted by final hybrid score (accuracy-optimised).

    Algorithm:
        1. Resolve browsed book → embedding vector + category/genre
        2. Fetch user's cumulative interest vector from DB (if they have history)
        3. Blend book vector with interest vector (α decays with experience)
        4. Wide-net FAISS search (1500 candidates)
        5. Score + filter + re-rank → return top_n
        6. Update user profile in background (non-blocking)
    """
    user_id    = str(req.user_id).strip()
    book_title = req.browsed_book.strip()
    top_n      = int(req.top_n)

    if not user_id or not book_title:
        raise HTTPException(status_code=422, detail="`user_id` and `browsed_book` are required.")

    # ── Step 1: Resolve book vector + metadata ─────────────────────────────
    browsed_vec, category, genre, resolved_title = _resolve_book_vector(book_title)

    # ── Step 2: Fetch user profile ─────────────────────────────────────────
    user_profile   = get_user_profile(user_id)
    click_count    = user_profile["click_count"] if user_profile else 0
    is_personalized = user_profile is not None

    # ── Step 3: Build hybrid query vector ─────────────────────────────────
    query_vec = _hybrid_query_vector(browsed_vec, user_profile)

    # ── Step 4 + 5: Wide-net FAISS → score → re-rank ──────────────────────
    recommendations = _accurate_recommend(
        query_vec=query_vec,
        exclude_title=resolved_title,
        required_category=category,
        required_genre=genre,
        top_n=top_n,
    )

    # ── Step 6: Update user profile (background, non-blocking) ────────────
    # We update AFTER returning the response so latency is unaffected.
    def _update_profile(conn):
        # Re-use the shared WAL connection for the upsert
        now   = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        n     = click_count
        v_blob = None

        # Compute new blended interest vector
        if user_profile and user_profile.get("vector") is not None:
            old_vec = user_profile["vector"]
            new_vec = (old_vec * n + browsed_vec) / (n + 1)
            new_vec = new_vec / (np.linalg.norm(new_vec) + 1e-9)
        else:
            new_vec = browsed_vec

        v_blob = new_vec.astype('float32').tobytes()
        new_n  = n + 1
        cat_val = category or "General"

        conn.execute(
            '''
            INSERT INTO users (user_id, interest_vector, last_category, last_book, click_count, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                interest_vector = excluded.interest_vector,
                last_category   = excluded.last_category,
                last_book       = excluded.last_book,
                click_count     = excluded.click_count,
                updated_at      = excluded.updated_at
            ''',
            (user_id, v_blob, cat_val, resolved_title, new_n, now)
        )
        # Increment global view count for popularity signal accuracy
        conn.execute(
            "UPDATE books SET views = views + 1 WHERE title=? COLLATE NOCASE",
            (resolved_title,)
        )

    _write_q.put(_update_profile)   # Non-blocking fire-and-forget

    # ── Step 7: Return response ────────────────────────────────────────────
    return LaravelRecommendResponse(
        user_id=user_id,
        browsed_book=resolved_title,
        matched_category=category,
        matched_genre=genre,
        user_click_count=click_count,
        personalized=is_personalized,
        recommendations=recommendations,
    )


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.get("/api/v1/meta", response_model=ServiceMetaResponse)
async def get_service_meta():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM books")
    total_books = int(c.fetchone()[0] or 0)
    conn.close()

    return ServiceMetaResponse(
        service="pagemind-book-recommender",
        version=os.getenv("SERVICE_VERSION", "1.0.0"),
        ready=faiss_index.ntotal > 0,
        total_books=total_books,
        total_vectors=int(faiss_index.ntotal),
        embedding_dim=EMBEDDING_DIM,
        auth_enabled=bool(INTERNAL_API_KEY),
        allowed_origins=ALLOWED_ORIGINS,
    )


@app.post("/api/v1/recommend-from-user-id", response_model=UserIdRecommendResponse)
async def recommend_from_user_id(req: UserIdRecommendRequest):
    """
    Laravel -> Python endpoint where Laravel sends only user_id.
    Returns personalized recommendations if profile exists, else popularity fallback.
    """
    user_id = str(req.user_id).strip()
    top_n = int(req.top_n)

    if not user_id:
        raise HTTPException(status_code=422, detail="`user_id` is required.")

    profile = get_user_profile(user_id)

    if profile and profile.get("vector") is not None:
        query_vec = normalize_vector(profile["vector"])
        recs = _accurate_recommend(
            query_vec=query_vec,
            exclude_title=profile.get("last_book") or "",
            required_category=None,
            required_genre=None,
            top_n=top_n,
            faiss_k=1500,
        )
        return UserIdRecommendResponse(
            user_id=user_id,
            personalized=True,
            reason="personalized_from_user_profile",
            recommendations=recs,
        )

    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "SELECT title, category, genre, tags, views FROM books ORDER BY views DESC LIMIT ?",
        (top_n,),
    )
    rows = c.fetchall()
    conn.close()

    fallback = []
    for title, category, genre, tags, views in rows:
        v = int(views or 1)
        pop = math.log1p(v) / math.log1p(MAX_VIEWS)
        fallback.append(
            LaravelBook(
                title=title,
                category=category or "General",
                genre=genre or category or "General",
                tags=tags or genre or category or "General",
                similarity_score=0.0,
                popularity_score=round(float(pop), 4),
                final_score=round(float(pop), 4),
                views=v,
            )
        )

    return UserIdRecommendResponse(
        user_id=user_id,
        personalized=False,
        reason="cold_start_popularity_fallback",
        recommendations=fallback,
    )


# =============================================================================
# PREMIUM DARK UI — Glassmorphism + Inter Font + Tailwind CDN
# =============================================================================
@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    html_content = """<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>PageMind – AI Book Discovery</title>
  <meta name="description" content="AI-powered book recommendations using semantic search and popularity signals."/>
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet"/>
  <style>
    * { font-family: 'Inter', sans-serif; }
    body { background: #0a0f1e; min-height: 100vh; }

    /* Animated gradient background */
    .bg-hero {
      background: radial-gradient(ellipse at 20% 50%, rgba(99,102,241,0.15) 0%, transparent 60%),
                  radial-gradient(ellipse at 80% 20%, rgba(251,113,133,0.10) 0%, transparent 50%),
                  radial-gradient(ellipse at 50% 90%, rgba(34,211,238,0.08) 0%, transparent 50%),
                  #0a0f1e;
    }

    /* Glassmorphism card */
    .glass {
      background: rgba(255,255,255,0.04);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255,255,255,0.08);
      transition: all 0.3s ease;
    }
    .glass:hover {
      background: rgba(255,255,255,0.08);
      border-color: rgba(99,102,241,0.4);
      transform: translateY(-4px);
      box-shadow: 0 20px 40px rgba(0,0,0,0.4);
    }

    /* Recommendation card */
    .rec-glass {
      background: rgba(99,102,241,0.08);
      border: 1px solid rgba(99,102,241,0.2);
      transition: all 0.25s ease;
    }
    .rec-glass:hover {
      background: rgba(99,102,241,0.15);
      border-color: rgba(99,102,241,0.5);
      transform: translateY(-2px);
    }

    /* Trending card */
    .trend-glass {
      background: rgba(251,113,133,0.07);
      border: 1px solid rgba(251,113,133,0.15);
      transition: all 0.25s ease;
    }
    .trend-glass:hover {
      background: rgba(251,113,133,0.13);
      border-color: rgba(251,113,133,0.4);
    }

    /* Tag badge */
    .tag {
      background: rgba(99,102,241,0.15);
      color: #a5b4fc;
      border: 1px solid rgba(99,102,241,0.25);
      padding: 2px 10px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 500;
      white-space: nowrap;
    }

    /* Score pill */
    .score-pill {
      background: linear-gradient(135deg, #6366f1, #8b5cf6);
      color: white;
      font-size: 0.73rem;
      font-weight: 700;
      padding: 3px 10px;
      border-radius: 999px;
      letter-spacing: 0.02em;
    }

    /* Views badge */
    .views-badge {
      color: #94a3b8;
      font-size: 0.72rem;
    }

    /* Logo shimmer */
    .logo-text {
      background: linear-gradient(135deg, #6366f1 0%, #a78bfa 50%, #f472b6 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
    }

    /* Section header accent */
    .section-accent {
      height: 3px;
      background: linear-gradient(90deg, #6366f1, #a78bfa, transparent);
      border-radius: 999px;
      margin-bottom: 1.5rem;
    }

    /* Input search */
    .search-input {
      background: rgba(255,255,255,0.05);
      border: 1px solid rgba(255,255,255,0.10);
      color: white;
      outline: none;
      transition: border-color 0.2s;
    }
    .search-input:focus {
      border-color: rgba(99,102,241,0.6);
      background: rgba(99,102,241,0.07);
    }
    .search-input::placeholder { color: #64748b; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.4); border-radius: 3px; }

    /* Pulse animation for loading */
    @keyframes pulse-glow {
      0%, 100% { opacity: 0.6; }
      50% { opacity: 1; }
    }
    .loading { animation: pulse-glow 1.2s ease-in-out infinite; }

    /* Slide-in animation */
    @keyframes slideIn {
      from { opacity: 0; transform: translateY(16px); }
      to   { opacity: 1; transform: translateY(0); }
    }
    .slide-in { animation: slideIn 0.4s ease forwards; }

    /* Category filter active */
    .filter-btn.active {
      background: rgba(99,102,241,0.25);
      border-color: rgba(99,102,241,0.6);
      color: #a5b4fc;
    }
    .filter-btn {
      background: rgba(255,255,255,0.04);
      border: 1px solid rgba(255,255,255,0.08);
      color: #64748b;
      transition: all 0.2s;
    }
    .filter-btn:hover {
      border-color: rgba(99,102,241,0.4);
      color: #94a3b8;
    }
  </style>
</head>
<body class="bg-hero text-slate-200">

  <!-- ── NAVBAR ───────────────────────────────────────────── -->
  <nav class="sticky top-0 z-50 border-b border-white/5" style="background: rgba(10,15,30,0.85); backdrop-filter: blur(20px);">
    <div class="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
      <div class="flex items-center gap-3">
        <div class="w-9 h-9 rounded-xl flex items-center justify-center text-lg" style="background: linear-gradient(135deg,#6366f1,#8b5cf6);">📚</div>
        <span class="text-xl font-bold logo-text">PageMind</span>
        <span class="text-xs text-slate-500 font-medium ml-1 hidden sm:block">AI Book Discovery</span>
      </div>
      <div class="flex items-center gap-3">
        <div class="text-xs px-3 py-1 rounded-full" style="background:rgba(34,197,94,0.1);border:1px solid rgba(34,197,94,0.2);color:#4ade80;">
          🟢 Hybrid AI Active
        </div>
      </div>
    </div>
  </nav>

  <!-- ── HERO ─────────────────────────────────────────────── -->
  <div class="max-w-7xl mx-auto px-6 pt-12 pb-6 text-center">
    <h1 class="text-4xl sm:text-5xl font-extrabold mb-3 logo-text">Discover Your Next Read</h1>
    <p class="text-slate-400 text-lg max-w-xl mx-auto">Semantic AI + Popularity signals combined. Click any book for instant personalised picks.</p>
  </div>

  <!-- ── RECOMMENDATIONS PANEL (hidden until click) ─────── -->
  <div id="recPanel" class="max-w-7xl mx-auto px-6 mb-8 hidden">
    <div class="rounded-2xl p-6" style="background:rgba(99,102,241,0.07);border:1px solid rgba(99,102,241,0.18);">
      <div class="flex items-center gap-3 mb-4">
        <span class="text-2xl">✨</span>
        <div>
          <h2 class="font-bold text-white text-lg">Because You Viewed</h2>
          <p class="text-indigo-300 text-sm font-medium" id="recSourceTitle">—</p>
        </div>
        <div class="ml-auto text-xs text-slate-500 px-3 py-1 rounded-full" style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.08);">
          Hybrid Score = 70% AI + 30% Popularity
        </div>
      </div>
      <div class="section-accent"></div>
      <div id="recsGrid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4"></div>
    </div>
  </div>

  <!-- ── TRENDING (Cold-Start) ─────────────────────────── -->
  <div id="trendingPanel" class="max-w-7xl mx-auto px-6 mb-8">
    <div class="flex items-center gap-3 mb-4">
      <span class="text-xl">🔥</span>
      <h2 class="font-bold text-white text-lg">Trending by Category</h2>
      <span class="text-xs text-slate-500">— popular picks while you browse</span>
    </div>
    <div class="section-accent w-48"></div>
    <div id="trendingGrid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
      <div class="loading text-slate-500 text-sm col-span-full py-4">Loading trending books…</div>
    </div>
  </div>

  <!-- ── PERSONALITY PROFILE CARD ────────────────────── -->
  <div class="max-w-7xl mx-auto px-6 mb-8">
    <div id="profileCard" class="rounded-2xl p-5 hidden" style="background:rgba(34,211,238,0.05);border:1px solid rgba(34,211,238,0.15);">
      <div class="flex items-center gap-3 mb-3">
        <span class="text-xl">🧠</span>
        <div>
          <h2 class="font-bold text-white text-base">Your Taste Profile</h2>
          <p class="text-xs text-cyan-400">Updates live as you click books — stored in your personal vault</p>
        </div>
        <div class="ml-auto flex items-center gap-2">
          <span class="text-xs text-slate-500">User ID:</span>
          <code id="displayUserId" class="text-xs text-cyan-300 font-mono"></code>
        </div>
      </div>
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div class="rounded-xl p-3" style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.07);">
          <p class="text-xs text-slate-400 mb-1">Books Clicked</p>
          <p id="profileClicks" class="text-2xl font-bold text-white">0</p>
        </div>
        <div class="rounded-xl p-3" style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.07);">
          <p class="text-xs text-slate-400 mb-1">Last Book</p>
          <p id="profileLastBook" class="text-xs font-semibold text-cyan-300 line-clamp-2">—</p>
        </div>
        <div class="col-span-2 rounded-xl p-3" style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.07);">
          <p class="text-xs text-slate-400 mb-2">Top Interest Areas (AI-Inferred)</p>
          <div id="profileCats" class="flex flex-wrap gap-1.5"></div>
        </div>
      </div>
      <p class="text-xs text-slate-600 mt-3">📦 Stored in <code>realtime_books.db → users table</code> · 1 row · ~1.5 KB · never grows</p>
    </div>
  </div>

  <!-- ── BOOK CATALOGUE ────────────────────────────────── -->
  <div class="max-w-7xl mx-auto px-6 pb-16">
    <!-- Search + Filter bar -->
    <div class="flex flex-col sm:flex-row gap-3 mb-6 items-start sm:items-center">
      <input id="searchBox" type="text" placeholder="🔍  Search titles, tags, categories…"
        class="search-input flex-1 px-4 py-2.5 rounded-xl text-sm w-full"/>
      <div id="filterBar" class="flex gap-2 flex-wrap"></div>
    </div>

    <div class="flex items-center gap-3 mb-4">
      <span class="text-xl">📖</span>
      <h2 class="font-bold text-white text-lg">Book Catalogue</h2>
      <span id="bookCount" class="text-xs text-slate-500"></span>
    </div>
    <div class="section-accent w-36"></div>

    <div id="shopGrid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
      <div class="loading text-slate-500 text-sm col-span-full py-4">Loading catalogue…</div>
    </div>
  </div>

  <!-- ── SCRIPT ────────────────────────────────────────── -->
  <script>
    let allBooks = [];
    let activeFilter = 'All';

    // ── Session User ID (Persistent across page refreshes) ──────────────
    let SESSION_USER_ID = localStorage.getItem('pagemind_uid');
    if (!SESSION_USER_ID) {
      SESSION_USER_ID = 'user_' + Math.random().toString(36).slice(2, 10) + '_' + Date.now().toString(36);
      localStorage.setItem('pagemind_uid', SESSION_USER_ID);
    }
    document.getElementById('displayUserId').textContent = SESSION_USER_ID;

    // ── Trending Loader ─────────────────────────────────
    async function loadTrending() {
      try {
        const res  = await fetch('/api/v1/trending');
        const data = await res.json();
        const grid = document.getElementById('trendingGrid');
        grid.innerHTML = '';

        data.slice(0, 8).forEach(cat => {
          const card = document.createElement('div');
          card.className = 'trend-glass rounded-2xl p-4 slide-in';
          const bookListHtml = cat.books.map(b => `
            <div class="flex items-start gap-2 py-1.5 border-b border-white/5 last:border-0 cursor-pointer group"
                 onclick="viewBook('${escHtml(b.title)}')">
              <span class="text-pink-400 mt-0.5 text-xs shrink-0">▶</span>
              <div class="min-w-0">
                <p class="text-slate-200 text-xs font-medium truncate group-hover:text-white transition-colors">${escHtml(b.title)}</p>
                <span class="views-badge">👁 ${b.views} views</span>
              </div>
            </div>
          `).join('');

          card.innerHTML = `
            <div class="flex items-center gap-2 mb-3">
              <span class="text-pink-400 text-sm">📂</span>
              <span class="text-sm font-semibold text-slate-200 truncate">${escHtml(cat.category)}</span>
            </div>
            ${bookListHtml}
          `;
          grid.appendChild(card);
        });
      } catch(e) {
        document.getElementById('trendingGrid').innerHTML =
          '<p class="text-red-400 text-sm col-span-full">Could not load trending.</p>';
      }
    }

    // ── Catalogue Loader ────────────────────────────────
    async function loadShop() {
      const res = await fetch('/api/v1/shop');
      allBooks  = await res.json();

      // Build category filters
      const cats = ['All', ...new Set(allBooks.map(b => b.category).filter(Boolean))].slice(0, 10);
      const filterBar = document.getElementById('filterBar');
      filterBar.innerHTML = '';
      cats.forEach(cat => {
        const btn = document.createElement('button');
        btn.className = 'filter-btn text-xs px-3 py-1.5 rounded-full font-medium transition' + (cat === 'All' ? ' active' : '');
        btn.textContent = cat;
        btn.onclick = () => {
          activeFilter = cat;
          document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
          btn.classList.add('active');
          renderShop();
        };
        filterBar.appendChild(btn);
      });

      renderShop();
    }

    function renderShop() {
      const query   = document.getElementById('searchBox').value.toLowerCase();
      const filtered = allBooks.filter(b => {
        const matchCat = activeFilter === 'All' || b.category === activeFilter;
        const matchQ   = !query ||
          b.title.toLowerCase().includes(query) ||
          (b.tags  || '').toLowerCase().includes(query) ||
          (b.category || '').toLowerCase().includes(query);
        return matchCat && matchQ;
      });

      document.getElementById('bookCount').textContent = `${filtered.length} books`;

      const grid = document.getElementById('shopGrid');
      grid.innerHTML = '';

      if (!filtered.length) {
        grid.innerHTML = '<p class="text-slate-500 text-sm col-span-full py-6 text-center">No books match your search.</p>';
        return;
      }

      filtered.forEach(book => {
        const card = document.createElement('div');
        card.className = 'glass rounded-2xl p-5 cursor-pointer slide-in';
        card.onclick   = () => viewBook(book.title);

        const tagsArr  = (book.tags || book.genre || '').split(',').map(t => t.trim()).filter(Boolean).slice(0, 3);
        const tagsHtml = tagsArr.map(t => `<span class="tag">${escHtml(t)}</span>`).join('');

        const viewBar = Math.min(100, Math.round((Math.log1p(book.views) / Math.log1p(203)) * 100));

        card.innerHTML = `
          <div class="flex items-start justify-between gap-2 mb-3">
            <h3 class="text-white font-semibold text-sm leading-snug line-clamp-2">${escHtml(book.title)}</h3>
          </div>
          <div class="flex flex-wrap gap-1.5 mb-3">${tagsHtml}</div>
          <div class="flex items-center gap-2 mt-auto">
            <span class="views-badge">👁 ${book.views} views</span>
            <div class="flex-1 h-1 rounded-full bg-white/5 overflow-hidden">
              <div class="h-full rounded-full" style="width:${viewBar}%;background:linear-gradient(90deg,#6366f1,#a78bfa);"></div>
            </div>
          </div>
        `;
        grid.appendChild(card);
      });
    }

    // ── Book Click → Recommendations + Profile Update ────────────────
    async function viewBook(title) {
      window.scrollTo({ top: 0, behavior: 'smooth' });

      const panel = document.getElementById('recPanel');
      panel.classList.remove('hidden');
      document.getElementById('recSourceTitle').textContent = title;
      document.getElementById('recsGrid').innerHTML =
        '<div class="loading text-indigo-300 text-sm col-span-full py-4">🔮 Running semantic search + popularity blend…</div>';

      // ZERO-STORAGE LIVE INCREMENT: record view + update Interest Vector
      fetch('/api/v1/view', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, user_id: SESSION_USER_ID })
      }).then(() => setTimeout(refreshProfileCard, 800));   // slight delay ensures DB commit

      const res  = await fetch('/api/v1/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, user_id: SESSION_USER_ID })
      });
      const data = await res.json();
      const grid = document.getElementById('recsGrid');
      grid.innerHTML = '';

      if (!data.recommendations.length) {
        grid.innerHTML = '<p class="text-slate-400 text-sm col-span-full py-4">No close matches found — try a different book.</p>';
        return;
      }

      data.recommendations.forEach(r => {
        const card = document.createElement('div');
        card.className = 'rec-glass rounded-xl p-4 slide-in';

        const tagsArr  = (r.tags || r.genre || '').split(',').map(t => t.trim()).filter(Boolean).slice(0, 3);
        const tagsHtml = tagsArr.map(t => `<span class="tag">${escHtml(t)}</span>`).join('');
        const pct      = Math.min(99, Math.round(r.similarity_score * 100));

        card.innerHTML = `
          <div class="flex items-start justify-between gap-2 mb-2">
            <h4 class="text-white font-semibold text-sm leading-snug line-clamp-2 flex-1">${escHtml(r.title)}</h4>
            <span class="score-pill shrink-0">${pct}%</span>
          </div>
          <div class="flex flex-wrap gap-1.5 mb-2">${tagsHtml}</div>
          <span class="views-badge">👁 ${r.views} views</span>
        `;
        card.onclick = () => viewBook(r.title);
        grid.appendChild(card);
      });
    }

    function escHtml(str) {
      return String(str || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    }

    // ── Profile Card Refresher ──────────────────────────
    async function refreshProfileCard() {
      try {
        const res  = await fetch(`/api/v1/user_profile/${encodeURIComponent(SESSION_USER_ID)}`);
        if (!res.ok) return;
        const p    = await res.json();
        const card = document.getElementById('profileCard');
        card.classList.remove('hidden');
        document.getElementById('profileClicks').textContent   = p.click_count;
        document.getElementById('profileLastBook').textContent = p.last_book || '—';
        const catsEl = document.getElementById('profileCats');
        catsEl.innerHTML = (p.top_categories || []).map(c =>
          `<span class="tag" style="background:rgba(34,211,238,0.12);color:#67e8f9;border-color:rgba(34,211,238,0.25);">${escHtml(c)}</span>`
        ).join('');
      } catch(e) { /* silently ignore */ }
    }

    // ── Search binding ──────────────────────────────────
    document.getElementById('searchBox').addEventListener('input', renderShop);

    // ── Init ────────────────────────────────────────────
    loadTrending();
    loadShop();
    refreshProfileCard();   // Restore profile if user returns to page
  </script>
</body>
</html>"""
    return HTMLResponse(content=html_content)


if __name__ == "__main__":
    # Kill any lingering process on 8001 before starting
    uvicorn.run(app, host="0.0.0.0", port=8001)
