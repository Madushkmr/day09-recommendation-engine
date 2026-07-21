"""SQLite schema and data-access helpers."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "app.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    subcategory TEXT NOT NULL,
    price_tier TEXT NOT NULL,
    price REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    signup_cohort TEXT
);

CREATE TABLE IF NOT EXISTS interactions (
    interaction_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    rating REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    n_users INTEGER,
    n_products INTEGER,
    n_interactions INTEGER,
    cold_start_threshold INTEGER,
    metrics_json TEXT
);

CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    rank INTEGER NOT NULL,
    score REAL NOT NULL,
    strategy TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_reco_run ON recommendations(run_id);
CREATE INDEX IF NOT EXISTS idx_interactions_user ON interactions(user_id);
"""


@contextmanager
def get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def clear_catalog(conn):
    conn.execute("DELETE FROM interactions")
    conn.execute("DELETE FROM users")
    conn.execute("DELETE FROM products")


def load_products(conn, products):
    conn.executemany(
        "INSERT INTO products (product_id, name, category, subcategory, price_tier, price) "
        "VALUES (:product_id, :name, :category, :subcategory, :price_tier, :price)",
        products,
    )


def load_users(conn, users):
    conn.executemany(
        "INSERT INTO users (user_id, signup_cohort) VALUES (:user_id, :signup_cohort)",
        users,
    )


def load_interactions(conn, interactions):
    conn.executemany(
        "INSERT INTO interactions (interaction_id, user_id, product_id, event_type, rating) "
        "VALUES (:interaction_id, :user_id, :product_id, :event_type, :rating)",
        interactions,
    )


def fetch_all_products(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM products").fetchall()]


def fetch_all_users(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM users").fetchall()]


def fetch_all_interactions(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM interactions").fetchall()]


def create_run(conn, n_users, n_products, n_interactions, cold_start_threshold):
    cur = conn.execute(
        "INSERT INTO runs (created_at, n_users, n_products, n_interactions, cold_start_threshold, metrics_json) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(), n_users, n_products, n_interactions,
         cold_start_threshold, "{}"),
    )
    return cur.lastrowid


def set_run_metrics(conn, run_id, metrics: dict):
    conn.execute("UPDATE runs SET metrics_json = ? WHERE run_id = ?",
                 (json.dumps(metrics), run_id))


def save_recommendations(conn, run_id, recs):
    """recs: list of dicts with user_id, product_id, rank, score, strategy"""
    conn.executemany(
        "INSERT INTO recommendations (run_id, user_id, product_id, rank, score, strategy) "
        "VALUES (:run_id, :user_id, :product_id, :rank, :score, :strategy)",
        [{**r, "run_id": run_id} for r in recs],
    )


def latest_run(conn):
    row = conn.execute("SELECT * FROM runs ORDER BY run_id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def get_run(conn, run_id):
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def list_runs(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM runs ORDER BY run_id ASC").fetchall()]


def get_recommendations_for_run(conn, run_id, user_id=None):
    if user_id is not None:
        rows = conn.execute(
            "SELECT * FROM recommendations WHERE run_id = ? AND user_id = ? ORDER BY rank ASC",
            (run_id, user_id),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM recommendations WHERE run_id = ? ORDER BY user_id ASC, rank ASC",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]
