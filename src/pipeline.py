"""Orchestration: ingest -> fit models -> route each user via StrategySelector
-> persist recommendations -> evaluate -> persist metrics."""
import csv
import os

from . import db
from .collaborative import CollaborativeRecommender
from .content_based import ContentBasedRecommender
from .strategy_selector import StrategySelector
from . import evaluation

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_COLD_START_THRESHOLD = 5
DEFAULT_K = 5


def _read_csv(name):
    path = os.path.join(DATA_DIR, name)
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ingest():
    """Load products/users/interactions CSVs into SQLite, replacing any
    previously ingested catalog."""
    products = [
        {**p, "product_id": int(p["product_id"]), "price": float(p["price"])}
        for p in _read_csv("products.csv")
    ]
    users = [{**u, "user_id": int(u["user_id"])} for u in _read_csv("users.csv")]
    interactions = [
        {
            **i,
            "interaction_id": int(i["interaction_id"]),
            "user_id": int(i["user_id"]),
            "product_id": int(i["product_id"]),
            "rating": float(i["rating"]),
        }
        for i in _read_csv("interactions.csv")
    ]

    db.init_db()
    with db.get_conn() as conn:
        db.clear_catalog(conn)
        db.load_products(conn, products)
        db.load_users(conn, users)
        db.load_interactions(conn, interactions)

    return {"n_products": len(products), "n_users": len(users), "n_interactions": len(interactions)}


def run_recommendation_pass(k=DEFAULT_K, cold_start_threshold=DEFAULT_COLD_START_THRESHOLD, run_eval=True):
    """Fits both recommenders, routes every user through the StrategySelector,
    persists a new run + its recommendations, evaluates the run, and stores
    the metrics on the run row. Returns the run summary dict."""
    db.init_db()
    with db.get_conn() as conn:
        products = db.fetch_all_products(conn)
        users = db.fetch_all_users(conn)
        interactions = db.fetch_all_interactions(conn)

    if not products or not users:
        raise RuntimeError("No data loaded - run ingest first.")

    product_ids = [p["product_id"] for p in products]
    products_by_id = {p["product_id"]: p for p in products}

    collaborative = CollaborativeRecommender().fit(interactions, product_ids)
    content_based = ContentBasedRecommender().fit(products)
    selector = StrategySelector(collaborative, content_based, interactions, products,
                                 cold_start_threshold=cold_start_threshold)

    recs_to_save = []
    for user in users:
        uid = user["user_id"]
        recs, strategy = selector.recommend_for_user(uid, k=k)
        for rank, (pid, score) in enumerate(recs, start=1):
            recs_to_save.append({
                "user_id": uid, "product_id": pid, "rank": rank,
                "score": score, "strategy": strategy,
            })

    with db.get_conn() as conn:
        run_id = db.create_run(conn, len(users), len(products), len(interactions), cold_start_threshold)
        db.save_recommendations(conn, run_id, recs_to_save)

    metrics = {}
    if run_eval:
        accuracy = evaluation.leave_one_out_eval(interactions, product_ids, k=k)
        coverage = evaluation.catalog_coverage(recs_to_save, len(products))
        diversity = evaluation.intra_list_diversity(recs_to_save, products_by_id)
        strategy_counts = evaluation.strategy_distribution(recs_to_save)
        metrics = {
            "accuracy": accuracy,
            "coverage": coverage,
            "diversity": diversity,
            "strategy_distribution": strategy_counts,
            "k": k,
        }
        with db.get_conn() as conn:
            db.set_run_metrics(conn, run_id, metrics)

    return {"run_id": run_id, "n_recommendations": len(recs_to_save), "metrics": metrics}


def report(run_id=None):
    with db.get_conn() as conn:
        run = db.get_run(conn, run_id) if run_id else db.latest_run(conn)
        if not run:
            return None
        recs = db.get_recommendations_for_run(conn, run["run_id"])
        products = {p["product_id"]: p for p in db.fetch_all_products(conn)}

    import json
    metrics = json.loads(run["metrics_json"]) if run["metrics_json"] else {}

    by_user = {}
    for r in recs:
        by_user.setdefault(r["user_id"], []).append({
            "product_id": r["product_id"],
            "name": products.get(r["product_id"], {}).get("name", "unknown"),
            "rank": r["rank"],
            "score": round(r["score"], 4),
            "strategy": r["strategy"],
        })

    return {
        "run": run,
        "metrics": metrics,
        "n_users_with_recommendations": len(by_user),
        "sample_users": {uid: by_user[uid] for uid in list(by_user.keys())[:5]},
    }


def history():
    """All past runs with decoded metrics, oldest -> newest, for the
    cohort-over-time trend chart."""
    import json
    with db.get_conn() as conn:
        runs = db.list_runs(conn)
    for r in runs:
        r["metrics"] = json.loads(r["metrics_json"]) if r["metrics_json"] else {}
    return evaluation.compare_runs(runs)
