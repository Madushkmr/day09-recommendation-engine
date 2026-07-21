"""
Evaluation metrics for the recommendation pipeline.

Two kinds of evaluation happen here:

1. Leave-one-out accuracy (precision@k / recall@k / hit-rate@k): for every
   warm user (>= 2 purchases), the single most recent purchase is held out,
   a CF model is re-fit on the remaining interactions, and we check whether
   the held-out item shows up in that user's top-k recommendations. This
   mirrors day08's train/eval split discipline, applied to a ranking model
   instead of a classifier.

2. Catalog-level health metrics computed straight from a run's persisted
   recommendations: coverage (how much of the catalog gets surfaced at
   all) and intra-list diversity (how varied each user's own list is,
   category-wise) - both standard recommender-system health checks that
   pure accuracy metrics can miss (e.g. a model with great precision@k that
   only ever recommends the 5 most popular items has poor coverage).

`compare_runs` implements the "cohort-over-time tracking" day08's README
named as a natural next step: given metrics_json from every prior run, it
returns the metric trend so the dashboard can plot it.
"""
import random
from collections import defaultdict

from .collaborative import CollaborativeRecommender


def leave_one_out_eval(interactions, product_ids, k=5, min_purchases=2, sample_size=120, seed=7):
    """Holds out one purchase per eligible user, refits CF on the rest, and
    measures whether the held-out item appears in the top-k recommendations.
    Returns precision@k, recall@k (equal to hit-rate here since exactly one
    relevant item per user) and the number of users evaluated.
    """
    purchases_by_user = defaultdict(list)
    for i in interactions:
        if i["event_type"] == "purchase":
            purchases_by_user[i["user_id"]].append(i)

    eligible_users = [uid for uid, plist in purchases_by_user.items() if len(plist) >= min_purchases]
    rng = random.Random(seed)
    rng.shuffle(eligible_users)
    eligible_users = eligible_users[:sample_size]

    if not eligible_users:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "hit_rate": 0.0, "n_evaluated": 0}

    hits = 0
    for uid in eligible_users:
        held_out = rng.choice(purchases_by_user[uid])
        train_interactions = [
            i for i in interactions
            if not (i["interaction_id"] == held_out["interaction_id"])
        ]
        model = CollaborativeRecommender().fit(train_interactions, product_ids)
        recs = model.recommend(uid, k=k)
        rec_ids = {pid for pid, _ in recs}
        if held_out["product_id"] in rec_ids:
            hits += 1

    n = len(eligible_users)
    precision = hits / (n * k)
    hit_rate = hits / n
    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(hit_rate, 4),  # one relevant item per user -> recall == hit rate
        "hit_rate": round(hit_rate, 4),
        "n_evaluated": n,
        "k": k,
    }


def catalog_coverage(recommendations, n_products):
    """Fraction of the full catalog that appears at least once across all
    persisted recommendations in a run."""
    if n_products == 0:
        return 0.0
    recommended_ids = {r["product_id"] for r in recommendations}
    return round(len(recommended_ids) / n_products, 4)


def intra_list_diversity(recommendations, products_by_id):
    """Average fraction of *distinct* categories within each user's
    recommendation list (1.0 = every recommended item is a different
    category, closer to 0 = the list is category-homogeneous)."""
    by_user = defaultdict(list)
    for r in recommendations:
        by_user[r["user_id"]].append(r["product_id"])

    if not by_user:
        return 0.0

    scores = []
    for uid, pids in by_user.items():
        cats = [products_by_id[pid]["category"] for pid in pids if pid in products_by_id]
        if not cats:
            continue
        scores.append(len(set(cats)) / len(cats))
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def strategy_distribution(recommendations):
    """Count of users routed to each strategy by the StrategySelector,
    de-duplicated per user (a user's rows all share one strategy label)."""
    seen = {}
    for r in recommendations:
        seen[r["user_id"]] = r["strategy"]
    counts = defaultdict(int)
    for strategy in seen.values():
        counts[strategy] += 1
    return dict(counts)


def compare_runs(past_runs):
    """past_runs: list of {run_id, created_at, metrics_json-decoded dict}
    ordered oldest -> newest. Returns a compact trend series per metric so
    the dashboard can chart precision@k / coverage / diversity over time."""
    trend = {"run_ids": [], "created_at": [], "precision_at_k": [], "coverage": [], "diversity": []}
    for run in past_runs:
        metrics = run.get("metrics", {})
        trend["run_ids"].append(run["run_id"])
        trend["created_at"].append(run["created_at"])
        trend["precision_at_k"].append(metrics.get("accuracy", {}).get("precision_at_k", 0))
        trend["coverage"].append(metrics.get("coverage", 0))
        trend["diversity"].append(metrics.get("diversity", 0))
    return trend
