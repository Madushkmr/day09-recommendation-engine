"""
Orchestration layer: for each user, decides WHICH recommendation technique
to run based on how much interaction history is actually available, then
falls back automatically if the preferred technique can't produce enough
results.

This is the "agent" piece of the pipeline: rather than a human picking a
strategy per user segment, the pipeline inspects the data at hand for each
user and routes them itself, logging which strategy was used so it shows
up in the dashboard and can be reported on later.

Decision rule (config-driven via cold_start_threshold):
  - fewer than `cold_start_threshold` interactions -> content-based only
    (collaborative filtering has no reliable signal yet)
  - at or above the threshold -> try collaborative filtering first; if it
    can't fill k recommendations (e.g. very narrow taste profile), top up
    with content-based results for the remainder
  - zero interactions -> "popular fallback" using global purchase counts,
    since content-based also needs at least one seen product
"""
from collections import Counter


class StrategySelector:
    def __init__(self, collaborative, content_based, interactions, products, cold_start_threshold=5):
        self.collaborative = collaborative
        self.content_based = content_based
        self.cold_start_threshold = cold_start_threshold
        self._user_interactions = {}
        for interaction in interactions:
            self._user_interactions.setdefault(interaction["user_id"], []).append(interaction)
        self._popular_products = self._compute_popularity(interactions, products)

    @staticmethod
    def _compute_popularity(interactions, products):
        counts = Counter(i["product_id"] for i in interactions if i["event_type"] == "purchase")
        ranked = [pid for pid, _ in counts.most_common()]
        # ensure every product is a valid fallback candidate even with zero purchases
        remaining = [p["product_id"] for p in products if p["product_id"] not in counts]
        return ranked + remaining

    def recommend_for_user(self, user_id, k=5):
        """Returns (recommendations, strategy_label) where recommendations is
        a list of (product_id, score) tuples, highest score first."""
        history = self._user_interactions.get(user_id, [])
        n_events = len(history)
        seen_ids = [h["product_id"] for h in history]

        if n_events == 0:
            return self._popular_fallback(seen_ids, k), "popular_fallback"

        if n_events < self.cold_start_threshold:
            recs = self.content_based.recommend(seen_ids, k=k)
            if not recs:
                return self._popular_fallback(seen_ids, k), "popular_fallback"
            return recs, "content_based"

        # Warm user: prefer collaborative filtering, top up with content-based
        cf_recs = self.collaborative.recommend(user_id, k=k)
        if len(cf_recs) >= k:
            return cf_recs, "collaborative"

        cf_ids = {pid for pid, _ in cf_recs}
        topup_seen = seen_ids + list(cf_ids)
        content_recs = self.content_based.recommend(topup_seen, k=(k - len(cf_recs)))
        combined = cf_recs + content_recs
        strategy = "collaborative" if content_recs == [] else "collaborative+content_based"
        if not combined:
            return self._popular_fallback(seen_ids, k), "popular_fallback"
        return combined, strategy

    def _popular_fallback(self, seen_ids, k):
        seen_set = set(seen_ids)
        candidates = [pid for pid in self._popular_products if pid not in seen_set][:k]
        # popularity rank used as an inverse pseudo-score so higher = better
        n = len(candidates)
        return [(pid, float(n - rank)) for rank, pid in enumerate(candidates)]
