"""
Item-based collaborative filtering, implemented from scratch with numpy
(no scikit-learn / surprise / implicit).

Approach:
  1. Build a user x item implicit-affinity matrix from interactions
     (weighted: purchase > view, scaled by rating).
  2. Compute item-item cosine similarity over that matrix.
  3. For a target user, score every item they haven't interacted with as a
     similarity-weighted sum of the items they *have* interacted with.

This only works when a user has enough interaction history for the
similarity signal to be meaningful - the StrategySelector decides when to
use it (see strategy_selector.py).
"""
from collections import defaultdict

import numpy as np

EVENT_WEIGHT = {"view": 1.0, "purchase": 2.5}


class CollaborativeRecommender:
    def __init__(self):
        self.user_ids = []
        self.product_ids = []
        self._user_index = {}
        self._product_index = {}
        self.matrix = None          # users x items affinity matrix
        self.item_similarity = None  # items x items cosine similarity

    def fit(self, interactions, product_ids):
        user_ids = sorted({i["user_id"] for i in interactions})
        self.user_ids = user_ids
        self.product_ids = sorted(product_ids)
        self._user_index = {u: idx for idx, u in enumerate(self.user_ids)}
        self._product_index = {p: idx for idx, p in enumerate(self.product_ids)}

        matrix = np.zeros((len(self.user_ids), len(self.product_ids)), dtype=float)
        for interaction in interactions:
            u = self._user_index.get(interaction["user_id"])
            p = self._product_index.get(interaction["product_id"])
            if u is None or p is None:
                continue
            weight = EVENT_WEIGHT.get(interaction["event_type"], 1.0) * (interaction["rating"] / 5.0)
            matrix[u, p] += weight
        self.matrix = matrix
        self.item_similarity = self._cosine_similarity(matrix.T)
        return self

    @staticmethod
    def _cosine_similarity(vectors):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        normalized = vectors / norms
        sim = normalized @ normalized.T
        np.fill_diagonal(sim, 0.0)  # never "recommend" the same item to itself
        return sim

    def known_interaction_count(self, user_id):
        idx = self._user_index.get(user_id)
        if idx is None:
            return 0
        return int(np.count_nonzero(self.matrix[idx]))

    def recommend(self, user_id, k=5, exclude_seen=True):
        idx = self._user_index.get(user_id)
        if idx is None or self.matrix is None:
            return []
        user_vector = self.matrix[idx]                      # (n_items,)
        scores = user_vector @ self.item_similarity          # (n_items,)

        if exclude_seen:
            seen_mask = user_vector > 0
            scores = np.where(seen_mask, -np.inf, scores)

        top_idx = np.argsort(scores)[::-1][:k]
        results = []
        for i in top_idx:
            if scores[i] == -np.inf or scores[i] <= 0:
                continue
            results.append((self.product_ids[i], float(scores[i])))
        return results
