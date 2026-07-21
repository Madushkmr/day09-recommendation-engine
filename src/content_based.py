"""
Content-based recommender using product attributes only (category,
subcategory, price_tier). Works for any user with at least ONE interaction,
including cold-start users where collaborative filtering has no signal.

Encodes each product as a one-hot attribute vector and scores candidate
products by cosine similarity to the (averaged) vector of products the user
has already interacted with.
"""
import numpy as np


class ContentBasedRecommender:
    def __init__(self):
        self.product_ids = []
        self._product_index = {}
        self.product_vectors = None  # items x attributes

    def fit(self, products):
        self.product_ids = [p["product_id"] for p in products]
        self._product_index = {p: idx for idx, p in enumerate(self.product_ids)}

        categories = sorted({p["category"] for p in products})
        subcats = sorted({p["subcategory"] for p in products})
        tiers = sorted({p["price_tier"] for p in products})

        self._cat_idx = {c: i for i, c in enumerate(categories)}
        self._sub_idx = {s: i for i, s in enumerate(subcats)}
        self._tier_idx = {t: i for i, t in enumerate(tiers)}

        dim = len(categories) + len(subcats) + len(tiers)
        vectors = np.zeros((len(products), dim), dtype=float)
        for p in products:
            idx = self._product_index[p["product_id"]]
            vectors[idx, self._cat_idx[p["category"]]] = 1.0
            vectors[idx, len(categories) + self._sub_idx[p["subcategory"]]] = 1.0
            vectors[idx, len(categories) + len(subcats) + self._tier_idx[p["price_tier"]]] = 1.0
        self.product_vectors = vectors
        return self

    def recommend(self, seen_product_ids, k=5):
        idxs = [self._product_index[pid] for pid in seen_product_ids if pid in self._product_index]
        if not idxs:
            return []
        profile = self.product_vectors[idxs].mean(axis=0, keepdims=True)

        norms = np.linalg.norm(self.product_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        normalized = self.product_vectors / norms

        profile_norm = np.linalg.norm(profile)
        if profile_norm == 0:
            return []
        profile = profile / profile_norm

        scores = (normalized @ profile.T).flatten()
        seen_set = set(seen_product_ids)
        ranked = sorted(
            ((self.product_ids[i], float(scores[i])) for i in range(len(self.product_ids))
             if self.product_ids[i] not in seen_set),
            key=lambda x: x[1], reverse=True,
        )
        return [r for r in ranked if r[1] > 0][:k]
