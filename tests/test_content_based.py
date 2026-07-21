from src.content_based import ContentBasedRecommender

PRODUCTS = [
    {"product_id": 1, "name": "A", "category": "Electronics", "subcategory": "Headphones", "price_tier": "mid", "price": 50},
    {"product_id": 2, "name": "B", "category": "Electronics", "subcategory": "Headphones", "price_tier": "mid", "price": 55},
    {"product_id": 3, "name": "C", "category": "Beauty", "subcategory": "Skincare", "price_tier": "budget", "price": 15},
    {"product_id": 4, "name": "D", "category": "Electronics", "subcategory": "Laptops", "price_tier": "premium", "price": 900},
]


def test_recommends_similar_category_over_unrelated():
    model = ContentBasedRecommender().fit(PRODUCTS)
    recs = model.recommend(seen_product_ids=[1], k=3)
    rec_ids = [pid for pid, _ in recs]
    assert 2 in rec_ids
    # product 2 (same category+subcategory) should outrank product 3 (different category)
    scores = dict(recs)
    if 3 in scores:
        assert scores[2] > scores[3]


def test_recommend_excludes_seen():
    model = ContentBasedRecommender().fit(PRODUCTS)
    recs = model.recommend(seen_product_ids=[1, 2, 3, 4], k=3)
    assert recs == []


def test_empty_seen_returns_empty():
    model = ContentBasedRecommender().fit(PRODUCTS)
    assert model.recommend(seen_product_ids=[], k=3) == []
