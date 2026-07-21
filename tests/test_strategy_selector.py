from src.collaborative import CollaborativeRecommender
from src.content_based import ContentBasedRecommender
from src.strategy_selector import StrategySelector

PRODUCTS = [
    {"product_id": i, "name": f"P{i}", "category": "Electronics" if i % 2 == 0 else "Home",
     "subcategory": "Sub", "price_tier": "mid", "price": 20.0}
    for i in range(1, 11)
]
PRODUCT_IDS = [p["product_id"] for p in PRODUCTS]


def make_interactions():
    rows = []
    iid = 1
    # user 1: cold start, 1 interaction
    rows.append({"interaction_id": iid, "user_id": 1, "product_id": 2, "event_type": "purchase", "rating": 5})
    iid += 1
    # user 2: warm, 6 interactions across even-numbered (Electronics) products
    for pid in [2, 4, 6, 8, 10, 2]:
        rows.append({"interaction_id": iid, "user_id": 2, "product_id": pid, "event_type": "purchase", "rating": 5})
        iid += 1
    # user 3: zero interactions (not present at all)
    return rows


def build_selector(threshold=5):
    interactions = make_interactions()
    cf = CollaborativeRecommender().fit(interactions, PRODUCT_IDS)
    cb = ContentBasedRecommender().fit(PRODUCTS)
    return StrategySelector(cf, cb, interactions, PRODUCTS, cold_start_threshold=threshold)


def test_cold_start_user_routed_to_content_based():
    selector = build_selector()
    recs, strategy = selector.recommend_for_user(1, k=3)
    assert strategy == "content_based"
    assert len(recs) > 0


def test_warm_user_routed_to_collaborative():
    selector = build_selector()
    recs, strategy = selector.recommend_for_user(2, k=3)
    assert strategy.startswith("collaborative")
    assert len(recs) > 0


def test_zero_interaction_user_gets_popular_fallback():
    selector = build_selector()
    recs, strategy = selector.recommend_for_user(999, k=3)
    assert strategy == "popular_fallback"
    assert len(recs) == 3


def test_threshold_is_configurable():
    # with a threshold of 1, user 1 (1 interaction) should count as warm and try CF first
    selector = build_selector(threshold=1)
    recs, strategy = selector.recommend_for_user(1, k=3)
    assert strategy != "content_based"  # either collaborative, combined, or fallback if CF has no signal
