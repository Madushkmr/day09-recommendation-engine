from src import evaluation

PRODUCTS_BY_ID = {
    1: {"category": "Electronics"},
    2: {"category": "Electronics"},
    3: {"category": "Home"},
    4: {"category": "Beauty"},
}


def test_catalog_coverage():
    recs = [
        {"user_id": 1, "product_id": 1}, {"user_id": 1, "product_id": 2},
        {"user_id": 2, "product_id": 3},
    ]
    coverage = evaluation.catalog_coverage(recs, n_products=4)
    assert coverage == 0.75  # products 1,2,3 seen out of 4


def test_catalog_coverage_zero_products():
    assert evaluation.catalog_coverage([], n_products=0) == 0.0


def test_intra_list_diversity_all_same_category():
    recs = [{"user_id": 1, "product_id": 1}, {"user_id": 1, "product_id": 2}]
    diversity = evaluation.intra_list_diversity(recs, PRODUCTS_BY_ID)
    assert diversity == 0.5  # 1 distinct category / 2 items


def test_intra_list_diversity_all_different_categories():
    recs = [{"user_id": 1, "product_id": 1}, {"user_id": 1, "product_id": 3}, {"user_id": 1, "product_id": 4}]
    diversity = evaluation.intra_list_diversity(recs, PRODUCTS_BY_ID)
    assert diversity == 1.0


def test_strategy_distribution_dedupes_per_user():
    recs = [
        {"user_id": 1, "strategy": "collaborative"},
        {"user_id": 1, "strategy": "collaborative"},
        {"user_id": 2, "strategy": "content_based"},
    ]
    dist = evaluation.strategy_distribution(recs)
    assert dist == {"collaborative": 1, "content_based": 1}


def test_leave_one_out_eval_with_no_eligible_users_returns_zeros():
    interactions = [{"interaction_id": 1, "user_id": 1, "product_id": 1, "event_type": "purchase", "rating": 5}]
    result = evaluation.leave_one_out_eval(interactions, product_ids=[1, 2], min_purchases=2)
    assert result["n_evaluated"] == 0
    assert result["precision_at_k"] == 0.0
