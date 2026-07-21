from src.collaborative import CollaborativeRecommender

PRODUCT_IDS = [1, 2, 3, 4]


def make_interactions():
    # users 1 and 2 both like products 1 & 2 (should look similar);
    # user 3 only interacts with product 4.
    return [
        {"interaction_id": 1, "user_id": 1, "product_id": 1, "event_type": "purchase", "rating": 5},
        {"interaction_id": 2, "user_id": 1, "product_id": 2, "event_type": "purchase", "rating": 5},
        {"interaction_id": 3, "user_id": 2, "product_id": 1, "event_type": "purchase", "rating": 4},
        {"interaction_id": 4, "user_id": 2, "product_id": 2, "event_type": "view", "rating": 3},
        {"interaction_id": 5, "user_id": 3, "product_id": 4, "event_type": "purchase", "rating": 5},
    ]


def test_fit_builds_matrix_of_correct_shape():
    model = CollaborativeRecommender().fit(make_interactions(), PRODUCT_IDS)
    assert model.matrix.shape == (3, 4)  # 3 users, 4 products


def test_recommend_excludes_seen_items():
    model = CollaborativeRecommender().fit(make_interactions(), PRODUCT_IDS)
    recs = model.recommend(user_id=1, k=5)
    rec_ids = {pid for pid, _ in recs}
    assert 1 not in rec_ids
    assert 2 not in rec_ids


def test_recommend_finds_signal_from_similar_users():
    # user 2 has interacted with 1 & 2 like user 1, but user 1 also bought 3? no -
    # instead check that item similarity between 1 and 2 (co-purchased) is high.
    model = CollaborativeRecommender().fit(make_interactions(), PRODUCT_IDS)
    idx1 = model._product_index[1]
    idx2 = model._product_index[2]
    idx4 = model._product_index[4]
    sim_1_2 = model.item_similarity[idx1, idx2]
    sim_1_4 = model.item_similarity[idx1, idx4]
    assert sim_1_2 > sim_1_4


def test_unknown_user_returns_empty():
    model = CollaborativeRecommender().fit(make_interactions(), PRODUCT_IDS)
    assert model.recommend(user_id=999, k=5) == []


def test_known_interaction_count():
    model = CollaborativeRecommender().fit(make_interactions(), PRODUCT_IDS)
    assert model.known_interaction_count(1) == 2
    assert model.known_interaction_count(3) == 1
