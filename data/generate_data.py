"""
Synthetic data generator for the recommendation engine.

Produces three CSVs that together model a small e-commerce catalog:
  - products.csv     : catalog with content attributes (category, subcategory, price_tier)
  - users.csv         : customer roster
  - interactions.csv  : purchase/view events, deliberately skewed so that a
                         meaningful fraction of users are "cold start" (very
                         few interactions) and the rest are "warm" (enough
                         history for collaborative filtering to work well).

Deterministic (seeded) so runs are reproducible.
"""
import csv
import os
import random

SEED = 42
random.seed(SEED)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

CATEGORIES = {
    "Electronics": ["Headphones", "Laptops", "Smart Home", "Cameras"],
    "Home": ["Kitchen", "Furniture", "Decor", "Bedding"],
    "Apparel": ["Menswear", "Womenswear", "Footwear", "Accessories"],
    "Sports": ["Fitness", "Outdoor", "Cycling", "Team Sports"],
    "Beauty": ["Skincare", "Haircare", "Fragrance", "Makeup"],
}
PRICE_TIERS = ["budget", "mid", "premium"]

N_PRODUCTS = 120
N_USERS = 400
# Fraction of users who are "cold start" (1-2 interactions only)
COLD_START_FRACTION = 0.30


def gen_products():
    products = []
    pid = 1
    for category, subcats in CATEGORIES.items():
        for _ in range(N_PRODUCTS // len(CATEGORIES)):
            subcat = random.choice(subcats)
            tier = random.choices(PRICE_TIERS, weights=[0.4, 0.4, 0.2])[0]
            price = {
                "budget": round(random.uniform(8, 35), 2),
                "mid": round(random.uniform(35, 120), 2),
                "premium": round(random.uniform(120, 500), 2),
            }[tier]
            products.append({
                "product_id": pid,
                "name": f"{subcat} Item {pid}",
                "category": category,
                "subcategory": subcat,
                "price_tier": tier,
                "price": price,
            })
            pid += 1
    return products


def gen_users():
    return [{"user_id": uid, "signup_cohort": f"2026-{((uid % 12) + 1):02d}"}
            for uid in range(1, N_USERS + 1)]


def gen_interactions(products, users):
    """
    Each warm user gets a cluster of affinity categories (1-2), and most of
    their interactions come from those categories -> gives collaborative
    filtering real signal to find similar users. Cold-start users get only
    1-2 interactions total, scattered, so CF has too little signal for them
    and the strategy selector should fall back to content-based.
    """
    rows = []
    interaction_id = 1
    products_by_category = {}
    for p in products:
        products_by_category.setdefault(p["category"], []).append(p)
    categories = list(products_by_category.keys())

    n_cold = int(N_USERS * COLD_START_FRACTION)
    cold_user_ids = set(random.sample([u["user_id"] for u in users], n_cold))

    for user in users:
        uid = user["user_id"]
        if uid in cold_user_ids:
            n_events = random.choice([1, 2])
            candidate_products = products
        else:
            n_events = random.randint(8, 25)
            affinity = random.sample(categories, k=random.choice([1, 2]))
            candidate_products = [p for p in products if p["category"] in affinity]
            # small chance of an exploratory purchase outside affinity
            if random.random() < 0.15:
                candidate_products = candidate_products + random.sample(products, 3)

        for _ in range(n_events):
            product = random.choice(candidate_products)
            event_type = random.choices(
                ["view", "purchase"], weights=[0.65, 0.35]
            )[0]
            rating = random.choice([3, 4, 4, 5, 5]) if event_type == "purchase" else random.choice([2, 3, 4])
            rows.append({
                "interaction_id": interaction_id,
                "user_id": uid,
                "product_id": product["product_id"],
                "event_type": event_type,
                "rating": rating,
            })
            interaction_id += 1
    return rows


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    products = gen_products()
    users = gen_users()
    interactions = gen_interactions(products, users)

    write_csv(os.path.join(OUT_DIR, "products.csv"), products,
              ["product_id", "name", "category", "subcategory", "price_tier", "price"])
    write_csv(os.path.join(OUT_DIR, "users.csv"), users,
              ["user_id", "signup_cohort"])
    write_csv(os.path.join(OUT_DIR, "interactions.csv"), interactions,
              ["interaction_id", "user_id", "product_id", "event_type", "rating"])

    n_cold = sum(1 for u in users if
                 sum(1 for i in interactions if i["user_id"] == u["user_id"]) <= 2)
    print(f"Generated {len(products)} products, {len(users)} users, "
          f"{len(interactions)} interactions ({n_cold} cold-start users).")


if __name__ == "__main__":
    main()
