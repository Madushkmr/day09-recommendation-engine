# Recommendation Engine with Automatic Strategy Routing

Day 9 of a daily AI-app build series, focused on Business Intelligence use cases.

A product-recommendation engine that combines two complementary techniques over one
customer base — **item-based collaborative filtering** (trained from scratch with
numpy, no scikit-learn/surprise) and a **content-based recommender** driven by product
attributes — and an **orchestration layer** that automatically decides which technique
to trust for each individual user based on how much interaction history they actually
have, rather than a human picking one model for the whole customer base.

## Why this is useful for BI work

Recommendation is one of the most common ways BI/analytics work turns into direct
revenue (cross-sell, upsell, "customers also bought"), but a single model rarely
covers the whole customer base well:

- Collaborative filtering needs enough purchase/view history per user to find
  meaningful similarity — great for loyal customers, useless for new signups.
- Content-based recommending works from day one (even a single purchase gives it a
  profile to match against) but tends to be less precise for customers with rich
  history, since it never learns from *other* customers' behavior.
- Most real deployments need both, plus a rule for when to use which. Here that rule
  isn't hardcoded per customer segment — the **StrategySelector** inspects each user's
  interaction count at scoring time and routes them itself (content-based below a
  configurable threshold, collaborative-filtering-first above it, with automatic
  top-up from content-based if collaborative filtering can't fill the list, and a
  popularity fallback for users with zero history).
- Every scoring run is versioned and evaluated on three axes a BI team would actually
  track over time: **precision@k** (leave-one-out accuracy), **catalog coverage**
  (are we only ever recommending the same five bestsellers?), and **intra-list
  diversity** (is each individual customer's list varied, or repetitive?) — so
  model health can be monitored release over release, not just eyeballed once.

## Complexity tier: orchestration layer + multi-metric evaluation + cohort-over-time tracking

Step up from Day 8 (two integrated AI techniques + SQLite + REST API + dashboard +
tests + Docker): Day 9 keeps that same foundation but adds the two things Day 8's
README named as natural next steps — **a lightweight orchestration layer that decides
which technique to run per user based on the data at hand** (`strategy_selector.py`),
and **richer evaluation with run-over-run trend tracking** (leave-one-out
precision@k + coverage + diversity, charted across every historical run rather than
a single point-in-time number).

## Architecture

```
day09-recommendation-engine/
├── data/
│   ├── generate_data.py     Synthetic catalog generator (products, users, interactions)
│   ├── products.csv         120 products across 5 categories / 3 price tiers
│   ├── users.csv             400 synthetic users
│   ├── interactions.csv      views/purchases, ~30% deliberately cold-start
│   └── app.db                 SQLite store (created on first run, git-ignored)
├── src/
│   ├── db.py                  SQLite schema + queries (products, users, interactions, runs, recommendations)
│   ├── collaborative.py       Item-based CF from scratch (numpy): affinity matrix + cosine similarity
│   ├── content_based.py       Attribute-based recommender (category/subcategory/price tier one-hot + cosine similarity)
│   ├── strategy_selector.py   Orchestration layer: routes each user to CF, content-based, or popularity fallback
│   ├── evaluation.py          Leave-one-out precision@k, catalog coverage, intra-list diversity, run-over-run trend
│   ├── pipeline.py            Orchestration: ingest -> fit models -> route+recommend -> evaluate -> persist
│   ├── cli.py                 argparse CLI: ingest / recommend / report / history / serve
│   └── server.py              Flask REST API + dashboard route
├── templates/
│   └── dashboard.html         Chart.js dashboard (strategy routing donut, metric trend line chart, sample recs table)
├── tests/
│   ├── test_collaborative.py
│   ├── test_content_based.py
│   ├── test_strategy_selector.py
│   └── test_evaluation.py
├── requirements.txt
├── Dockerfile
└── README.md
```

**Pipeline flow:** `ingest` loads the three CSVs into SQLite → `recommend` fits both
recommenders on the current interaction history, asks the `StrategySelector` to route
every user and produce top-k recommendations, persists a new versioned `run` +
`recommendations` rows, then runs the evaluation suite (leave-one-out precision@k,
coverage, diversity, strategy distribution) and stores the metrics on that run →
`report` / the dashboard read back the latest run → `history` / the trend chart read
back every run's metrics for cohort-over-time comparison.

## How to run

Requires Python 3.10+.

```bash
cd day09-recommendation-engine
pip install -r requirements.txt

# (CSVs are already included, but you can regenerate them)
python data/generate_data.py

# Load the catalog into SQLite
python -m src.cli ingest

# Route every user (CF / content-based / popularity fallback), recommend, evaluate
python -m src.cli recommend --k 5 --cold-start-threshold 5

# Print a JSON summary of the latest run
python -m src.cli report

# Print the metric trend across all runs
python -m src.cli history

# Launch the dashboard + REST API
python -m src.cli serve --port 5099
# then open http://127.0.0.1:5099
```

### With Docker

```bash
cd day09-recommendation-engine
docker build -t recommendation-engine .
docker run -p 5099:5099 recommendation-engine
# from another shell:
docker exec -it <container-id> python -m src.cli ingest
docker exec -it <container-id> python -m src.cli recommend
# reload http://127.0.0.1:5099
```

## REST API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | User/product counts + latest run id |
| POST | `/api/ingest` | Reload the CSVs into SQLite |
| POST | `/api/recommend` | Run a full routing + scoring + evaluation pass, body: `{k, cold_start_threshold}` |
| GET | `/api/report?run_id=` | Metrics + sample per-user recommendations for a run |
| GET | `/api/history` | Metric trend across every run |
| GET | `/api/recommendations/<user_id>?run_id=` | Full recommendation list for one user |

## Tests

```bash
pip install -r requirements.txt
pytest
```

Covers: the collaborative filter's affinity matrix and item-similarity math, that it
correctly excludes already-seen items, and that co-purchased items score as more
similar than unrelated ones; the content-based recommender's attribute similarity and
seen-item exclusion; the `StrategySelector`'s routing decisions across cold-start,
warm, zero-interaction, and configurable-threshold cases; and the evaluation module's
coverage/diversity/strategy-distribution math plus the leave-one-out evaluator's
edge case with no eligible users.

Note: `data/app.db` is git-ignored (generated). Run `ingest` and `recommend` locally
to produce it — same SQLite-on-network-mount caveat noted in Days 4, 6, 7, and 8: if
you see a "disk I/O error", copy the project to a local disk path first.

## Next in this series

Day 1 was a single-script anomaly detector; Day 2 added a Flask web UI; Day 3 stepped
up to a config-driven CLI pipeline; Day 4 added persistent SQLite storage and a live
dashboard; Day 5 broadened to three integrated analyses on one stream; Day 6
introduced multi-stage agent orchestration; Day 7 added retrieval-augmented question
answering over documents; Day 8 combined a trained-from-scratch supervised model with
unsupervised segmentation in one versioned, containerized pipeline. Day 9 adds a
data-driven orchestration layer that chooses its own technique per user, plus
multi-metric evaluation tracked across every run rather than a single snapshot.
Future days will keep escalating: richer feedback loops (using each run's evaluation
to automatically tune the cold-start threshold), and combining recommendation with
earlier days' techniques (e.g. suppressing recommendations for products flagged by
the Day 3 data-quality pipeline).
