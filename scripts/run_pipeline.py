"""Reproducible Meetup event recommender pipeline.

Run from the project root:
    python scripts/run_pipeline.py
Optional:
    python scripts/run_pipeline.py --target-users 1500 --max-per-user 20
"""
import argparse
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_prep import build_dataset, save_dataset
from src.evaluation import evaluate_model, grid_search, split_interactions
from src.recommender import (
    ALSRecommender, Catalog, ContentBasedRecommender, HybridRecommender,
    ItemKNNRecommender, PopularityRecommender, SVDRecommender, build_item_features
)

parser = argparse.ArgumentParser()
parser.add_argument("--raw", default=str(ROOT / "data/raw"))
parser.add_argument("--min-user", type=int, default=3)
parser.add_argument("--min-item", type=int, default=3)
parser.add_argument("--max-interactions", type=int, default=30000)
parser.add_argument("--target-users", type=int, default=1500)
parser.add_argument("--max-per-user", type=int, default=20)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

dataset = build_dataset(
    args.raw, args.min_user, args.min_item, args.max_interactions, args.seed,
    target_users=args.target_users, max_per_user=args.max_per_user
)
save_dataset(dataset, ROOT / "data/cleaned")

catalog = Catalog(dataset["interactions"], dataset["events"])
features = build_item_features(catalog)

train, val, test = split_interactions(
    dataset["interactions"], test_frac=0.2, val_frac=0.1,
    strategy="random", min_interactions=5, seed=args.seed
)
for name, frame in (("train", train), ("val", val), ("test", test)):
    frame[["user_id", "event_id"]].to_csv(ROOT / f"data/cleaned/{name}.csv", index=False)

print(f"Split: train={len(train):,}; validation={len(val):,}; test={len(test):,}")
print(f"Users: train={train.user_id.nunique():,}; validation={val.user_id.nunique():,}; test={test.user_id.nunique():,}")
print(f"Warm test interactions: {test.event_id.isin(set(train.event_id)).sum():,} / {len(test):,}")

_, best_svd = grid_search(
    lambda factors: SVDRecommender(factors),
    {"factors": [8, 16, 32]}, catalog, train, val, item_vectors=features
)
_, best_als = grid_search(
    lambda factors, alpha: ALSRecommender(factors, alpha=alpha, iterations=10),
    {"factors": [16, 32], "alpha": [10.0, 30.0]},
    catalog, train, val, item_vectors=features
)
_, best_knn = grid_search(
    lambda k_neighbors: ItemKNNRecommender(k_neighbors),
    {"k_neighbors": [20, 50]}, catalog, train, val, item_vectors=features
)

als = ALSRecommender(int(best_als["factors"]), alpha=float(best_als["alpha"]), iterations=10)
models = [
    PopularityRecommender(),
    ContentBasedRecommender(features),
    ItemKNNRecommender(int(best_knn["k_neighbors"])),
    SVDRecommender(int(best_svd["factors"])),
    als,
]
models.append(HybridRecommender(
    [(als, 0.7), (ContentBasedRecommender(features), 0.3)],
    name="Hybrid (ALS 0.7 + Group content 0.3)"
))

rows, samples = [], []
for model in models:
    model.fit(catalog, train)
    metrics, topk, users = evaluate_model(model, catalog, test, ks=(5, 10), item_vectors=features)
    rows.append({"model": model.name, **metrics})
    print(
        f"{model.name}: eval_users={metrics.get('n_eval_users', 0)}, "
        f"warm_test={metrics.get('n_test_warm_interactions', 0)}, "
        f"cold_test={metrics.get('n_test_cold_interactions', 0)}, "
        f"NDCG@10={metrics.get('ndcg@10', float('nan')):.4f}, "
        f"Recall@10={metrics.get('recall@10', float('nan')):.4f}"
    )
    for user_id in catalog.user_ids[users[:5]]:
        samples.append(model.recommend(user_id, 5).assign(model=model.name))

(ROOT / "results").mkdir(exist_ok=True)
pd.DataFrame(rows).set_index("model").to_csv(ROOT / "results/model_comparison.csv")
if samples:
    pd.concat(samples).to_csv(ROOT / "results/sample_recommendations.csv", index=False)
print("Saved results/model_comparison.csv and results/sample_recommendations.csv")
