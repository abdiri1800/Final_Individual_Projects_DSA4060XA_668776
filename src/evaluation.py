"""Splitting and evaluation utilities.

Top-K accuracy : Precision@K, Recall@K, NDCG@K, HitRate@K
Beyond accuracy: catalogue coverage, novelty, intra-list diversity, popularity bias (avg popularity + Gini)

MAE / RMSE are intentionally NOT computed: the main signal is implicit (interested / attended = 1,
no rating is predicted), so ranking metrics are the appropriate evaluation.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


# =========================================================================== splitting
def split_interactions(df: pd.DataFrame, test_frac=0.2, val_frac=0.1, strategy="random",
                       time_col=None, min_interactions=3, seed=42):
    """Per-user split into train / validation / test.

    strategy="random"  : each user's interactions are shuffled, last test_frac -> test, previous val_frac -> val.
    strategy="temporal": ordered by ``time_col`` (e.g. event start time) so the future is predicted from the past.
    Users with fewer than ``min_interactions`` interactions stay entirely in train.
    """
    rng = np.random.default_rng(seed)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)      # shuffle (breaks ties randomly)
    if strategy == "temporal":
        if time_col is None:
            raise ValueError("time_col is required for a temporal split")
        t = pd.to_datetime(df[time_col], utc=True, errors="coerce")
        key = t.astype("int64").where(t.notna(), np.nan)
        key = key.fillna(key.median())
    else:
        key = pd.Series(rng.random(len(df)))
    pct = key.groupby(df["user_id"]).rank(method="first", pct=True)
    n = df.groupby("user_id")["user_id"].transform("size")
    eligible = n >= min_interactions
    is_test = eligible & (pct > 1 - test_frac)
    is_val = eligible & (pct > 1 - test_frac - val_frac) & ~is_test
    return df[~is_test & ~is_val].copy(), df[is_val].copy(), df[is_test].copy()


# =========================================================================== metrics
def _dcg(n_rel_positions):
    return np.sum(1.0 / np.log2(np.arange(2, n_rel_positions + 2)))


def ranking_metrics(topk, truth_sets, k):
    """Mean Precision@k, Recall@k, NDCG@k and HitRate@k over users."""
    P, R, N, H = [], [], [], []
    for recs, truth in zip(topk, truth_sets):
        recs = recs[:k]
        hits = np.array([r in truth for r in recs], dtype=float)
        P.append(hits.sum() / k)
        R.append(hits.sum() / len(truth))
        dcg = np.sum(hits / np.log2(np.arange(2, len(recs) + 2)))
        N.append(dcg / _dcg(min(k, len(truth))))
        H.append(float(hits.sum() > 0))
    return {f"precision@{k}": np.mean(P), f"recall@{k}": np.mean(R), f"ndcg@{k}": np.mean(N), f"hitrate@{k}": np.mean(H)}


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def beyond_accuracy(topk, item_pop, n_train_users, n_items, item_vectors=None):
    """Coverage, novelty, diversity and popularity-bias statistics of a set of recommendation lists."""
    flat = topk.ravel()
    exposure = np.bincount(flat, minlength=n_items)
    out = {
        "coverage": float((exposure > 0).sum() / n_items),
        "novelty": float(np.mean(-np.log2((item_pop[flat] + 1) / (n_train_users + 1)))),   # mean self-information (bits)
        "avg_rec_popularity": float(item_pop[flat].mean()),
        "gini_exposure": gini(exposure),
    }
    if item_vectors is not None:
        ild = []
        for recs in topk:
            V = item_vectors[recs]
            sim = (V @ V.T).toarray() if hasattr(V, "toarray") else V @ V.T
            k = len(recs)
            ild.append(1 - (sim.sum() - np.trace(sim)) / (k * (k - 1))) if k > 1 else None
        out["diversity_ILD"] = float(np.mean([v for v in ild if v is not None]))
    return out


def evaluate_model(model, catalog, test_df, ks=(5, 10), item_vectors=None, batch_size=256):
    """Evaluate an already-fitted model on a held-out table of positive interactions.

    Evaluated users = users with >=1 held-out positive AND >=1 training interaction.
    Previously seen (training) events are never recommended.
    Returns (metrics_dict, topk_matrix_of_item_indices, evaluated_user_indices).
    """
    kmax = max(ks)
    t = test_df.assign(u=test_df["user_id"].map(catalog.user_index), i=test_df["event_id"].map(catalog.item_index))
    t = t.dropna(subset=["u", "i"])
    truth = t.groupby("u")["i"].apply(lambda s: set(s.astype(int)))
    has_train = np.asarray(model.R.sum(axis=1)).ravel() > 0
    users = np.array([int(u) for u in truth.index if has_train[int(u)]])
    truth_sets = [truth.loc[u] for u in users]

    topk = np.vstack([model.topk(users[s:s + batch_size], kmax) for s in range(0, len(users), batch_size)])
    metrics = {"n_eval_users": len(users)}
    for k in ks:
        metrics.update(ranking_metrics(topk, truth_sets, k))
    metrics.update(beyond_accuracy(topk[:, :max(ks)], model.item_pop, catalog.n_users, catalog.n_items, item_vectors))
    return metrics, topk, users


def recall_by_item_warmth(topk, users, catalog, train_df, test_df, k=10):
    """Recall@k split by whether the held-out event had ANY training interaction ('warm') or none ('cold').
    Shows how collaborative models fail on brand-new events while content-based ones do not."""
    warm_items = set(train_df["event_id"])
    row = {int(u): r for r, u in enumerate(users)}
    hits = {"warm": [0, 0], "cold": [0, 0]}
    for u, e in zip(test_df["user_id"].map(catalog.user_index), test_df["event_id"]):
        if pd.isna(u) or int(u) not in row or e not in catalog.item_index:
            continue
        g = "warm" if e in warm_items else "cold"
        hits[g][1] += 1
        hits[g][0] += int(catalog.item_index[e] in topk[row[int(u)], :k])
    return {f"recall@{k}_{g}": (h / n if n else np.nan) for g, (h, n) in hits.items()} | \
           {f"n_test_{g}": n for g, (h, n) in hits.items()}


# =========================================================================== tuning
def grid_search(factory, param_grid: dict, catalog, train_df, val_df, metric="ndcg@10", item_vectors=None):
    """Fit factory(**params) for every combination; evaluate on the VALIDATION split. Returns (results_df, best_params)."""
    rows = []
    for values in itertools.product(*param_grid.values()):
        params = dict(zip(param_grid.keys(), values))
        model = factory(**params).fit(catalog, train_df)
        m, _, _ = evaluate_model(model, catalog, val_df, ks=(10,), item_vectors=item_vectors)
        rows.append({**params, **m})
    res = pd.DataFrame(rows).sort_values(metric, ascending=False).reset_index(drop=True)
    return res, {k: res.loc[0, k] for k in param_grid}


def load_splits(clean_dir="data/cleaned"):
    """Load the train / validation / test tables written by notebook 02 or scripts/run_pipeline.py."""
    from pathlib import Path
    return tuple(pd.read_csv(Path(clean_dir) / f"{n}.csv") for n in ("train", "val", "test"))
