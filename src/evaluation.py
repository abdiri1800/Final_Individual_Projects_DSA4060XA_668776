"""Per-user splitting and ranking evaluation for implicit-feedback recommendation."""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd


def split_interactions(df: pd.DataFrame, test_frac=0.2, val_frac=0.1,
                       strategy="random", time_col=None, min_interactions=5, seed=42):
    """Split each sufficiently active user independently.

    Users with fewer than min_interactions remain in training. For eligible users,
    each receives at least one validation and one test interaction.
    """
    rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    for _, group in shuffled.groupby("user_id", sort=False):
        if len(group) < min_interactions:
            train_parts.append(group)
            continue
        if strategy == "temporal":
            if time_col is None or time_col not in group.columns:
                raise ValueError("A valid time_col is required for a temporal split.")
            group = group.assign(_time=pd.to_datetime(group[time_col], utc=True, errors="coerce"))
            group = group.sort_values("_time", na_position="first").drop(columns="_time")
        elif strategy == "random":
            group = group.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
        else:
            raise ValueError("strategy must be 'random' or 'temporal'.")

        n = len(group)
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        if n_test + n_val >= n:
            n_test, n_val = 1, 1
        train_parts.append(group.iloc[:n - n_val - n_test])
        val_parts.append(group.iloc[n - n_val - n_test:n - n_test])
        test_parts.append(group.iloc[n - n_test:])

    train = pd.concat(train_parts, ignore_index=True) if train_parts else df.iloc[0:0].copy()
    val = pd.concat(val_parts, ignore_index=True) if val_parts else df.iloc[0:0].copy()
    test = pd.concat(test_parts, ignore_index=True) if test_parts else df.iloc[0:0].copy()
    return train, val, test


def _dcg(n_rel_positions):
    return np.sum(1.0 / np.log2(np.arange(2, n_rel_positions + 2)))


def ranking_metrics(topk, truth_sets, k):
    P, R, N, H = [], [], [], []
    for recs, truth in zip(topk, truth_sets):
        recs = recs[:k]
        hits = np.array([r in truth for r in recs], dtype=float)
        P.append(hits.sum() / k)
        R.append(hits.sum() / len(truth))
        dcg = np.sum(hits / np.log2(np.arange(2, len(recs) + 2)))
        N.append(dcg / _dcg(min(k, len(truth))))
        H.append(float(hits.sum() > 0))
    return {
        f"precision@{k}": float(np.mean(P)), f"recall@{k}": float(np.mean(R)),
        f"ndcg@{k}": float(np.mean(N)), f"hitrate@{k}": float(np.mean(H))
    }


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def beyond_accuracy(topk, item_pop, n_train_users, n_items, item_vectors=None):
    flat = topk.ravel()

    if len(flat) == 0:
        return {
            "coverage": 0.0,
            "novelty": np.nan,
            "avg_rec_popularity": np.nan,
            "gini_exposure": np.nan,
            "diversity_ILD": np.nan,
        }

    exposure = np.bincount(flat, minlength=n_items)

    out = {
        "coverage": float((exposure > 0).sum() / n_items),
        "novelty": float(
            np.mean(-np.log2(
                (item_pop[flat] + 1) / (n_train_users + 1)
            ))
        ),
        "avg_rec_popularity": float(item_pop[flat].mean()),
        "gini_exposure": gini(exposure),
    }

    # Calculate group-metadata diversity only for pairs
    # where both recommended events have known group metadata.
    if item_vectors is not None and topk.shape[1] > 1:
        ild = []

        for recs in topk:
            V = item_vectors[recs]

            known = np.asarray(V.getnnz(axis=1)).ravel() > 0
            valid_pairs = np.outer(known, known)
            np.fill_diagonal(valid_pairs, False)

            if not valid_pairs.any():
                continue

            sim = (V @ V.T).toarray()
            pairwise_dissimilarity = 1.0 - sim

            ild.append(
                float(pairwise_dissimilarity[valid_pairs].mean())
            )

        out["diversity_ILD"] = (
            float(np.mean(ild)) if ild else np.nan
        )

    return out


def evaluate_model(model, catalog, test_df, ks=(5, 10), item_vectors=None, batch_size=256):
    """Evaluate on warm test events; count cold test events separately.

    Warm means the event has at least one interaction in training. This avoids
    treating an item absent from the training catalogue signal as an ordinary
    collaborative-filtering ranking target.
    """
    t = test_df.copy()
    t["u"] = t["user_id"].map(catalog.user_index)
    t["i"] = t["event_id"].map(catalog.item_index)
    t = t.dropna(subset=["u", "i"])
    warm_mask = t["i"].map(lambda i: model.item_pop[int(i)] > 0)
    n_warm = int(warm_mask.sum())
    n_cold = int((~warm_mask).sum())
    t = t[warm_mask]
    truth = t.groupby("u")["i"].apply(lambda s: set(s.astype(int)))
    has_train = np.asarray(model.R.sum(axis=1)).ravel() > 0
    users = np.array([int(u) for u in truth.index if has_train[int(u)]], dtype=int)
    truth_sets = [truth.loc[u] for u in users]
    metrics = {
        "n_eval_users": int(len(users)),
        "n_test_warm_interactions": n_warm,
        "n_test_cold_interactions": n_cold,
    }
    if len(users) == 0:
        for k in ks:
            metrics.update({f"precision@{k}": np.nan, f"recall@{k}": np.nan,
                            f"ndcg@{k}": np.nan, f"hitrate@{k}": np.nan})
        return metrics, np.empty((0, max(ks)), dtype=int), users

    kmax = min(max(ks), int(np.count_nonzero(model.item_pop > 0)))
    all_topk = []
    warm_items = model.item_pop > 0
    for start in range(0, len(users), batch_size):
        batch = users[start:start + batch_size]
        scores = np.asarray(model.score(batch), dtype=np.float64)
        scores += 1e-9 * (model.item_pop / max(model.item_pop.max(), 1))
        scores[:, ~warm_items] = -np.inf
        rr, cc = model.R[batch].nonzero()
        scores[rr, cc] = -np.inf
        part = np.argpartition(-scores, kmax - 1, axis=1)[:, :kmax]
        part_scores = np.take_along_axis(scores, part, axis=1)
        order = np.argsort(-part_scores, axis=1)
        all_topk.append(np.take_along_axis(part, order, axis=1))
    topk = np.vstack(all_topk)

    for k in ks:
        metrics.update(ranking_metrics(topk, truth_sets, k))
    metrics.update(beyond_accuracy(topk[:, :max(ks)], model.item_pop,
                                   catalog.n_users, catalog.n_items, item_vectors))
    return metrics, topk, users


def recall_by_item_warmth(topk, users, catalog, train_df, test_df, k=10):
    warm_items = set(train_df["event_id"])
    row = {int(u): r for r, u in enumerate(users)}
    hits = {"warm": [0, 0], "cold": [0, 0]}
    for u, e in zip(test_df["user_id"].map(catalog.user_index), test_df["event_id"]):
        if pd.isna(u) or int(u) not in row or e not in catalog.item_index:
            continue
        group = "warm" if e in warm_items else "cold"
        hits[group][1] += 1
        hits[group][0] += int(catalog.item_index[e] in topk[row[int(u)], :k])
    return {
        **{f"recall@{k}_{g}": (h / n if n else np.nan) for g, (h, n) in hits.items()},
        **{f"n_test_{g}": n for g, (h, n) in hits.items()}
    }


def grid_search(factory, param_grid: dict, catalog, train_df, val_df,
                metric="ndcg@10", item_vectors=None):
    rows = []
    for values in itertools.product(*param_grid.values()):
        params = dict(zip(param_grid.keys(), values))
        model = factory(**params).fit(catalog, train_df)
        m, _, _ = evaluate_model(model, catalog, val_df, ks=(10,), item_vectors=item_vectors)
        rows.append({**params, **m})
    res = pd.DataFrame(rows)
    if res.empty or metric not in res or res[metric].isna().all():
        return res, {k: list(v)[0] for k, v in param_grid.items()}
    res = res.sort_values(metric, ascending=False).reset_index(drop=True)
    return res, {k: res.loc[0, k] for k in param_grid}


def load_splits(clean_dir="data/cleaned"):
    from pathlib import Path
    return tuple(pd.read_csv(Path(clean_dir) / f"{n}.csv") for n in ("train", "val", "test"))
