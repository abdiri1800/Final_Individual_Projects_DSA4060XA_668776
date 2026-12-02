"""Recommender models for event recommendation.

All models share one interface:

    model = SomeRecommender(...).fit(catalog, train_df)
    model.score(user_idx)          -> dense (n_batch x n_items) score matrix
    model.recommend(user_id, k)    -> DataFrame with the Top-K events for a user

Models
------
PopularityRecommender      baseline: most-attended events
ContentBasedRecommender    user profile = mean of liked-event feature vectors (cosine similarity)
ItemKNNRecommender         neighbourhood CF (item-item cosine)
UserKNNRecommender         neighbourhood CF (user-user cosine)
SVDRecommender             PureSVD latent factors (truncated SVD of the interaction matrix)
ALSRecommender             implicit-feedback matrix factorisation (Hu, Koren & Volinsky, 2008)
HybridRecommender          weighted blend of normalised scores from other models
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from .data_prep import WORD_COLS


# =========================================================================== catalog
class Catalog:
    """Fixed user/item index so every split and model uses the same matrix shape."""

    def __init__(self, interactions: pd.DataFrame, events: pd.DataFrame):
        self.user_ids = np.sort(interactions["user_id"].unique())
        self.item_ids = np.sort(interactions["event_id"].unique())
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.item_index = {e: i for i, e in enumerate(self.item_ids)}
        self.events = events.set_index("event_id").loc[self.item_ids]      # row i <-> item i

    @property
    def n_users(self):
        return len(self.user_ids)

    @property
    def n_items(self):
        return len(self.item_ids)

    def matrix(self, df: pd.DataFrame) -> sp.csr_matrix:
        """Binary user x item CSR matrix from an interactions table (unknown ids are ignored)."""
        u = df["user_id"].map(self.user_index)
        i = df["event_id"].map(self.item_index)
        ok = u.notna() & i.notna()
        u, i = u[ok].astype(int).to_numpy(), i[ok].astype(int).to_numpy()
        m = sp.csr_matrix((np.ones(len(u)), (u, i)), shape=(self.n_users, self.n_items))
        m.sum_duplicates()
        m.data[:] = 1.0
        return m


# =========================================================================== item features
def build_item_features(catalog):
    """Build normalized event-group features.

    Events with missing group IDs receive zero feature vectors.
    They are not treated as members of a shared group.
    """
    ev = catalog.events

    if "group_id" not in ev.columns:
        return sp.csr_matrix((len(ev), 0), dtype=np.float64)

    groups = ev["group_id"].astype("string")
    known = groups.notna() & groups.ne("-1")

    X = sp.csr_matrix(
        pd.get_dummies(groups.where(known), dtype=np.float64).to_numpy()
    )

    return normalize(X).astype(np.float64)


# =========================================================================== base class
class BaseRecommender:
    name = "base"

    def fit(self, catalog: Catalog, train_df: pd.DataFrame):
        self.catalog = catalog
        self.R = catalog.matrix(train_df)
        self.item_pop = np.asarray(self.R.sum(axis=0)).ravel()
        self._fit()
        return self

    def _fit(self):
        pass

    def score(self, user_idx) -> np.ndarray:
        raise NotImplementedError

    # -- ranking ------------------------------------------------------------
    def topk_with_scores(self, user_idx, k=10, exclude_seen=True):
        user_idx = np.asarray(user_idx)
        scores = np.asarray(self.score(user_idx), dtype=np.float64)

        if exclude_seen:
            r, c = self.R[user_idx].nonzero()
            scores[r, c] = -np.inf

        for row in range(len(user_idx)):
            available = np.isfinite(scores[row])

            if not available.any() or np.max(scores[row, available]) <= 0:
                scores[row] = self.item_pop.astype(np.float64)

                if exclude_seen:
                    seen = self.R[user_idx[row]].indices
                    scores[row, seen] = -np.inf

        scores += 1e-9 * (
            self.item_pop / max(self.item_pop.max(), 1)
        )

        k = min(k, scores.shape[1])
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        part_scores = np.take_along_axis(scores, part, axis=1)
        order = np.argsort(-part_scores, axis=1)

        return (
            np.take_along_axis(part, order, 1),
            np.take_along_axis(part_scores, order, 1)
        )

    def topk(self, user_idx, k=10, exclude_seen=True):
        return self.topk_with_scores(user_idx, k, exclude_seen)[0]

    def recommend(self, user_id, k=10, exclude_seen=True) -> pd.DataFrame:
        """Top-K events for one user. Unknown (cold-start) users fall back to popularity."""
        if user_id not in self.catalog.user_index:
            idx = np.argsort(-self.item_pop)[:k]
            sc = self.item_pop[idx]
        else:
            ui = self.catalog.user_index[user_id]
            idx, sc = (a[0] for a in self.topk_with_scores([ui], k, exclude_seen))
        return self._to_frame(user_id, idx, sc)

    def _to_frame(self, user_id, idx, sc):
        meta = [c for c in ["group_id", "city", "country", "start_time"] if c in self.catalog.events.columns]
        out = self.catalog.events[meta].iloc[idx].reset_index()
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        out.insert(0, "user_id", user_id)
        out["score"] = sc
        return out


# =========================================================================== baseline
class PopularityRecommender(BaseRecommender):
    """Recommend the events with most positive interactions in the training data."""
    name = "Popularity"

    def score(self, user_idx):
        return np.tile(self.item_pop, (len(user_idx), 1)).astype(np.float64)


# =========================================================================== content-based
class ContentBasedRecommender(BaseRecommender):
    """User profile = L2-normalised sum of the feature vectors of events the user liked;
    score = cosine(profile, event). Works for brand-new events (no interactions needed)."""
    name = "Content-based"

    def __init__(self, item_features: sp.csr_matrix):
        self.X = item_features

    def _profiles(self, user_idx):
        return normalize(self.R[user_idx] @ self.X)

    def score(self, user_idx):
        return (self._profiles(user_idx) @ self.X.T).toarray()

    # cold-start *user*: build a profile from a handful of liked events
    def recommend_for_events(self, liked_event_ids, k=10) -> pd.DataFrame:
        liked = [self.catalog.item_index[e] for e in liked_event_ids if e in self.catalog.item_index]
        profile = normalize(sp.csr_matrix(np.ones((1, len(liked)))) @ self.X[liked])
        scores = (profile @ self.X.T).toarray()
        scores[0, liked] = -np.inf
        idx = np.argsort(-scores[0])[:k]
        return self._to_frame(-1, idx, scores[0, idx])

    def explain(self, user_id, event_id, n=2):
        """Past events of this user most similar to the recommended one (for 'because you liked ...')."""
        ui = self.catalog.user_index[user_id]
        ii = self.catalog.item_index[event_id]
        seen = self.R[ui].indices
        if len(seen) == 0:
            return []
        sims = (self.X[seen] @ self.X[ii].T).toarray().ravel()
        top = np.argsort(-sims)[:n]
        return [(int(self.catalog.item_ids[seen[t]]), float(sims[t])) for t in top]


# =========================================================================== neighbourhood CF
def _prune_topk(S: sp.spmatrix, k: int) -> sp.csr_matrix:
    """Keep only the k largest similarities in each row; remove the diagonal."""
    S = (S - sp.diags(S.diagonal())).tocsr()
    S.eliminate_zeros()
    rows, cols, vals = [], [], []
    for r in range(S.shape[0]):
        a, b = S.indptr[r], S.indptr[r + 1]
        d = S.data[a:b]
        top = np.argpartition(-d, k - 1)[:k] if b - a > k else np.arange(b - a)
        rows.append(np.full(len(top), r))
        cols.append(S.indices[a:b][top])
        vals.append(d[top])
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=S.shape)


class ItemKNNRecommender(BaseRecommender):
    """Item-based collaborative filtering: score(u, j) = sum_i r_ui * sim(i, j) over the k nearest items."""
    name = "ItemKNN"

    def __init__(self, k_neighbors=50):
        self.k_neighbors = k_neighbors

    def _fit(self):
        Rn = normalize(self.R, axis=0)                 # unit-length item columns -> dot product = cosine
        self.S = _prune_topk(Rn.T @ Rn, self.k_neighbors)

    def score(self, user_idx):
        return (self.R[user_idx] @ self.S).toarray()

    def explain(self, user_id, event_id, n=2):
        ui, ii = self.catalog.user_index[user_id], self.catalog.item_index[event_id]
        seen = self.R[ui].indices
        sims = self.S[seen][:, ii].toarray().ravel()
        top = [t for t in np.argsort(-sims)[:n] if sims[t] > 0]
        return [(int(self.catalog.item_ids[seen[t]]), float(sims[t])) for t in top]


class UserKNNRecommender(BaseRecommender):
    """User-based collaborative filtering: score(u, j) = sum_v sim(u, v) * r_vj over the k nearest users."""
    name = "UserKNN"

    def __init__(self, k_neighbors=50):
        self.k_neighbors = k_neighbors

    def _fit(self):
        Rn = normalize(self.R, axis=1)
        self.S = _prune_topk(Rn @ Rn.T, self.k_neighbors)

    def score(self, user_idx):
        return (self.S[user_idx] @ self.R).toarray()


# =========================================================================== latent factor models
class SVDRecommender(BaseRecommender):
    """PureSVD (Cremonesi et al., 2010): truncated SVD of the binary interaction matrix R ~ U S V^T."""
    name = "SVD"

    def __init__(self, factors=32, seed=42):
        self.factors, self.seed = factors, seed

    def _fit(self):
        k = max(1, min(self.factors, min(self.R.shape) - 1))
        U, s, Vt = svds(self.R.astype(np.float64), k=k, random_state=self.seed)
        self.US, self.Vt = U * s, Vt

    def score(self, user_idx):
        return self.US[user_idx] @ self.Vt


class ALSRecommender(BaseRecommender):
    """Implicit ALS: preference p_ui = 1 if interacted; confidence c_ui = 1 + alpha * r_ui.
    Alternately solves a regularised least-squares problem for user and item factors."""
    name = "ALS"

    def __init__(self, factors=32, regularization=0.1, alpha=20.0, iterations=15, seed=42):
        self.factors, self.reg, self.alpha, self.iterations, self.seed = factors, regularization, alpha, iterations, seed

    def _solve(self, M: sp.csr_matrix, Y: np.ndarray) -> np.ndarray:
        f = Y.shape[1]
        YtY = Y.T @ Y + self.reg * np.eye(f)
        out = np.zeros((M.shape[0], f))
        for r in range(M.shape[0]):
            a, b = M.indptr[r], M.indptr[r + 1]
            if a == b:
                continue
            Yi = Y[M.indices[a:b]]
            c1 = self.alpha * M.data[a:b]                       # c_ui - 1
            A = YtY + (Yi.T * c1) @ Yi
            rhs = (Yi * (1.0 + c1)[:, None]).sum(axis=0)        # sum c_ui * p_ui * y_i  (p_ui = 1)
            out[r] = np.linalg.solve(A, rhs)
        return out

    def _fit(self):
        rng = np.random.default_rng(self.seed)
        R, Rt = self.R.tocsr(), self.R.T.tocsr()
        self.V = rng.normal(scale=0.01, size=(R.shape[1], self.factors))
        self.U = np.zeros((R.shape[0], self.factors))
        for _ in range(self.iterations):
            self.U = self._solve(R, self.V)
            self.V = self._solve(Rt, self.U)

    def score(self, user_idx):
        return self.U[user_idx] @ self.V.T


# =========================================================================== hybrid
def _row_minmax(M: np.ndarray) -> np.ndarray:
    lo, hi = M.min(axis=1, keepdims=True), M.max(axis=1, keepdims=True)
    return (M - lo) / np.where(hi - lo == 0, 1.0, hi - lo)


class HybridRecommender(BaseRecommender):
    """Weighted hybrid: score = sum_m w_m * minmax(score_m). Typical use: latent-factor CF + content-based,
    so that new events (no interactions yet) can still be recommended through their content."""
    name = "Hybrid"

    def __init__(self, components, name=None):
        self.components = components          # list of (model, weight)
        if name:
            self.name = name

    def fit(self, catalog, train_df):
        for m, _ in self.components:
            m.fit(catalog, train_df)
        return super().fit(catalog, train_df)

    def score(self, user_idx):
        return sum(w * _row_minmax(np.asarray(m.score(user_idx), dtype=np.float64)) for m, w in self.components)
