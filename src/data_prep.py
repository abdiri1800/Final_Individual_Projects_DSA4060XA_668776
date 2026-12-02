"""Data loading and preparation for the public Meetup EBSN dataset.

This version samples USERS and preserves a useful amount of each user's history.
It avoids uniform edge sampling, which produced almost one interaction per user.
"""
from __future__ import annotations
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

# Compatibility constant used by the existing recommender module.
WORD_COLS = []


def _read_edge_file(path: Path, names: list[str]) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            candidates = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if not candidates:
                raise ValueError(f"No CSV found inside {path}")
            with z.open(candidates[0]) as f:
                raw = pd.read_csv(f, header=None, names=names, dtype="string")
    else:
        raw = pd.read_csv(path, header=None, names=names, dtype="string")
    for c in names:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    return raw.dropna(subset=names).astype({c: "int64" for c in names}).drop_duplicates()


def _find_raw(raw: Path, patterns: list[str]) -> list[Path]:
    found = []
    for pat in patterns:
        found.extend(raw.glob(pat))
    return sorted(set(found))


def load_meetup_edges(raw_dir="data/raw") -> pd.DataFrame:
    raw = Path(raw_dir)
    files = _find_raw(raw, ["user_event*.zip", "user_event*.csv"])
    if not files:
        raise FileNotFoundError("Missing user_event-0.csv.zip / user_event-1.zip in data/raw.")
    frames = []
    for f in files:
        print(f"Reading {f.name} ...")
        frames.append(_read_edge_file(f, ["user_id", "event_id"]))
    return pd.concat(frames, ignore_index=True).drop_duplicates(["user_id", "event_id"])


def load_event_groups(raw_dir="data/raw") -> pd.DataFrame:
    raw = Path(raw_dir)
    files = _find_raw(raw, ["event_group*.zip", "event_group*.csv"])
    if not files:
        raise FileNotFoundError("Missing event_group.csv.zip in data/raw.")
    frames = [_read_edge_file(f, ["event_id", "group_id"]) for f in files]
    return pd.concat(frames, ignore_index=True).drop_duplicates("event_id")


def k_core(df: pd.DataFrame, min_user: int = 3, min_item: int = 3) -> pd.DataFrame:
    """Iteratively remove users/events below minimum interaction degree."""
    df = df.copy()
    while True:
        old_n = len(df)
        uc = df.user_id.value_counts()
        df = df[df.user_id.isin(uc[uc >= min_user].index)]
        ic = df.event_id.value_counts()
        df = df[df.event_id.isin(ic[ic >= min_item].index)]
        if len(df) == old_n:
            return df.reset_index(drop=True)


def interaction_stats(df: pd.DataFrame) -> dict:
    nu, ni, n = df.user_id.nunique(), df.event_id.nunique(), len(df)
    return {
        "n_users": int(nu), "n_items": int(ni), "n_interactions": int(n),
        "density": n / (nu * ni) if nu and ni else 0.0,
        "sparsity": 1 - n / (nu * ni) if nu and ni else 1.0,
        "interactions_per_user_median": float(df.user_id.value_counts().median()) if n else 0,
        "interactions_per_item_median": float(df.event_id.value_counts().median()) if n else 0,
    }


def build_dataset(raw_dir="data/raw", min_user_interactions=3, min_item_interactions=3,
                  max_interactions=30000, seed=42, verbose=True,
                  target_users=1500, max_per_user=20) -> dict:
    """Build a reproducible user-centred sample with repeat interactions per user.

    We first apply k-core filtering to the full graph. We then select active users,
    retain up to max_per_user interactions per selected user, and re-apply k-core.
    This preserves user histories instead of randomly selecting isolated edges.
    """
    rng = np.random.default_rng(seed)
    inter = load_meetup_edges(raw_dir)
    before = interaction_stats(inter)

    inter = k_core(inter, min_user_interactions, min_item_interactions)
    after_core = interaction_stats(inter)

    
    # EVENT-CENTRED SAMPLING
    # Select popular events first, then users who participated in them.
    # This preserves event overlap for collaborative filtering.

    target_events = 2000
    active_min = 5

    # Rank events by their interaction counts in the full k-core graph.
    event_degree = inter["event_id"].value_counts()
    popular_events = event_degree.head(target_events).index

    event_candidate = inter[
        inter["event_id"].isin(popular_events)
    ].copy()

    # Select users with sufficient participation in the chosen events.
    user_degree = event_candidate["user_id"].value_counts()
    eligible_users = user_degree[user_degree >= active_min].index.to_numpy()

    if len(eligible_users) < 500:
        raise ValueError(
            f"Only {len(eligible_users):,} users have at least "
            f"{active_min} interactions in the selected popular events. "
            "Increase target_events."
        )

    n_users = min(target_users, len(eligible_users))

    # Prefer users with more interactions in the selected event pool.
    eligible_degree = user_degree.loc[eligible_users]
    selected_users = (
        eligible_degree.sort_values(ascending=False)
        .head(n_users)
        .index
    )

    candidate = event_candidate[
        event_candidate["user_id"].isin(selected_users)
    ].copy()

    # Retain a reproducible sample of each user's event history.
    candidate["_sample_order"] = rng.random(len(candidate))

    cap = max_per_user
    if max_interactions:
        cap = min(cap, max(5, max_interactions // n_users))

    candidate = (
        candidate.sort_values(["user_id", "_sample_order"])
        .groupby("user_id", sort=False)
        .head(cap)
        .drop(columns="_sample_order")
        .reset_index(drop=True)
    )

    # Remove users who have too little history after sampling.
    user_counts = candidate["user_id"].value_counts()
    keep_users = user_counts[user_counts >= 5].index
    candidate = candidate[
        candidate["user_id"].isin(keep_users)
    ].reset_index(drop=True)


    # Do not re-apply item k-core after user sampling. The sampled subgraph is
    # much sparser than the full graph, and iterative item-degree pruning can
    # cascade until every edge is removed. Selected users already have >=10
    # interactions in the full-graph k-core; preserve those histories here.
    # Warm/cold item handling is performed explicitly by the evaluation code.
    user_counts = candidate.user_id.value_counts()
    keep_users = user_counts[user_counts >= 5].index
    candidate = candidate[candidate.user_id.isin(keep_users)].reset_index(drop=True)

    if max_interactions and len(candidate) > max_interactions:
        # This should rarely occur because of the per-user cap. If it does,
        # reduce the number of users, not the number of individual edges.
        raise ValueError(
            f"User-centred sample has {len(candidate):,} interactions, exceeding "
            f"the {max_interactions:,} cap. Lower target_users or max_per_user."
        )

    stats = interaction_stats(candidate)
    if (stats["n_interactions"] < 10000 or stats["n_users"] < 500
            or stats["n_items"] < 500):
        raise ValueError(
            "The user-centred subset does not meet coursework minimums "
            f"(users={stats['n_users']:,}, events={stats['n_items']:,}, "
            f"interactions={stats['n_interactions']:,}). Try target_users=2000 "
            "or max_per_user=25."
        )

    eg = load_event_groups(raw_dir)
    events = candidate[["event_id"]].drop_duplicates().merge(eg, on="event_id", how="left")
    events["group_id"] = events.group_id.fillna(-1).astype("int64").astype(str)
    users = candidate[["user_id"]].drop_duplicates()

    log = [
        "Source: wuyuehit/meetup_dataset (Meetup EBSN participation graph)",
        "Positive interaction: one observed user-event participation edge; implicit feedback only.",
        f"Raw unique interactions: {before['n_interactions']:,}; users: {before['n_users']:,}; events: {before['n_items']:,}",
        f"After full-graph k-core: {after_core['n_interactions']:,}",
        f"Sampling: event-centred selection of up to 2,000 popular events, "
	f"followed by up to {target_users:,} highly active users; "
	f"up to {max_per_user} interactions per user.",
        f"Final subset: {stats['n_interactions']:,} interactions; {stats['n_users']:,} users; {stats['n_items']:,} events",
        f"Median interactions/user: {stats['interactions_per_user_median']:.1f}; median interactions/event: {stats['interactions_per_item_median']:.1f}",
        "Event metadata available: hosting group ID only. Date, venue, city, country, description and explicit negative feedback are not provided in this repository.",
    ]
    if verbose:
        print("\n".join(log))
    return {
        "interactions": candidate, "events": events, "users": users,
        "negatives": pd.DataFrame(columns=["user_id", "event_id"]), "log": log
    }


def save_dataset(d: dict, clean_dir="data/cleaned"):
    out = Path(clean_dir)
    out.mkdir(parents=True, exist_ok=True)
    for key in ("interactions", "events", "users", "negatives"):
        d[key].to_csv(out / f"{key}.csv", index=False)
    (out / "cleaning_log.txt").write_text("\n".join(d["log"]), encoding="utf-8")


def load_cleaned(clean_dir="data/cleaned"):
    d = Path(clean_dir)
    return {k: pd.read_csv(d / f"{k}.csv") for k in ("interactions", "events", "users", "negatives")}
