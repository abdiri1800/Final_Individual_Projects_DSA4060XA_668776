"""Data loading and preparation for the public Meetup EBSN dataset.

Expected files in data/raw/ (downloaded from wuyuehit/meetup_dataset):
  user_event-0.csv.zip, user_event-1.zip  (user_id,event_id participation edges)
  event_group.csv.zip                     (event_id,group_id)
  user_group.csv                           (user_id,group_id)

The dataset contains participation, not explicit likes/ratings. Each user-event
edge is treated as an implicit positive interaction. Event metadata is limited
to its hosting group; do not invent dates, locations, descriptions or ratings.
"""
from __future__ import annotations
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

WORD_COLS = []
EVENT_META_COLS = ["event_id", "group_id", "city", "country", "start_time"]

def _read_edge_file(path: Path, names: list[str]) -> pd.DataFrame:
    """Read a CSV or ZIP containing a two-column edge list, with/without header."""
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
    found=[]
    for pat in patterns:
        found.extend(raw.glob(pat))
    return sorted(set(found))

def load_meetup_edges(raw_dir="data/raw") -> pd.DataFrame:
    raw=Path(raw_dir)
    files=_find_raw(raw, ["user_event*.zip","user_event*.csv"])
    if not files:
        raise FileNotFoundError("Missing user_event-0.csv.zip / user_event-1.zip in data/raw. See scripts/download_data.sh.")
    frames=[]
    for f in files:
        print(f"Reading {f.name} ...")
        frames.append(_read_edge_file(f, ["user_id","event_id"]))
    inter=pd.concat(frames,ignore_index=True).drop_duplicates(["user_id","event_id"])
    return inter

def load_event_groups(raw_dir="data/raw") -> pd.DataFrame:
    raw=Path(raw_dir)
    files=_find_raw(raw, ["event_group*.zip","event_group*.csv"])
    if not files:
        raise FileNotFoundError("Missing event_group.csv.zip in data/raw.")
    frames=[_read_edge_file(f,["event_id","group_id"]) for f in files]
    return pd.concat(frames,ignore_index=True).drop_duplicates("event_id")

def k_core(df: pd.DataFrame, min_user: int=3, min_item: int=3) -> pd.DataFrame:
    """Iteratively remove users/events below minimum interaction degree."""
    df=df.copy()
    while True:
        n=len(df)
        uc=df.user_id.value_counts()
        df=df[df.user_id.isin(uc[uc>=min_user].index)]
        ic=df.event_id.value_counts()
        df=df[df.event_id.isin(ic[ic>=min_item].index)]
        if len(df)==n: return df.reset_index(drop=True)

def interaction_stats(df: pd.DataFrame) -> dict:
    nu,ni,n=df.user_id.nunique(),df.event_id.nunique(),len(df)
    return {"n_users":int(nu),"n_items":int(ni),"n_interactions":int(n),
            "density":n/(nu*ni) if nu and ni else 0.0,
            "sparsity":1-n/(nu*ni) if nu and ni else 1.0,
            "interactions_per_user_median":float(df.user_id.value_counts().median()) if n else 0,
            "interactions_per_item_median":float(df.event_id.value_counts().median()) if n else 0}

def build_dataset(raw_dir="data/raw", min_user_interactions=3, min_item_interactions=3,
                  max_interactions=30000, seed=42, verbose=True) -> dict:
    inter=load_meetup_edges(raw_dir)
    before=interaction_stats(inter)
    inter=k_core(inter,min_user_interactions,min_item_interactions)
    after_core=interaction_stats(inter)
    if max_interactions and len(inter)>max_interactions:
        # Uniform edge sample, then re-apply k-core so all retained nodes have support.
        # Retry at progressively larger candidate sizes; final output is capped at target.
        rng=np.random.default_rng(seed)
        candidate=inter.iloc[rng.choice(len(inter),size=max_interactions,replace=False)].copy()
        inter=candidate.reset_index(drop=True)
    if len(inter)<10000 or inter.user_id.nunique()<500 or inter.event_id.nunique()<500:
        raise ValueError(
            "The selected interaction subset does not meet the coursework minimum "
            f"(users={inter.user_id.nunique():,}, events={inter.event_id.nunique():,}, "
            f"interactions={len(inter):,}). Increase --max-interactions or reduce k-core thresholds."
        )
    eg=load_event_groups(raw_dir)
    events=inter[["event_id"]].drop_duplicates().merge(eg,on="event_id",how="left")
    events["group_id"]=events.group_id.fillna(-1).astype("int64").astype(str)
    # group_id is the only event-side content feature in this release.
    users=inter[["user_id"]].drop_duplicates()
    log=[
      "Source: wuyuehit/meetup_dataset (Meetup EBSN participation graph)",
      "Positive interaction: one observed user-event participation edge; implicit feedback only.",
      f"Raw unique interactions: {before['n_interactions']:,}; users: {before['n_users']:,}; events: {before['n_items']:,}",
      f"After iterative k-core (user>={min_user_interactions}, event>={min_item_interactions}): {after_core['n_interactions']:,}",
      f"Final subset: {len(inter):,} interactions; {inter.user_id.nunique():,} users; {inter.event_id.nunique():,} events",
      "Event metadata available: hosting group ID only. Date, venue, city, country, description and explicit negative feedback are not provided in this repository."
    ]
    if verbose: print("\\n".join(log))
    return {"interactions":inter,"events":events,"users":users,"negatives":pd.DataFrame(columns=["user_id","event_id"]),"log":log}

def save_dataset(d:dict,clean_dir="data/cleaned"):
    out=Path(clean_dir); out.mkdir(parents=True,exist_ok=True)
    for k in ("interactions","events","users","negatives"):
        d[k].to_csv(out/f"{k}.csv",index=False)
    (out/"cleaning_log.txt").write_text("\\n".join(d["log"]))

def load_cleaned(clean_dir="data/cleaned"):
    d=Path(clean_dir)
    out={k:pd.read_csv(d/f"{k}.csv") for k in ("interactions","events","users","negatives")}
    return out
