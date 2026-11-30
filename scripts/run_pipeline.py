"""Reproducible Meetup event recommender pipeline. Run: python scripts/run_pipeline.py"""
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data_prep import build_dataset, save_dataset
from src.evaluation import evaluate_model, grid_search, split_interactions
from src.recommender import (ALSRecommender,Catalog,ContentBasedRecommender,HybridRecommender,
    ItemKNNRecommender,PopularityRecommender,SVDRecommender,build_item_features)
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument("--raw",default=str(ROOT/"data/raw"))
p.add_argument("--min-user",type=int,default=3)
p.add_argument("--min-item",type=int,default=3)
p.add_argument("--max-interactions",type=int,default=30000)
p.add_argument("--seed",type=int,default=42)
a=p.parse_args()
d=build_dataset(a.raw,a.min_user,a.min_item,a.max_interactions,a.seed)
save_dataset(d,ROOT/"data/cleaned")
cat=Catalog(d["interactions"],d["events"]); X=build_item_features(cat)
train,val,test=split_interactions(d["interactions"],test_frac=.2,val_frac=.1,strategy="random",seed=a.seed)
for name,df in [("train",train),("val",val),("test",test)]:
    df[["user_id","event_id"]].to_csv(ROOT/f"data/cleaned/{name}.csv",index=False)
print(f"Split: train={len(train):,}; validation={len(val):,}; test={len(test):,}")
_,bs=grid_search(lambda factors:SVDRecommender(factors),{"factors":[8,16,32]},cat,train,val,item_vectors=X)
_,ba=grid_search(lambda factors,alpha:ALSRecommender(factors,alpha=alpha,iterations=10),
    {"factors":[16,32],"alpha":[10.,30.]},cat,train,val,item_vectors=X)
_,bk=grid_search(lambda k_neighbors:ItemKNNRecommender(k_neighbors),
    {"k_neighbors":[20,50]},cat,train,val,item_vectors=X)
als=ALSRecommender(int(ba["factors"]),alpha=float(ba["alpha"]),iterations=10)
models=[PopularityRecommender(),ContentBasedRecommender(X),ItemKNNRecommender(int(bk["k_neighbors"])),
        SVDRecommender(int(bs["factors"])),als]
models.append(HybridRecommender([(als,.7),(ContentBasedRecommender(X),.3)],name="Hybrid (ALS 0.7 + Group content 0.3)"))
rows=[]; samples=[]
for m in models:
    m.fit(cat,train); metrics,topk,users=evaluate_model(m,cat,test,ks=(5,10),item_vectors=X)
    rows.append({"model":m.name,**metrics})
    print(f"{m.name}: NDCG@10={metrics.get('ndcg@10',float('nan')):.4f}; Recall@10={metrics.get('recall@10',float('nan')):.4f}")
    for u in cat.user_ids[users[:5]]: samples.append(m.recommend(u,5).assign(model=m.name))
(ROOT/"results").mkdir(exist_ok=True)
pd.DataFrame(rows).set_index("model").to_csv(ROOT/"results/model_comparison.csv")
if samples: pd.concat(samples).to_csv(ROOT/"results/sample_recommendations.csv",index=False)
print("Saved results/model_comparison.csv and results/sample_recommendations.csv")
