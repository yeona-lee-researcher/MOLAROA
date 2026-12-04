"""Which intake fields help? Compare named data blocks on identical development PSU folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from data_pipeline.food_profile import FOOD
from .explore65 import ROOT, load_people
from .residual import FieldEncoder, tree_scores
from .residual_study import folds, measures
from .tabm_candidates import CORE, EXTRA, train_trees, tree_prediction
from .train import SEED, temporal_partitions


def development():
    people = load_people(ROOT/"data/nhanes65_model.csv", ROOT/"data/screening65.csv")
    food = pd.read_csv(ROOT/"data/food65.csv")
    people = people.merge(food,on=["year","SEQN"],validate="one_to_one",how="left",indicator=True)
    if not people["_merge"].eq("both").all() or len(people)!=len(food):
        raise ValueError("Inconsistent food cohort.")
    train, _, _ = temporal_partitions(people, "severe", seed=SEED)
    return train.loc[train.severe.notna()].reset_index(drop=True)


def run(output, seed):
    frame = development()
    output.mkdir(parents=True,exist_ok=True)
    candidates = {"core": CORE, "oral_rating": CORE+EXTRA[:1], "smoking_intensity":CORE+EXTRA[1:],
                  "screen":CORE+EXTRA, "food_groups":CORE+FOOD, "screen_food":CORE+EXTRA+FOOD}
    availability = []
    for year, cycle in frame.groupby("year"):
        for name in CORE + EXTRA + FOOD:
            valid = cycle[name].notna()
            availability.append(dict(year=year,feature=name,eligible=len(cycle),recorded=int(valid.sum()),
                                     weighted_observed=np.average(valid,weights=cycle.weight)))
    pd.DataFrame(availability).to_csv(output/"development_availability.csv",index=False)
    rows = []
    y, w = frame.severe.to_numpy(), frame.weight.to_numpy()
    for name, columns in candidates.items():
        predictions = {arm:np.zeros(len(frame)) for arm in ["logistic","xgboost","catboost"]}
        for i,(fit,evaluate) in enumerate(folds(frame)):
            train,target=frame.iloc[fit],frame.iloc[evaluate]
            encoder=FieldEncoder(train,columns)
            logistic=LogisticRegression(C=0.1,max_iter=500)
            logistic.fit(encoder.transform(train),train.severe,sample_weight=train.weight/train.weight.mean())
            predictions["logistic"][evaluate]=logistic.predict_proba(encoder.transform(target))[:,1]
            predictions["xgboost"][evaluate]=expit(tree_scores(train,target,columns,seed+i))
            tree=train_trees(train,columns,"severe",seed+i)
            predictions["catboost"][evaluate]=tree_prediction(tree,target,columns)[:,0]
        for arm, scores in predictions.items():
            auc, ap, brier=measures(y,scores,w)
            rows.append(dict(inputs=name,model=arm,n=len(frame),events=int(y.sum()),auroc=auc,average_precision=ap,brier=brier))
        print(name,flush=True)
    pd.DataFrame(rows).to_csv(output/"development_oof.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output,args.seed)
