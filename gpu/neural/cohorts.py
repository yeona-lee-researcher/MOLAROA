"""Fixed person/PSU development cohorts for architecture and training-population comparisons."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from model.explore65 import load_people
from model.tabm_candidates import CORE,EXTRA
from model.features import CATEGORIES
from model.train import temporal_partitions,SEED

ROOT=Path(__file__).resolve().parents[2]


def prepare(track):
    if track=="strict65":
        source=ROOT/"data/neural"
        frame=pd.read_csv(source/"development37.csv.gz",float_precision="round_trip")
        fields=json.loads((source/"fields.json").read_text())
        assert frame.cycle_start.max()==2011 or frame.cycle_start.max()==2012
        return frame,fields
    raw=load_people(ROOT/"data/nhanes65_model.csv",ROOT/"data/screening65.csv")
    task="retained" if track=="teeth65" else "severe"
    train,_,_=temporal_partitions(raw,task,seed=SEED)
    frame=train[train[task].notna()].copy().reset_index(drop=True)
    frame["group"]=frame.groupby(["year","strata","psu"]).ngroup()
    frame["w"]=frame.weight
    frame["y"]=frame[task]
    frame["sample"]="strict"
    frame["fold"]=-1
    for i,(_,assess) in enumerate(GroupKFold(n_splits=3).split(frame,groups=frame.group)):
        frame.loc[assess,"fold"]=i
    columns=CORE+EXTRA
    return frame,dict(numeric=[c for c in columns if c not in CATEGORIES],
                      categorical=[c for c in columns if c in CATEGORIES],base=CORE)


def partition(frame,fold,pool):
    strict=frame["sample"].eq("strict")
    test=frame[strict & frame.age.ge(65) & frame.fold.eq(fold)]
    eligible=~frame.group.isin(test.group) & frame.fold.ne(fold)
    if pool=="older":
        eligible &= frame.age.ge(65)
    if pool!="expanded":
        eligible &= strict
    train=frame[eligible].copy()
    assert set(train.SEQN).isdisjoint(test.SEQN) and set(train.group).isdisjoint(test.group)
    assert test.age.ge(65).all() and len(test)>0
    w=train.w.to_numpy(float).copy()
    extra=train["sample"].ne("strict").to_numpy()
    if extra.any():
        y=train.y.to_numpy()
        p=np.average(y[~extra],weights=w[~extra])
        q=np.average(y[extra],weights=w[extra])
        assert 0<p<1 and 0<q<1
        w[extra]*=.25
        w[extra & (y==1)]*=p/q
        w[extra & (y==0)]*=(1-p)/(1-q)
    return train,test,w


def plan(track):
    cases=[("mlp_scalar","mlp",False),("mlp_pwl","mlp",True),("mini_scalar","mini",False),
           ("mini_pwl","mini",True),("full_tabm","full",True),("attention_pwl","attention",True),
           ("catboost","catboost",False),("xgboost","xgboost",False)]
    rows=[dict(name=n,family=f,embed=e,pool="older",view="all",epochs=10,prior=True,clip=True) for n,f,e in cases]
    anchor=next(r for r in rows if r["name"]=="mini_pwl")
    for name,update in [("mini_e20",dict(epochs=20)),("mini_base_fields",dict(view="base")),
                        ("mini_no_prior",dict(prior=False)),("mini_no_clip",dict(clip=False))]:
        rows.append(dict(anchor,**{"name":name,**update}))
    if track=="strict65":
        rows.extend([dict(anchor,name="mini_with_younger",pool="adult"),
                     dict(anchor,name="mini_with_identified",pool="expanded"),
                     dict(anchor,name="mini_expanded_base",pool="expanded",view="base"),
                     dict(rows[6],name="catboost_expanded",pool="expanded"),
                     dict(rows[7],name="xgboost_expanded",pool="expanded")])
    return rows
