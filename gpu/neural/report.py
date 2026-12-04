"""Compare each changed component with a matched reference on identical people."""
import json
import numpy as np
import pandas as pd
from model.train import replicate_weights
from gpu.research import write
from .cohorts import prepare

CONTRASTS=[("mini_pwl","mlp_pwl"),("mini_scalar","mlp_scalar"),("mini_pwl","mini_scalar"),
           ("mlp_pwl","mlp_scalar"),("mini_pwl","attention_pwl"),("mini_pwl","full_tabm"),
           ("mini_pwl","mini_e20"),("mini_pwl","mini_no_prior"),("mini_pwl","mini_no_clip"),
           ("mini_pwl","mini_base_fields"),("mini_with_younger","mini_pwl"),
           ("mini_with_identified","mini_with_younger"),("mini_with_identified","mini_expanded_base"),
           ("mini_with_identified","catboost_expanded"),("mini_with_identified","xgboost_expanded"),
           ("mini_pwl","catboost"),("mini_pwl","xgboost")]


def frozen_predictions(folder,ids,seed):
    rows=[]
    for path in (folder/str(seed)).glob("fold-*/members.csv"):
        a=pd.read_csv(path).set_index("SEQN")
        rows.append(a.filter(regex=r"^member_").mean(axis=1))
    p=pd.concat(rows,verify_integrity=True).reindex(ids)
    if p.isna().any():
        raise ValueError("Incomplete paired comparison.")
    return p.to_numpy()


def weighted_auc(y,score,weights):
    # Give tied case-control pairs half credit. Ranking is fixed over bootstrap replicates.
    order=np.argsort(score,kind="stable")
    cut=np.r_[0,1+np.flatnonzero(np.diff(score[order]))]
    case=np.add.reduceat(weights[:,order]*y[order],cut,axis=1)
    control=np.add.reduceat(weights[:,order]*(1-y[order]),cut,axis=1)
    numer=(case*(np.cumsum(control,axis=1)-.5*control)).sum(axis=1)
    return numer/(case.sum(axis=1)*control.sum(axis=1))


def write_report(dest,root):
    d=pd.read_csv(dest/"scores.csv")
    outcomes=[]
    comparisons=[]
    for track,g in d.groupby("track"):
        f,_=prepare(track)
        target=f[f["sample"].eq("strict") & f.age.ge(65)].copy()
        y=target.y.to_numpy()
        w=target.w.to_numpy()
        design=f.copy()
        year="cycle_start" if track=="strict65" else "year"
        strata="SDMVSTRA" if track=="strict65" else "strata"
        psu="SDMVPSU" if track=="strict65" else "psu"
        def units(frame):
            return pd.DataFrame(dict(strata=frame[year].astype(str)+"/"+frame[strata].astype(str),
                                     psu=frame[psu],weight=frame.w))
        samples=np.array([w,*replicate_weights(units(target),units(design),200,771)])
        if track!="teeth65":
            samples=samples[(samples@y>0)&(samples@(1-y)>0)]
        for model,ref in CONTRASTS:
            seeds=sorted(set(g[g.model==model].seed)&set(g[g.model==ref].seed))
            if not seeds:
                continue
            estimates=[]
            for arm in [model,ref]:
                probabilities=np.mean([frozen_predictions(dest/track/arm,target.SEQN,s) for s in seeds],axis=0)
                metric=(samples@abs(y-probabilities))/samples.sum(axis=1) if track=="teeth65" else weighted_auc(y,probabilities,samples)
                estimates.append(metric)
            diff=estimates[0]-estimates[1]
            lo,hi=np.quantile(diff[1:],[.025,.975])
            comparisons.append(dict(track=track,model=model,reference=ref,n_seeds=len(seeds),
                                  metric="mae" if track=="teeth65" else "auroc",difference=diff[0],low=lo,high=hi))
        for arm,group in g.groupby("model"):
            if arm in ["catboost","xgboost","catboost_expanded","xgboost_expanded"]:
                continue
            reference="catboost_expanded" if arm in ["mini_with_identified","mini_expanded_base"] else "catboost"
            rows=group.merge(g[g.model==reference],on="seed",suffixes=("","_ref"))
            complete={771,772,773}.issubset(set(rows.seed))
            if track=="teeth65":
                passed=complete and (rows.mae<rows.mae_ref).all() and (rows.zero_brier<=rows.zero_brier_ref).all()
            else:
                passed=complete and (rows.auroc>=.82).all() and (rows.ap>=rows.ap_ref).all() and (rows.brier<=rows.brier_ref).all()
            outcomes.append(dict(track=track,model=arm,reference=reference,three_seeds_present=complete,
                                 development_gate=bool(passed)))
    write(dest/"paired_effects.csv",pd.DataFrame(comparisons).to_csv(index=False))
    write(dest/"candidate_gates.csv",pd.DataFrame(outcomes).to_csv(index=False))
    count=sum(r["development_gate"] for r in outcomes)
    p=root/"CHAT_STATUS.md"
    write(p,p.read_text(encoding="utf-8")+f"\n\nCandidates meeting the development gate: {count}. "
          "Review paired_effects.csv and candidate_gates.csv. An independent cohort is needed for clinical confirmation.\n")
