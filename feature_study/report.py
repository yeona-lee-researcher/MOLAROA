"""Audit paired OOF comparisons, including the direction of changes by fold and seed."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from feature_study.run import MODELS, SEEDS, setup
from gpu.neural.report import weighted_auc
from gpu.research import write
from model.metrics import evaluate_periodontitis
from model.train import replicate_weights


def read_predictions(roots, track, model, field, seed, seniors):
    matches = [p / track / model / field / str(seed) for p in roots
               if (p / track / model / field / str(seed)).is_dir()]
    if len(matches) != 1:
        raise ValueError(f"Expected one run for {track}/{model}/{field}/{seed}.")
    rows = pd.concat([pd.read_csv(p, float_precision="round_trip") for p in matches[0].glob("fold-*/predictions.csv")])
    rows = rows.set_index("SEQN", verify_integrity=True).loc[seniors.SEQN]
    if len(rows) != len(seniors) or not np.array_equal(rows.fold,seniors.fold):
        raise ValueError("OOF assessment IDs or folds have changed.")
    return rows[["prediction","p_zero"]].to_numpy()


def scores(y, prediction, weights, teeth):
    p, zero = prediction.T
    if teeth:
        return {"mae":np.average(abs(p-y),weights=weights), "rmse":np.sqrt(np.average((p-y)**2,weights=weights)),
                "zero_brier":np.average((zero-(y==0))**2,weights=weights)}
    row = evaluate_periodontitis(y,p,weights,.10)
    return {"auroc":row["auroc"],"ap":row["average_precision"],"brier":row["brier"],
            "sensitivity10":row["sensitivity"],"ppv10":row["ppv"],"referral10":row["referral_fraction"]}


def bootstrap_scores(y, prediction, weights, teeth):
    p, zero = prediction.T
    sums = weights.sum(axis=1)
    if teeth:
        return {"mae":(weights@abs(p-y))/sums,"zero_brier":(weights@((zero-(y==0))**2))/sums}
    # Precision at each distinct cutoff, weighted by its increase in recall.
    order = np.argsort(-p,kind="stable")
    cut = np.r_[0, 1+np.flatnonzero(np.diff(p[order]))]
    total = np.add.reduceat(weights[:,order],cut,axis=1)
    hits = np.add.reduceat(weights[:,order]*y[order],cut,axis=1)
    cum_total = total.cumsum(axis=1)
    precision = np.divide(hits.cumsum(axis=1),cum_total,out=np.zeros_like(total),where=cum_total>0)
    return {"auroc":weighted_auc(y,p,weights),"ap":(hits*precision).sum(axis=1)/hits.sum(axis=1),
            "brier":(weights@((p-y)**2))/sums}


def report(roots, out):
    out.mkdir(parents=True,exist_ok=True)
    summary, paired, coverage, by_seed, by_fold = [], [], [], [], []
    for track, models in MODELS.items():
        frame, _, registry = setup(track)
        frame["strata"] = frame.year.astype(str)+"/"+frame.strata.astype(str)
        frame["weight"] = frame.w
        seniors = frame[frame.age.ge(65)]
        y, w = seniors.y.to_numpy(), seniors.w.to_numpy()
        teeth = track == "teeth"
        weights = np.stack([w,*replicate_weights(seniors,frame,400,771)])
        if not teeth:
            weights = weights[(weights@y>0)&(weights@(1-y)>0)]
        for field in registry.code:
            for (year, fold), group in seniors.groupby(["year","fold"]):
                coverage.append(dict(track=track,field=field,year=year,fold=fold,n=len(group),
                                     measured=group[field].notna().sum(),
                                     weighted_coverage=np.average(group[field].notna(),weights=group.w)))
        for model in models:
            seeds = [771] if model=="spline" else SEEDS
            for field in ["baseline",*registry.code]:
                predictions = {}
                seed_metrics = []
                for seed in seeds:
                    predictions[seed] = read_predictions(roots,track,model,field,seed,seniors)
                    measures=scores(y,predictions[seed],w,teeth)
                    seed_metrics.append(measures)
                    by_seed.append(dict(track=track,model=model,field=field,seed=seed,**measures))
                # Mean predicted risk/count across random seeds for each held-out person.
                mean = np.mean(list(predictions.values()),axis=0)
                point = scores(y,mean,w,teeth)
                boot = bootstrap_scores(y,mean,weights,teeth)
                for metric in boot:
                    np.testing.assert_allclose(boot[metric][0],point[metric],atol=1e-10)
                summary.append(dict(track=track,model=model,field=field,n=len(y),events=int((y==0).sum() if teeth else y.sum()),
                                    seeds=len(seeds),**point,**{f"median_{k}":float(np.median([r[k] for r in seed_metrics])) for k in point}))
                if field == "baseline":
                    baseline_boot = boot
                    baseline_seeds = seed_metrics
                    baseline_mean = mean
                    continue
                primary="mae" if teeth else "auroc"
                directions=[]
                for fold in sorted(seniors.fold.unique()):
                    keep=seniors.fold.eq(fold).to_numpy()
                    left=scores(y[keep],mean[keep],w[keep],teeth)
                    right=scores(y[keep],baseline_mean[keep],w[keep],teeth)
                    differences={m:left[m]-right[m] for m in left}
                    by_fold.append(dict(track=track,model=model,field=field,fold=fold,n=keep.sum(),**differences))
                    directions.append(differences[primary])
                for metric in boot:
                    diff=boot[metric]-baseline_boot[metric]
                    low,high=np.quantile(diff[1:],[.025,.975])
                    sign=1 if metric in ("auroc","ap") else -1
                    improved_seeds=sum(sign*(l[metric]-r[metric])>0 for l,r in zip(seed_metrics,baseline_seeds))
                    paired.append(dict(track=track,model=model,field=field,metric=metric,
                        baseline=baseline_boot[metric][0],augmented=boot[metric][0],
                        delta=diff[0],lo95=low,hi95=high,seeds_improved=improved_seeds,n_seeds=len(seeds),
                        primary_folds_improved=sum(((-1 if teeth else 1)*d)>0 for d in directions),
                        n_folds=len(directions),n_bootstrap=len(diff)-1))
    for name, rows in [("scores",summary),("paired",paired),("coverage",coverage),("seeds",by_seed),("fold_deltas",by_fold)]:
        write(out/(name+".csv"),pd.DataFrame(rows).to_csv(index=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots",type=Path,nargs="+")
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with threadpool_limits(limits=2):
        report(args.roots,args.output)
