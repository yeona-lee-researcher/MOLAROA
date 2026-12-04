"""Development-only severe-periodontitis ablations with nested PSU cross-fitting."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import xgboost
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from data_pipeline.food_profile import FOOD
from .explore65 import ROOT, Progress, digest, load_people, save_json
from .residual import neural_scores, tree_scores
from .tabm_candidates import CORE, EXTRA
from .train import SEED, replicate_weights, temporal_partitions

ARMS = ["xgboost", "transformer", "xgb_plus_mlp", "xgb_plus_transformer"]


def folds(frame):
    groups = frame.groupby(["year", "strata", "psu"]).ngroup()
    for fit, evaluate in GroupKFold(n_splits=3).split(frame, groups=groups):
        assert set(groups.iloc[fit]).isdisjoint(groups.iloc[evaluate])
        yield fit, evaluate


def crossfit_tree(train, columns, seed):
    offset = np.full(len(train), np.nan, dtype="float32")
    for fit, holdout in folds(train):
        offset[holdout] = tree_scores(train.iloc[fit], train.iloc[holdout], columns, seed)
    assert np.isfinite(offset).all()
    return offset


def fit_fold(train, target, columns, device, seed):
    tree_dev = crossfit_tree(train, columns, seed)
    tree_test = tree_scores(train, target, columns, seed)
    scores = {"xgboost": tree_test}
    # A standalone Transformer starts at the weighted training prevalence.
    intercept = logit(np.average(train.severe, weights=train.weight))
    for name in ARMS[1:]:
        standalone = name == "transformer"
        start = np.full_like(tree_dev, intercept) if standalone else tree_dev
        base = np.full_like(tree_test, intercept) if standalone else tree_test
        scores[name] = neural_scores(train, target, columns, start, base,
                                     attention=name != "xgb_plus_mlp", device=device, seed=seed)
    return {name: expit(value) for name, value in scores.items()}


def measures(y, p, w):
    return np.array([roc_auc_score(y, p, sample_weight=w), average_precision_score(y, p, sample_weight=w),
                     np.average((y-p)**2, weights=w)])


def study(people, output, device, seed, tracker):
    train, _, _ = temporal_partitions(people, "severe", seed=SEED)
    fit = train.loc[train.severe.notna()].reset_index(drop=True)
    y = fit.severe.to_numpy()
    w = fit.weight.to_numpy()
    groups = fit.groupby(["year", "strata", "psu"]).ngroup()
    predictions = {}
    audit = []
    splits = list(folds(fit))
    views = {"core": CORE, "screen": CORE + EXTRA, "screen_food": CORE + EXTRA + FOOD}
    for view, columns in views.items():
        for arm in ARMS:
            predictions[view, arm] = np.full(len(fit), np.nan)
        for i, (training, holdout) in enumerate(splits):
            tracker.write("outer fold", inputs=view, fold=i+1, n_train=len(training), n_evaluate=len(holdout))
            estimates = fit_fold(fit.iloc[training], fit.iloc[holdout], columns, device, seed+i)
            for arm, probability in estimates.items():
                predictions[view, arm][holdout] = probability
            audit.append(dict(inputs=view, fold=i+1, fit_groups=groups.iloc[training].nunique(),
                              evaluation_groups=groups.iloc[holdout].nunique(), shared_groups=0,
                              train_positive=int(y[training].sum()), eval_positive=int(y[holdout].sum())))
    scores, errors, bands = [], [], []
    labels = ["auroc", "average_precision", "brier"]
    # Resample masked PSUs within each survey year's strata; strata codes can repeat by year.
    fit_design = fit.copy()
    # Reconstitute all design PSUs, including those assigned to the separate calibration partition.
    population = people.loc[people.year.isin(fit.year.unique())].copy()
    strata_map = population.groupby(["year", "strata"]).ngroup()
    full_map = pd.Series(strata_map.to_numpy(), index=population.SEQN)
    fit_design["strata"] = fit.SEQN.map(full_map)
    population["strata"] = strata_map
    weights = list(replicate_weights(fit_design, population, 400, seed))
    for (view, arm), p in predictions.items():
        assert np.isfinite(p).all()
        base = predictions[view, "xgboost"]
        summary = measures(y, p, w)
        scores.append(dict(inputs=view, model=arm, n=len(fit), events=int(y.sum()), **dict(zip(labels, summary))))
        # Compare equal-size referral lists at 20% of people (unweighted capacity diagnostic).
        k = max(1, round(0.2*len(y)))
        chosen = np.argsort(-p, kind="stable")[:k]
        other = np.argsort(-base, kind="stable")[:k]
        added, removed = np.setdiff1d(chosen, other), np.setdiff1d(other, chosen)
        errors.append(dict(inputs=view, model=arm, capacity_people=k, swapped=len(added),
                           cases_gained=int(y[added].sum()), cases_lost=int(y[removed].sum())))
        references = {"minus_xgboost_same_inputs":base, "minus_same_model_core":predictions["core",arm]}
        if view == "screen_food":
            references["minus_same_model_screen"] = predictions["screen",arm]
        for contrast, comparator in references.items():
            draws = []
            for weight in weights:
                keep = weight > 0
                if np.unique(y[keep]).size == 2:
                    draws.append(measures(y[keep],p[keep],weight[keep])-measures(y[keep],comparator[keep],weight[keep]))
            bounds = np.quantile(draws,[0.025,0.975],axis=0)
            for j, metric in enumerate(labels):
                bands.append(dict(inputs=view, model=arm, comparison=contrast, metric=metric,
                                  estimate=summary[j]-measures(y,comparator,w)[j],
                                  low=bounds[0,j], high=bounds[1,j], draws=len(draws)))
    for name, rows in [("development_oof",scores),("paired_differences",bands),("case_turnover",errors),("fold_audit",audit)]:
        pd.DataFrame(rows).to_csv(output / (name+".csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu","cuda"], required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT/"runs")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = args.output_root / f"{stamp}_residual_{args.device}_{uuid4().hex[:6]}"
    directory.mkdir(parents=True)
    tracker = Progress(directory, args.device)
    try:
        tracker.write("starting development-only experiment")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Run 07_SETUP_GPU.cmd.")
        torch.set_num_threads(2)
        paths = [ROOT/"data"/name for name in ["nhanes65_model.csv","screening65.csv","food65.csv"]]
        people = load_people(paths[0],paths[1])
        food = pd.read_csv(paths[2])
        keys = ["SEQN", "year"]
        assert len(people)==len(food) and set(food.columns)==set(keys+FOOD)
        people = people.merge(food,on=keys,validate="one_to_one",how="left",indicator=True)
        if not people["_merge"].eq("both").all():
            raise ValueError("Missing food table participant.")
        sources = ["residual.py","residual_study.py","train.py","features.py","tabm_candidates.py","explore65.py"]
        save_json(directory/"run.json",dict(study="nested_development_only", device=args.device,
                  gpu=torch.cuda.get_device_name() if args.device=="cuda" else None, seed=args.seed,
                  split_seed=SEED, versions={"xgboost": xgboost.__version__, **{p:version(p) for p in ["torch","scikit-learn","pandas","numpy"]}},
                  code_sha256={n:digest(Path(__file__).with_name(n)) for n in sources},
                  inputs={p.name:digest(p) for p in paths}, historical_scored=False))
        with threadpool_limits(limits=2):
            study(people, directory, args.device, args.seed, tracker)
        tracker.write("complete")
    except BaseException as error:
        tracker.write("stopped", error_type=type(error).__name__, message=str(error))
        raise


if __name__ == "__main__":
    main()
