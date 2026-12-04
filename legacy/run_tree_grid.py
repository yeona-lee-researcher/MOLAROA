"""Run the original five-fold tree search. Checkpoint each candidate for resumption.

Keep the checkpoint folder private: it contains a held-out probability per person.
The summary directory contains aggregate results and the winning model's ROC.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from r_folds import caret_binary_folds
from run_periodontal import load_private_engine, show_performance


def fit_candidate(frame, prepared, folds, model, candidate, parameters, cache, repo):
    load_private_engine(repo)
    from decision_garden.oral_health.cv import tuned_tree_oof
    path = cache / f"{model}_{candidate:02d}.npz"
    if path.is_file():
        return path
    # The original Python search varies its RNG by candidate number and outer fold.
    with threadpool_limits(limits=1):
        predicted, details = tuned_tree_oof(frame, prepared, folds, kind=model, grid=[parameters],
                                            seed=42+1000*candidate,n_jobs=1)
    mean_auc = details["tuning_table"].iloc[0]["mean_cv_auc"]
    temporary = path.with_suffix(".incomplete.npz")
    np.savez_compressed(temporary, mean_auc=float(mean_auc), predicted=predicted)
    temporary.replace(path)
    return path


def run(source, repo, output, scratch, models, workers):
    from decision_garden.oral_health.cv import make_outer_folds, default_rf_grid, default_xgb_grid
    from decision_garden.oral_health.modeling import prepare_model_data
    from decision_garden.oral_health import cv
    # Include both input and engine version in the private cache key.
    version = hashlib.sha256(source.read_bytes() + Path(cv.__file__).read_bytes()
                             + Path(__file__).read_bytes()).hexdigest()[:20]
    cache = scratch / version
    cache.mkdir(parents=True,exist_ok=True)
    output.mkdir(parents=True,exist_ok=True)
    prepared = prepare_model_data(pd.read_csv(source,low_memory=False), profile="ml")
    frame = prepared.complete_frame()
    labels = frame[prepared.outcome]
    folds = make_outer_folds(labels, fold_ids=caret_binary_folds(labels))
    for model in models:
        grid = default_rf_grid(len(prepared.covariates)) if model == "rf" else default_xgb_grid()
        paths = Parallel(n_jobs=workers,verbose=10)(
            delayed(fit_candidate)(frame,prepared,folds,model,i,parameters,cache,repo)
            for i, parameters in enumerate(grid))
        scores = []
        for path in paths:
            with np.load(path) as checkpoint:
                scores.append(float(checkpoint["mean_auc"]))
        best = int(np.argmax(scores))
        tuning = pd.DataFrame(grid)
        tuning["mean_unweighted_fold_auc"] = scores
        tuning["selected"] = np.arange(len(grid)) == best
        tuning.to_csv(output / f"tuning_{model}.csv",index=False)
        with np.load(paths[best]) as winner:
            frame["held_out_probability"] = winner["predicted"]
        boot = show_performance(frame,"held_out_probability",model,output,"weighted")
        row = dict(model=model,design="5-fold pooled OOF",n=len(frame),cases=int(labels.sum()),
                   weighted_auc=boot.est,lower=boot.ci[0],upper=boot.ci[1],run_mode="original-grid")
        pd.DataFrame([row]).to_csv(output / f"metric_{model}.csv",index=False)
        print(json.dumps(row),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--private-cache",type=Path,required=True)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1]/"private_engine")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--models",nargs="+",choices=["rf","xgb"],default=["rf","xgb"])
    args = parser.parse_args()
    load_private_engine(args.repo)
    run(args.input,args.repo,args.output,args.private_cache,args.models,args.workers)
