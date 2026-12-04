"""Compare fixed models on identical assessment IDs, pooled and age-specific training."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from age_study.models import linear_model, residual_model
from gpu.neural.cohorts import ROOT, prepare
from gpu.neural.networks import fit_encoder
from gpu.neural.study import state_id
from gpu.neural.train_fold import neural, trees
from gpu.research import single_worker, write
from gpu.tabm_night import keep_awake
from model.features import CATEGORIES
from model.metrics import evaluate_periodontitis
from model.tabm_candidates import CORE, EXTRA

TASKS = ("strict", "screen", "teeth")
MODELS = ("linear", "spline", "age_interaction", "resnet", "mini", "mlp", "attention", "xgboost", "catboost")
POOLS = ("all", "under65", "older65")
LINEAR = ("linear", "spline", "age_interaction")


def source(track):
    if track == "strict":
        frame, fields = prepare("strict65")
        frame = frame.loc[frame["sample"].eq("strict")].copy()
        frame = frame.rename(columns={"cycle_start": "year", "SDMVSTRA": "strata", "SDMVPSU": "psu"})
    else:
        frame = pd.read_csv(ROOT / f"data/age_study/{track}.csv.gz", float_precision="round_trip")
        fields = {"numeric": [c for c in CORE + EXTRA if c not in CATEGORIES],
                  "categorical": [c for c in CORE + EXTRA if c in CATEGORIES]}
    if not frame.age.ge(30).all() or not frame.SEQN.is_unique:
        raise ValueError("Unexpected ages or duplicate people.")
    if frame.groupby(["year", "strata", "psu"]).fold.nunique().ne(1).any():
        raise ValueError("A PSU crosses folds.")
    if frame.year.max() >= (2017 if track == "teeth" else 2013):
        raise ValueError("A temporal assessment release entered development.")
    return frame.sort_values("SEQN"), fields


def population(frame, group):
    if group == "older65":
        return frame.loc[frame.age.ge(65)]
    if group == "under65":
        return frame.loc[frame.age.lt(65)]
    return frame


def predict(train, test, fields, model, task, seed, device, folder, progress):
    w = train.w.to_numpy()
    rules = fit_encoder(train, fields["numeric"], fields["categorical"], w)
    if model in LINEAR:
        return linear_model(train, test, w, rules, model, task)
    if model == "resnet":
        return residual_model(train, test, w, rules, task, seed, device, folder, progress)
    if model in ("catboost", "xgboost"):
        members, zero, _ = trees(train, test, w, rules, model, task, seed, folder)
    else:
        spec = dict(family=model, embed=True, epochs=10, prior=True, clip=True)
        members, zero, _ = neural(train, test, w, rules, spec, task, seed, device, folder,
                                  lambda epoch, loss: progress(epoch))
    return members.mean(axis=1), zero


def score(track, trained, model, seed, frame, predictions):
    merged = frame.merge(predictions, on="SEQN", validate="one_to_one", how="outer", indicator=True)
    if not merged["_merge"].eq("both").all() or not np.isfinite(merged.prediction).all():
        raise ValueError("OOF predictions do not cover the exact assessment population.")
    rows = []
    groups = POOLS if trained == "all" else [trained]
    for assessed in groups:
        part = population(merged, assessed)
        y, p, w = [part[c].to_numpy() for c in ("y", "prediction", "w")]
        row = dict(track=track, trained=trained, assessed=assessed, model=model, seed=seed, n=len(y))
        if track == "teeth":
            row.update(events=int((y == 0).sum()), mae=np.average(np.abs(y-p), weights=w),
                       rmse=np.sqrt(np.average((y-p)**2, weights=w)),
                       zero_brier=np.average(((y == 0) - part.p_zero)**2, weights=w))
        else:
            row.update(events=int(y.sum()), **evaluate_periodontitis(y, p, w, .10))
        rows.append(row)
    return rows


def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Run 07_SETUP_GPU.cmd.")
    torch.set_num_threads(2)
    base, env = state_id(args.device)
    digest = hashlib.sha256(base.encode())
    for file in [Path(__file__), Path(__file__).with_name("models.py"), *sorted((ROOT / "data/age_study").glob("*.gz"))]:
        digest.update(file.read_bytes())
    dest = args.output / digest.hexdigest()[:16]
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "environment.json", json.dumps(env, indent=2))
    for track in args.tracks:
        frame, fields = source(track)
        task = "retained" if track == "teeth" else "severe"
        for trained in args.pools:
            eligible = population(frame, trained)
            for model in args.models:
                # With one age group, the age-interaction model equals the spline model.
                if model == "age_interaction" and trained != "all":
                    continue
                seeds = [771] if model in LINEAR else args.seeds
                for seed in seeds:
                    folder = dest / track / trained / model / str(seed)
                    finished = folder / "scores.csv"
                    if finished.exists():
                        continue
                    folds = []
                    for fold in sorted(eligible.fold.unique()):
                        out = folder / f"fold-{fold}"
                        out.mkdir(parents=True, exist_ok=True)
                        path = out / "predictions.csv"
                        if not path.exists():
                            train = eligible.loc[eligible.fold.ne(fold)]
                            test = eligible.loc[eligible.fold.eq(fold)]
                            tag = f"{track} | train {trained} | {model} | seed {seed} | fold {fold}"
                            print(tag, flush=True)
                            write(args.output / "CHAT_STATUS.md", tag)
                            progress = lambda epoch: write(args.output / "CHAT_STATUS.md", f"{tag} | epoch {epoch}/10")
                            pred, zero = predict(train, test, fields, model, task, seed + int(fold),
                                                 args.device, out, progress)
                            rows = pd.DataFrame(dict(SEQN=test.SEQN.to_numpy(), prediction=pred, p_zero=zero))
                            write(path, rows.to_csv(index=False))
                        folds.append(pd.read_csv(path, float_precision="round_trip"))
                    scores = score(track, trained, model, seed, eligible, pd.concat(folds))
                    write(finished, pd.DataFrame(scores).to_csv(index=False))
                    collected = [pd.read_csv(f) for f in sorted(dest.glob("*/*/*/*/scores.csv"))]
                    write(dest / "all_scores.csv", pd.concat(collected, ignore_index=True).to_csv(index=False))
    if not (dest / "all_scores.csv").is_file():
        raise ValueError("No runnable configurations.")
    write(args.output / "CHAT_STATUS.md", f"Requested fits completed. Results: {dest.name}/all_scores.csv")
    print(dest / "all_scores.csv", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--tracks", choices=TASKS, nargs="+", default=TASKS)
    p.add_argument("--pools", choices=POOLS, nargs="+", default=POOLS)
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--seeds", type=int, nargs="+", default=[771, 772, 773])
    p.add_argument("--output", type=Path, default=ROOT / "runs/age_study")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with single_worker(args.output / "worker.lock"), keep_awake(), threadpool_limits(limits=2):
        run(args)
