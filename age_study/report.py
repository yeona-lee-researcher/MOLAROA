"""Summarize seed medians and pair each candidate with the same people's TabM predictions."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from age_study.run import LINEAR, population, source
from gpu.neural.report import weighted_auc
from gpu.research import write
from model.train import replicate_weights


def summarize(folders, output):
    output.mkdir(parents=True, exist_ok=True)
    tables = []
    locations = {}
    for folder in folders:
        scores = pd.read_csv(folder / "all_scores.csv")
        tables.append(scores)
        for row in scores.itertuples():
            key = (row.track, row.trained, row.model, row.seed)
            locations[key] = folder / row.track / row.trained / row.model / str(row.seed)
    all_scores = pd.concat(tables, ignore_index=True)
    keys = ["track", "trained", "assessed", "model"]
    if all_scores.duplicated(keys + ["seed"]).any():
        raise ValueError("Duplicated run. Supply each evaluation once.")
    write(output / "scores_by_seed.csv", all_scores.to_csv(index=False))
    groups = all_scores.groupby(keys)
    medians = groups.median(numeric_only=True).drop(columns="seed")
    medians["n_seeds"] = groups.seed.nunique()
    write(output / "medians.csv", medians.reset_index().to_csv(index=False))

    @lru_cache(maxsize=256)
    def read_predictions(track, trained, model, seed):
        folder = locations[(track, trained, model, seed)]
        files = sorted(folder.glob("fold-*/predictions.csv"))
        data = pd.concat([pd.read_csv(file, usecols=["SEQN", "prediction"]) for file in files])
        return data.set_index("SEQN", verify_integrity=True).prediction

    effects = []
    for (track, assessed), comparisons in all_scores.groupby(["track", "assessed"]):
        frame, _ = source(track)
        frame["strata"] = frame.year.astype(str) + "/" + frame.strata.astype(str)
        frame["weight"] = frame.w
        target = population(frame, assessed)
        y = target.y.to_numpy()
        w = np.stack([target.w, *replicate_weights(target, frame, 200, 771)])
        if track != "teeth":
            w = w[(w @ y > 0) & (w @ (1 - y) > 0)]

        def compare(trained, model, ref_trained, ref_model):
            left = set(comparisons.loc[(comparisons.trained == trained) & (comparisons.model == model), "seed"])
            right = set(comparisons.loc[(comparisons.trained == ref_trained) & (comparisons.model == ref_model), "seed"])
            if not left or not right:
                return
            matched = sorted((right if model in LINEAR else left) if ref_model in LINEAR or model in LINEAR
                             else left & right)
            if not matched:
                return
            def metric(pool, method):
                seeds = [771] if method in LINEAR else matched
                pred = np.mean([read_predictions(track, pool, method, s).loc[target.SEQN].to_numpy()
                                for s in seeds], axis=0)
                if track == "teeth":
                    return (w @ np.abs(y - pred)) / w.sum(axis=1)
                return weighted_auc(y, pred, w)
            difference = metric(trained, model) - metric(ref_trained, ref_model)
            lo, hi = np.quantile(difference[1:], [.025, .975])
            effects.append(dict(track=track, assessed=assessed, trained=trained, model=model,
                                ref_trained=ref_trained, ref_model=ref_model, n=len(y),
                                metric="mae" if track == "teeth" else "auroc", seeds=" ".join(map(str,matched)),
                                difference=difference[0], low=lo, high=hi))
        for trained, model in comparisons[["trained", "model"]].drop_duplicates().itertuples(index=False):
            if model != "mini":
                compare(trained, model, trained, "mini")
            if trained != "all":
                compare(trained, model, "all", model)
    write(output / "paired_effects.csv", pd.DataFrame(effects).to_csv(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.folders, args.output)
