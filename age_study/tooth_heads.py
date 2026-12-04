"""Exploratory head swap using paired out-of-fold tooth predictions; no fitted blending weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from age_study.run import POOLS, population, source
from gpu.research import write
from model.train import replicate_weights


def read_member(folders, trained, model, seed):
    pattern = f"teeth/{trained}/{model}/{seed}"
    matches = [root / pattern for root in folders if (root / pattern / "scores.csv").is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one finished model for {pattern}.")
    parts = [pd.read_csv(p) for p in sorted(matches[0].glob("fold-*/predictions.csv"))]
    return pd.concat(parts).set_index("SEQN", verify_integrity=True)


def compare(folders, output):
    frame, _ = source("teeth")
    frame["strata"] = frame.year.astype(str) + "/" + frame.strata.astype(str)
    frame["weight"] = frame.w
    scores = []
    for trained in POOLS:
        for assessed in (POOLS if trained == "all" else [trained]):
            target = population(frame, assessed)
            counts = {"catboost": [], "resnet": [], "combined": []}
            zeros = {model: [] for model in counts}
            y = target.y.to_numpy()
            for seed in (771, 772, 773):
                cat = read_member(folders, trained, "catboost", seed).loc[target.SEQN]
                net = read_member(folders, trained, "resnet", seed).loc[target.SEQN]
                if not np.all((net.p_zero >= 0) & (net.p_zero < 1)):
                    raise ValueError("A conditional tooth count could not be recovered.")
                positive_count = net.prediction / (1 - net.p_zero)
                if not positive_count.between(.999, 28.001).all():
                    raise ValueError("Conditional mean is outside the supported 1–28 teeth.")
                counts["catboost"].append(cat.prediction)
                counts["resnet"].append(net.prediction)
                counts["combined"].append((1 - cat.p_zero) * positive_count)
                zeros["catboost"].append(cat.p_zero)
                zeros["resnet"].append(net.p_zero)
                zeros["combined"].append(cat.p_zero)
            weights = np.stack([target.w, *replicate_weights(target, frame, 200, 771)])
            means = {}
            for model, predictions in counts.items():
                # Compare the mean of the three seeded predictions for each individual.
                pred = np.mean(predictions, axis=0)
                means[model] = (weights @ np.abs(y - pred)) / weights.sum(axis=1)
            for ref in ("catboost", "resnet"):
                delta = means["combined"] - means[ref]
                lo, hi = np.quantile(delta[1:], [.025, .975])
                scores.append(dict(trained=trained, assessed=assessed, reference=ref, n=len(y),
                                   combined_mae=means["combined"][0], reference_mae=means[ref][0],
                                   delta_mae=delta[0], low=lo, high=hi,
                                   combined_zero_brier=np.average((np.mean(zeros["combined"],axis=0)-(y==0))**2,weights=target.w),
                                   reference_zero_brier=np.average((np.mean(zeros[ref],axis=0)-(y==0))**2,weights=target.w)))
    write(output / "tooth_head_swap.csv", pd.DataFrame(scores).to_csv(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.folders, args.output)
