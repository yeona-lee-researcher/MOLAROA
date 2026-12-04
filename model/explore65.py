"""Compare fixed tree and neural candidates. Keep every run in its own dated directory."""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from . import tabm_candidates as candidate
from .metrics import (calibrate, decision_curve, evaluate_periodontitis, evaluate_teeth,
                      fit_calibrator, select_threshold)
from .train import SEED, replicate_weights, temporal_partitions, validate_frame

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("catboost", "tabm_mini", "blend_50_50")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class Progress:
    def __init__(self, directory, device):
        self.directory = directory
        self.device = device
        self.started = time.monotonic()

    def write(self, phase, **details):
        record = dict(utc=datetime.now(timezone.utc).isoformat(), phase=phase, device=self.device,
                      elapsed_seconds=round(time.monotonic()-self.started, 1), **details)
        save_json(self.directory / "progress.json", record)
        with (self.directory / "steps.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        # Only aggregate status is written; these files can be brought back to the chat.
        print(phase, details, flush=True)


def load_people(cohort, extra):
    people = pd.read_csv(cohort)
    validate_frame(people)
    fields = pd.read_csv(extra)
    keys = ["SEQN", "year"]
    if set(fields.columns) != set(keys + candidate.EXTRA):
        raise ValueError("Questionnaire table has unexpected columns.")
    merged = people.merge(fields, on=keys, validate="one_to_one", how="outer", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("The questionnaire and model tables have different participants.")
    return merged.drop(columns="_merge").set_index(keys).loc[pd.MultiIndex.from_frame(people[keys])].reset_index()


def train_and_score(train, target, task, columns, device, seed, tracker, tag, checkpoint=None):
    rules = candidate.prepare(train, columns)
    def epoch_log(epoch, loss):
        tracker.write("train TabM", task=task, fit=tag, epoch=epoch, weighted_loss=loss)
    net = candidate.train_network(train, rules, task, device, seed, epoch_log)
    tracker.write("train CatBoost", task=task, fit=tag, tree_device="CPU")
    trees = candidate.train_trees(train, columns, task, seed)
    tab = candidate.network_prediction(net, target, rules, task, device)
    cat = candidate.tree_prediction(trees, target, columns)
    if checkpoint is not None:
        checkpoint.mkdir(parents=True)
        save_json(checkpoint / "encoder.json", rules)
        torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()}, checkpoint / "weights.pt")
        restored = candidate.build_network(rules, task, device)
        restored.load_state_dict(torch.load(checkpoint / "weights.pt", map_location=device, weights_only=True))
        compare = target.iloc[:32]
        np.testing.assert_allclose(candidate.network_prediction(restored.eval(), compare, rules, task, device),
                                   tab[:len(compare)], rtol=2e-5, atol=2e-5)
        loaded = []
        for i, tree in enumerate(trees):
            file = checkpoint / f"tree-{i}.cbm"
            tree.save_model(str(file))
            fresh = CatBoostRegressor() if i else CatBoostClassifier()
            fresh.load_model(str(file))
            loaded.append(fresh)
        np.testing.assert_allclose(candidate.tree_prediction(loaded, compare, columns), cat[:len(compare)])
    return dict(catboost=cat, tabm_mini=tab, blend_50_50=(cat + tab) / 2)


def metrics(task, y, outputs, weight, threshold):
    if task == "severe":
        return evaluate_periodontitis(y, outputs[:, 0], weight, threshold)
    results = evaluate_teeth(y, outputs[:, 0], weight)
    results["edentulous_brier"] = np.average((outputs[:, 1] - (y == 0))**2, weights=weight)
    return results


def compact_metrics(task, y, p, w):
    if task == "severe":
        return [roc_auc_score(y, p, sample_weight=w), average_precision_score(y, p, sample_weight=w)]
    return [np.average(abs(y-p), weights=w), np.sqrt(np.average((y-p)**2, weights=w))]


def study(frame, directory, device, seed, tracker):
    oof_rows, scores, intervals, curves = [], [], [], []
    for task in ["severe", "retained"]:
        train, calibration, historical = temporal_partitions(frame, task, seed=SEED)
        train = train.loc[train[task].notna()].copy()
        calibration = calibration.loc[calibration[task].notna()].copy()
        group = train.groupby(["year", "strata", "psu"]).ngroup()
        folds = list(GroupKFold(n_splits=3).split(train, groups=group))
        test_scores = {}
        for view, cols in [("core", candidate.CORE), ("enriched", candidate.CORE + candidate.EXTRA)]:
            # Group folds never share a PSU, and neither validation nor the historical cohort fits any model.
            oof = {name: np.full(len(train), np.nan) for name in NAMES}
            for fold, (fit, assess) in enumerate(folds):
                prediction = train_and_score(train.iloc[fit], train.iloc[assess], task, cols, device,
                                             seed + fold, tracker, f"{view}/fold-{fold+1}")
                for name, data in prediction.items():
                    oof[name][assess] = data[:, 0]
            for name, values in oof.items():
                raw = compact_metrics(task, train[task].to_numpy(), values, train.weight.to_numpy())
                labels = ("auroc", "average_precision") if task == "severe" else ("mae", "rmse")
                oof_rows.append(dict(task=task, inputs=view, model=name, n=len(train), **dict(zip(labels, raw))))
            checkpoint = directory / "models" / task / view
            combined = pd.concat([calibration, historical], ignore_index=True)
            prediction = train_and_score(train, combined, task, cols, device, seed, tracker,
                                         f"{view}/final", checkpoint)
            tuning = {}
            for name, data in prediction.items():
                val, test = np.split(data.copy().astype("float64"), [len(calibration)])
                threshold = None
                if task == "severe":
                    a, b = fit_calibrator(val[:, 0], calibration.severe, calibration.weight)
                    val[:, 0] = calibrate(val[:, 0], a, b)
                    test[:, 0] = calibrate(test[:, 0], a, b)
                    threshold = select_threshold(calibration.severe, val[:, 0], calibration.weight)
                    tuning[name] = dict(intercept=a, slope=b, threshold=float(threshold))
                    for row in decision_curve(historical.severe, test[:, 0], historical.weight):
                        curves.append(dict(inputs=view, model=name, **row))
                values = metrics(task, historical[task].to_numpy(), test, historical.weight.to_numpy(), threshold)
                scores.append(dict(task=task, inputs=view, model=name, historical_n=len(historical),
                                   train_n=len(train), calibration_n=len(calibration), **values))
                test_scores[view, name] = test[:, 0]
            save_json(checkpoint / "operating_point.json", tuning)
        labels = ("auroc", "average_precision") if task == "severe" else ("mae", "rmse")
        samples = {k: [] for k in test_scores}
        weights = replicate_weights(historical, frame[frame.year==historical.year.iloc[0]], 400, seed)
        y = historical[task].to_numpy()
        for w in weights:
            keep = w > 0
            if task == "severe" and np.unique(y[keep]).size < 2:
                continue
            for key, prediction in test_scores.items():
                samples[key].append(compact_metrics(task, y[keep], prediction[keep], w[keep]))
        for (view, name), values in samples.items():
            draws = np.asarray(values)
            for kind, sample in [("level", draws), ("minus_same_model_core", draws-np.asarray(samples["core",name]))]:
                low, high = np.quantile(sample, [0.025, 0.975], axis=0)
                for i, metric in enumerate(labels):
                    intervals.append(dict(task=task, inputs=view, model=name, quantity=kind,
                                          metric=metric, low=low[i], high=high[i], draws=len(draws)))
        tracker.write("historical comparison complete", task=task, n=len(historical))
        pd.DataFrame(oof_rows).to_csv(directory / "development_oof.csv", index=False)
        pd.DataFrame(scores).to_csv(directory / "metrics.csv", index=False)
        pd.DataFrame(intervals).to_csv(directory / "uncertainty.csv", index=False)
        pd.DataFrame(curves).to_csv(directory / "decision_curve.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=ROOT/"data/nhanes65_model.csv")
    parser.add_argument("--extra", type=Path, default=ROOT/"data/screening65.csv")
    parser.add_argument("--output-root", type=Path, default=ROOT/"runs")
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = args.output_root / f"{stamp}_{args.device}_{uuid4().hex[:6]}"
    directory.mkdir(parents=True, exist_ok=False)
    tracker = Progress(directory, args.device)
    print("Run directory:", directory, flush=True)
    try:
        tracker.write("starting")
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this interpreter. Run 07_SETUP_GPU.cmd and check its output.")
        torch.set_num_threads(2)
        gpu_name = torch.cuda.get_device_name() if args.device == "cuda" else None
        code = [Path(__file__), Path(candidate.__file__), Path(__file__).with_name("train.py"),
                Path(__file__).with_name("metrics.py"), Path(__file__).with_name("features.py")]
        meta = dict(seed=args.seed, split_seed=SEED, python=platform.python_version(), device=args.device,
                    gpu=gpu_name, cuda=torch.version.cuda,
                    versions={p:version(p) for p in ["torch","tabm","rtdl-num-embeddings","catboost","scikit-learn","numpy","pandas"]},
                    code_sha256={p.name:digest(p) for p in code}, inputs={p.name:digest(p) for p in [args.cohort,args.extra]},
                    historical_reuse=True, epoch_count=10, ensemble_members=8)
        save_json(directory / "run.json", meta)
        people = load_people(args.cohort, args.extra)
        with threadpool_limits(limits=2):
            study(people, directory, args.device, args.seed, tracker)
        tracker.write("complete")
    except BaseException as error:
        tracker.write("stopped", error_type=type(error).__name__, message=str(error))
        raise


if __name__ == "__main__":
    main()
