"""Train two historical snapshots and evaluate each once on its next labelled release.

From the project root:
python -m model.train --data path/to/nhanes65_model.csv --output results/model
"""
import argparse
import copy
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from .attention import OralHealthModel, multitask_loss
from .features import FEATURES, ModalityEncoder, as_flat_matrix
from .metrics import (calibrate, decision_curve, evaluate_periodontitis, evaluate_teeth,
                      fit_calibrator, select_threshold)

TEST_CYCLE = {"severe": 2013, "retained": 2017}
SEED = 771


def temporal_partitions(frame, task, seed=SEED):
    """Hold out every person in the test cycle, including their other-task labels."""
    test_year = TEST_CYCLE[task]
    has_label = frame[["severe", "retained"]].notna().any(axis=1)
    development = frame.loc[(frame.year >= 2009) & (frame.year < test_year) & has_label]
    test = frame.loc[(frame.year == test_year) & frame[task].notna()]
    if development.empty or test.empty:
        raise ValueError(f"{task} needs observed development and temporal-test labels.")
    # Masked PSU codes repeat. Include survey cycle and stratum to form the group ID.
    groups = development.groupby(["year", "strata", "psu"]).ngroup()
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    fit_index, val_index = next(split.split(development, groups=groups))
    train = development.iloc[fit_index]
    validation = development.iloc[val_index]
    assert set(train.SEQN).isdisjoint(validation.SEQN)
    assert set(development.SEQN).isdisjoint(test.SEQN)
    assert groups.iloc[fit_index].isin(groups.iloc[val_index]).sum() == 0
    for subset in (train, validation):
        if subset.severe.dropna().nunique() < 2 or not subset.retained.notna().any():
            raise ValueError("A training/validation partition lacks an outcome class.")
    return train, validation, test


def tensor_inputs(frame, encoder, device):
    vectors, available = encoder.transform(frame)
    inputs = {key: torch.tensor(x, device=device) for key, x in vectors.items()}
    return inputs, torch.tensor(available, device=device)


def outcome_tensors(frame, device):
    return [torch.tensor(frame[col].to_numpy(), dtype=torch.float32, device=device)
            for col in ["periodontal_class", "retained", "weight"]]


def observed_weight(pd_class, retained, weights):
    return torch.stack([weights[pd_class.isfinite()].sum(), weights[retained.isfinite()].sum()])


def train_network(train, validation, encoder, epochs, seed, device, batch_size=128):
    torch.manual_seed(seed)
    vectors, available = tensor_inputs(train, encoder, device)
    pd_class, retained, weights = outcome_tensors(train, device)
    normalizer = observed_weight(pd_class, retained, weights)
    val_inputs, val_available = tensor_inputs(validation, encoder, device)
    val_class, val_retained, val_weights = outcome_tensors(validation, device)
    val_normalizer = observed_weight(val_class, val_retained, val_weights)
    sizes = {name: tensor.shape[1] for name, tensor in vectors.items()}
    net = OralHealthModel(sizes).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    random = torch.Generator().manual_seed(seed)
    best_loss = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        # Shuffle people, keeping each person's survey, food and exam tokens together.
        sequence = torch.randperm(len(train), generator=random)
        for batch in sequence.split(batch_size):
            indices = batch.to(device)
            selected = {name: values[indices] for name, values in vectors.items()}
            logits, counts, _ = net(selected, available[indices])
            fraction = len(batch) / len(train)
            loss = multitask_loss(logits, counts, pd_class[indices], retained[indices],
                                  weights[indices], normalizer, fraction)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            logits, counts, _ = net(val_inputs, val_available)
            val_loss = multitask_loss(logits, counts, val_class, val_retained,
                                      val_weights, val_normalizer, 1.0).item()
        if not np.isfinite(val_loss):
            raise ArithmeticError("Validation loss became nonfinite.")
        history.append({"epoch": epoch, "weighted_joint_validation_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_parameters = copy.deepcopy(net.state_dict())
            best_epoch = epoch
    net.load_state_dict(best_parameters)
    return net, sizes, history, best_epoch


def predict_network(net, frame, encoder, device):
    net.eval()
    with torch.no_grad():
        inputs, available = tensor_inputs(frame, encoder, device)
        pd_logits, log_count_prob, attention = net(inputs, available)
        pd_distribution = pd_logits.softmax(dim=1)
        pd_probability = pd_distribution[:, 2]
        distribution = log_count_prob.exp()
        expected = distribution @ torch.arange(29, dtype=distribution.dtype, device=device)
        assert torch.allclose(distribution.sum(1), torch.ones_like(expected), atol=1e-6)
        assert ((expected >= 0) & (expected <= 28)).all()
        return (pd_probability.cpu().numpy(), expected.cpu().numpy(),
                distribution.cpu().numpy(), attention.cpu().numpy(), pd_distribution.cpu().numpy())


def fit_baselines(train, validation, test, task, encoder):
    """Same columns, development respondents with the selected label, and tests."""
    labelled = train[train[task].notna()]
    x_fit = as_flat_matrix(encoder.transform(labelled)[0])
    x_val = as_flat_matrix(encoder.transform(validation)[0])
    x_test = as_flat_matrix(encoder.transform(test)[0])
    y = labelled[task].to_numpy()
    weights = labelled.weight.to_numpy()
    mean = np.average(y, weights=weights)
    results = {"constant": (np.full(len(validation), mean), np.full(len(test), mean))}
    if task == "severe":
        estimators = {"linear": LogisticRegression(max_iter=500, C=0.5),
                      "boosted": HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=10,
                         l2_regularization=4.0, early_stopping=False, random_state=SEED)}
    else:
        estimators = {"linear": Ridge(alpha=20.0),
                      "boosted": HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=10,
                         l2_regularization=4.0, early_stopping=False, random_state=SEED)}
    for name, model in estimators.items():
        model.fit(x_fit, y, sample_weight=weights / weights.mean())
        if task == "severe":
            results[name] = model.predict_proba(x_val)[:, 1], model.predict_proba(x_test)[:, 1]
        else:
            results[name] = np.clip(model.predict(x_val), 0, 28), np.clip(model.predict(x_test), 0, 28)
    return results


def replicate_weights(test, design, repetitions, seed):
    """Rao–Wu rescaling within masked strata, conditional on a frozen fitted model.

    Include all age-eligible examined PSUs in the release, even when a PSU gives
    zero observations for the particular endpoint. Singleton strata stay fixed.
    """
    rng = np.random.default_rng(seed)
    pairs = design[["strata", "psu"]].drop_duplicates().reset_index(drop=True)
    pair_index = pd.MultiIndex.from_frame(pairs)
    person_to_pair = pair_index.get_indexer(pd.MultiIndex.from_frame(test[["strata", "psu"]]))
    assert (person_to_pair >= 0).all()
    groups = list(pairs.groupby("strata").indices.values())
    for _ in range(repetitions):
        factor = np.ones(len(pairs))
        for group in groups:
            count = len(group)
            if count > 1:
                draws = rng.choice(count, size=count - 1, replace=True)
                factor[group] = np.bincount(draws, minlength=count) * count / (count - 1)
        yield test.weight.to_numpy() * factor[person_to_pair]


def confidence_intervals(task, y, predictions, threshold, replicates):
    samples = []
    for weight in replicates:
        keep = weight > 0
        if not keep.any() or (task == "severe" and len(np.unique(y[keep])) < 2):
            continue
        if task == "severe":
            row = evaluate_periodontitis(y[keep], predictions[keep], weight[keep], threshold)
        else:
            row = evaluate_teeth(y[keep], predictions[keep], weight[keep])
        samples.append(row)
    if not samples:
        return {}
    return pd.DataFrame(samples).quantile([0.025, 0.975]).to_dict()


def validate_frame(frame):
    required = {"SEQN", "year", "weight", "strata", "psu", "severe", "retained", "periodontal_class"}
    required.update(col for cols in FEATURES.values() for col in cols)
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Required columns missing: {sorted(missing)}")
    if frame.SEQN.isna().any() or not frame.SEQN.is_unique:
        raise ValueError("Expect one row per person with a unique SEQN.")
    if not np.isfinite(frame.weight).all() or not frame.weight.gt(0).all():
        raise ValueError("The examined cohort must have finite positive MEC weights.")
    if frame[["strata", "psu"]].isna().any().any() or not frame.age.ge(65).all():
        raise ValueError("Check the design columns and age ≥65 restriction.")
    if not frame.periodontal_class.dropna().isin([0, 1, 2]).all():
        raise ValueError("The clinical periodontal classification must be 0, 1 or 2.")
    if not frame.severe.notna().equals(frame.periodontal_class.notna()):
        raise ValueError("The binary and three-class periodontal observation masks differ.")
    if not (frame.periodontal_class.dropna().eq(2) == frame.severe.dropna().eq(1)).all():
        raise ValueError("The severe label must identify the third clinical category.")
    if not frame.severe.dropna().isin([0, 1]).all() or not frame.retained.dropna().isin(range(29)).all():
        raise ValueError("Invalid severe (0/1) or retained (0–28) label.")


def run_experiment(data, output, epochs=16, repetitions=200, device="auto",
                   feature_set="full", private_predictions=None):
    if epochs < 1 or repetitions < 0:
        raise ValueError("Epochs must be positive; bootstrap repetitions must be nonnegative.")
    destination = Path(output)
    destination.mkdir(exist_ok=True, parents=True)
    frame = pd.read_csv(data)
    validate_frame(frame)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    metrics, cohort, losses, utility, groups, attention_map = [], [], [], [], [], []
    calibration = []
    predictions_to_save = []
    for task in TEST_CYCLE:
        train, validation, test = temporal_partitions(frame, task)
        encoder = ModalityEncoder(feature_set).fit(train)
        net, sizes, history, best_epoch = train_network(train, validation, encoder, epochs, SEED, device)
        for row in history:
            losses.append({"task": task, **row, "selected": row["epoch"] == best_epoch})
        for split, sub in (("train", train), ("validation", validation), ("test", test)):
            cohort.append({"task": task, "split": split, "years": ",".join(map(str, sorted(sub.year.unique()))),
                           "people": len(sub), "pd_observed": sub.severe.count(), "pd_events": int(sub.severe.sum()),
                           "teeth_observed": sub.retained.count()})
        checkpoint = {"state_dict": net.state_dict(), "sizes": sizes, "center": encoder.center,
                      "scale": encoder.scale, "features": FEATURES, "feature_set": feature_set, "epoch": best_epoch}
        val = validation[validation[task].notna()]
        val_pred = predict_network(net, val, encoder, device)
        test_pred = predict_network(net, test, encoder, device)
        predictions = fit_baselines(train, val, test, task, encoder)
        head = 0 if task == "severe" else 1
        predictions["attention"] = val_pred[head], test_pred[head]
        y, weight = test[task].to_numpy(), test.weight.to_numpy()
        design = frame[frame.year == TEST_CYCLE[task]]
        replicates = list(replicate_weights(test, design, repetitions, SEED + 1))
        for method, (val_score, test_score) in predictions.items():
            threshold = None
            if task == "severe":
                v_y, v_weight = val.severe.to_numpy(), val.weight.to_numpy()
                # All methods use the same validation-calibration and referral procedure.
                intercept, slope = fit_calibrator(val_score, v_y, v_weight)
                val_score = calibrate(val_score, intercept, slope)
                test_score = calibrate(test_score, intercept, slope)
                threshold = select_threshold(v_y, val_score, v_weight)
                calibration.append({"model": method, "intercept": intercept, "slope": slope,
                                    "threshold": threshold, "target_validation_sensitivity": 0.80})
                if method == "attention":
                    checkpoint["calibration"] = {"intercept": intercept, "slope": slope, "threshold": threshold}
                result = evaluate_periodontitis(y, test_score, weight, threshold)
                if method == "attention":
                    pd_probabilities = test_pred[4]
                    category = test.periodontal_class.to_numpy(dtype=int)
                    observed_prob = pd_probabilities[np.arange(len(test)), category]
                    result["three_class_log_loss_raw"] = np.average(-np.log(np.clip(observed_prob, 1e-12, 1)), weights=weight)
                    result["three_class_accuracy_raw"] = np.average(pd_probabilities.argmax(1) == category, weights=weight)
                for row in decision_curve(y, test_score, weight):
                    utility.append({"model": method, **row})
            else:
                result = evaluate_teeth(y, test_score, weight)
                if method == "attention":
                    distribution = test_pred[2]
                    p_true = distribution[np.arange(len(y)), y.astype(int)]
                    result["categorical_log_loss"] = np.average(-np.log(np.clip(p_true, 1e-12, 1)), weights=weight)
                    result["edentulous_brier"] = np.average((distribution[:, 0] - (y == 0)) ** 2, weights=weight)
            if private_predictions:
                for split_name, subset, score in (("validation", val, val_score), ("test", test, test_score)):
                    predicted = subset[["SEQN", "year", "strata", "psu", "weight"]].copy()
                    predicted["y"] = subset[task]
                    predicted["prediction"] = score
                    predicted["threshold"] = threshold
                    predicted["split"] = split_name
                    predicted["task"] = task
                    predicted["model"] = method
                    predicted["feature_set"] = feature_set
                    predictions_to_save.append(predicted)
            bounds = confidence_intervals(task, y, test_score, threshold, replicates)
            for metric, value in result.items():
                interval = bounds.get(metric, {}) if metric != "threshold" else {}
                metrics.append({"task": task, "model": method, "metric": metric, "value": value,
                                "lo": interval.get(0.025, np.nan), "hi": interval.get(0.975, np.nan)})
            for field in ("female", "race"):
                for level in test[field].dropna().unique():
                    keep = test[field].eq(level).to_numpy()
                    if keep.sum() < 20 or (task == "severe" and np.unique(y[keep]).size < 2):
                        continue
                    if task == "severe":
                        sub = evaluate_periodontitis(y[keep], test_score[keep], weight[keep], threshold)
                    else:
                        sub = evaluate_teeth(y[keep], test_score[keep], weight[keep])
                    groups.append({"task": task, "model": method, "field": field, "level": level,
                                   "n": int(keep.sum()), **sub})
        torch.save(checkpoint, destination / (task + "_checkpoint.pt"))
        # Descriptive attention allocated by the patient query in the last block.
        attention = np.average(test_pred[3][:, :, 0, :], axis=0, weights=weight)
        for head_index in range(attention.shape[0]):
            for column, source in enumerate(["patient", *FEATURES]):
                attention_map.append({"task": task, "head": head_index + 1, "key": source,
                                      "mean_attention": attention[head_index, column]})
    tables = {"metrics": metrics, "partitions": cohort, "training": losses, "decision_curve": utility,
              "subgroups": groups, "attention_weights": attention_map, "calibration": calibration}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(destination / (name + ".csv"), index=False)
    settings = {"device": device, "feature_set": feature_set, "torch": str(torch.__version__), "sklearn": sklearn.__version__,
                "python": platform.python_version(), "epochs": epochs, "seed": SEED,
                "replicates": repetitions, "heads": 4, "width": 32, "layers": 2,
                "data_rows": len(frame), "cuda_available": torch.cuda.is_available()}
    (destination / "run.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    scores = pd.DataFrame(metrics)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for axis, metric, label in zip(axes, ["average_precision", "mae"],
                                   ["Severe periodontitis · average precision", "Retained teeth · mean absolute error"]):
        rows = scores[scores.metric == metric]
        axis.barh(rows.model, rows.value, color=["#b3b9b9", "#67939b", "#4d8181", "#204b51"])
        for i, row in enumerate(rows.itertuples()):
            if np.isfinite(row.lo) and np.isfinite(row.hi):
                axis.plot([row.lo, row.hi], [i, i], color="black", linewidth=1.1)
        axis.set(title=label, xlabel="AP (higher is better)" if metric == "average_precision" else "Teeth (lower is better)")
        axis.invert_yaxis()
    fig.savefig(destination / "temporal_performance.png", dpi=160)
    plt.close(fig)
    if private_predictions:
        pd.concat(predictions_to_save, ignore_index=True).to_csv(private_predictions, index=False)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/model"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--feature-set", choices=["full", "shared"], default="full")
    parser.add_argument("--private-predictions", type=Path, help="Optional secure local path for participant-level predictions.")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        scores = run_experiment(args.data, args.output, args.epochs, args.replicates, args.device,
                                args.feature_set, args.private_predictions)
    print(scores[scores.metric.isin(["auroc", "average_precision", "ppv", "mae", "rmse"])].to_string(index=False))
