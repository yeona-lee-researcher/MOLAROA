"""Inspect frozen checkpoints. Never refit a prediction model on held-out outcomes.

Run after fitting full and shared snapshots:
python -m model.audit --data path/to/nhanes65_model.csv --results results/model
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .attention import OralHealthModel
from .features import ModalityEncoder
from .metrics import calibrate, fit_calibrator
from .train import TEST_CYCLE, predict_network, replicate_weights, temporal_partitions


def retrieve_checkpoint(directory, task):
    checkpoint = torch.load(directory / (task + "_checkpoint.pt"), map_location="cpu", weights_only=True)
    model = OralHealthModel(checkpoint["sizes"])
    model.load_state_dict(checkpoint["state_dict"])
    encoder = ModalityEncoder(checkpoint["feature_set"])
    encoder.center = checkpoint["center"]
    encoder.scale = checkpoint["scale"]
    return model.eval(), encoder, checkpoint


def reliability(observed, probability, weight, task, score, feature_set):
    """Equal-frequency groups. Each point reports survey-weighted observed and predicted risks."""
    bins = pd.qcut(pd.Series(probability), 8, labels=False, duplicates="drop")
    rows = []
    for group in bins.dropna().unique():
        mask = bins.eq(group).to_numpy()
        rows.append({"task": task, "risk": score, "feature_set": feature_set,
                     "risk_group": int(group + 1), "n": int(mask.sum()),
                     "observed": np.average(observed[mask], weights=weight[mask]),
                     "predicted": np.average(probability[mask], weights=weight[mask])})
    return rows


def compare_features(test, task, predictions, design, repetitions=200):
    """Paired full − shared differences on the identical respondents with the same replicate weights."""
    y = test[task].to_numpy()
    rows = []
    def difference(weights):
        keep = weights > 0
        if not keep.any() or (task == "severe" and np.unique(y[keep]).size < 2):
            return {}
        values = {}
        for method, score in predictions.items():
            if task == "severe":
                values[method] = {"auroc": roc_auc_score(y[keep], score[keep], sample_weight=weights[keep]),
                                  "average_precision": average_precision_score(y[keep], score[keep], sample_weight=weights[keep])}
            else:
                values[method] = {"mae": np.average(np.abs(score[keep] - y[keep]), weights=weights[keep])}
        return {name: values["full"][name] - values["shared"][name] for name in values["full"]}
    observed = difference(test.weight.to_numpy())
    samples = pd.DataFrame([difference(weight) for weight in replicate_weights(test, design, repetitions, 772)])
    for metric, delta in observed.items():
        rows.append({"task": task, "difference": "full_minus_shared", "metric": metric,
                     "value": delta, "lo": samples[metric].quantile(0.025), "hi": samples[metric].quantile(0.975)})
    return rows


def audit(data, results):
    frame = pd.read_csv(data)
    risk_points, band_errors, differences, diagnostics, probability_models = [], [], [], [], []
    for task, year in TEST_CYCLE.items():
        _, validation, test = temporal_partitions(frame, task)
        labels = test[task].to_numpy()
        weights = test.weight.to_numpy()
        predictions = {}
        for feature_set in ("full", "shared"):
            directory = results if feature_set == "full" else results / "shared"
            model, encoder, checkpoint = retrieve_checkpoint(directory, task)
            pd_risk, count, count_probs, _, pd_probs = predict_network(model, test, encoder, "cpu")
            if task == "severe":
                parameters = checkpoint["calibration"]
                risk = calibrate(pd_risk, parameters["intercept"], parameters["slope"])
                predictions[feature_set] = risk
                # Given a non-severe outcome, calibrate the chance of moderate disease only on validation data.
                val_nonsevere = validation[validation.periodontal_class.isin([0, 1])]
                val_pd = predict_network(model, val_nonsevere, encoder, "cpu")[4]
                val_moderate = val_pd[:, 1] / val_pd[:, :2].sum(1)
                intercept, slope = fit_calibrator(val_moderate, val_nonsevere.periodontal_class.to_numpy(),
                                                  val_nonsevere.weight.to_numpy())
                probability_models.append({"feature_set": feature_set, "conditional": "moderate_given_not_severe",
                                           "validation_intercept": intercept, "validation_slope": slope})
                mod = calibrate(pd_probs[:, 1] / pd_probs[:, :2].sum(1), intercept, slope)
                calibrated_classes = np.column_stack([(1 - risk) * (1 - mod), (1 - risk) * mod, risk])
                assert np.allclose(calibrated_classes.sum(1), 1)
                actual = test.periodontal_class.to_numpy(dtype=int)
                true_probability = calibrated_classes[np.arange(len(test)), actual]
                diagnostics.append({"task": task, "feature_set": feature_set, "metric": "calibrated_three_class_log_loss",
                                    "value": np.average(-np.log(np.clip(true_probability, 1e-12, 1)), weights=weights)})
                empirical = np.average(labels, weights=weights)
                brier = np.average((risk - labels) ** 2, weights=weights)
                diagnostics.append({"task": task, "feature_set": feature_set, "metric": "brier_skill_vs_test_prevalence",
                                    "value": 1 - brier / (empirical * (1 - empirical))})
                observed, name = labels, "severe"
            else:
                predictions[feature_set] = count
                risk, observed, name = count_probs[:, 0], labels == 0, "zero_teeth"
                for low, high in ((0, 0), (1, 8), (9, 19), (20, 28)):
                    use = (labels >= low) & (labels <= high)
                    error = count[use] - labels[use]
                    band_errors.append({"feature_set": feature_set, "retained_min": low, "retained_max": high,
                                        "n": int(use.sum()), "mae": np.average(np.abs(error), weights=weights[use]),
                                        "mean_error": np.average(error, weights=weights[use])})
            risk_points.extend(reliability(observed, risk, weights, task, name, feature_set))
            # These two coefficients describe held-out calibration; predictions above remain frozen.
            intercept, slope = fit_calibrator(risk, observed, weights)
            for metric, value in (("heldout_calibration_intercept", intercept), ("heldout_calibration_slope", slope)):
                diagnostics.append({"task": task, "feature_set": feature_set, "metric": name + "_" + metric, "value": value})
        differences.extend(compare_features(test, task, predictions, frame[frame.year == year]))
    tables = {"calibration_points": risk_points, "tooth_errors_by_band": band_errors,
              "paired_feature_differences": differences, "diagnostics": diagnostics,
              "three_class_calibrators": probability_models}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(results / (name + ".csv"), index=False)
    points = pd.DataFrame(risk_points)
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.7), layout="constrained")
    for axis, measure, title in zip(axes, ("severe", "zero_teeth"), ("Severe periodontitis", "Zero retained teeth")):
        subset = points[points.risk.eq(measure)]
        limit = max(subset.observed.max(), subset.predicted.max()) * 1.06
        axis.plot([0, limit], [0, limit], linestyle=":", color="gray", label="Perfect calibration")
        for feature_set, data_group in subset.groupby("feature_set"):
            ordered = data_group.sort_values("predicted")
            axis.plot(ordered.predicted, ordered.observed, "o-", label=feature_set)
        axis.set(title=title, xlabel="Mean predicted probability", ylabel="Weighted observed proportion",
                 xlim=(0, limit), ylim=(0, limit))
        axis.legend(fontsize=8)
    fig.savefig(results / "reliability.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/model"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit(args.data, args.results)
