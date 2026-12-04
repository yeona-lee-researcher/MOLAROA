"""Weighted evaluation on people in the held-out survey cycle."""
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def fit_calibrator(probabilities, labels, weights):
    """Fit intercept and slope of a logistic calibration on validation respondents."""
    scores = logit(np.clip(probabilities, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=200)
    model.fit(scores, labels, sample_weight=weights / weights.mean())
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def calibrate(probabilities, intercept, slope):
    return expit(intercept + slope * logit(np.clip(probabilities, 1e-6, 1 - 1e-6)))


def select_threshold(labels, probabilities, weights, target_sensitivity=0.8):
    """Choose the highest validation cutoff reaching the prespecified sensitivity."""
    _, sensitivity, cutoffs = roc_curve(labels, probabilities, sample_weight=weights,
                                        drop_intermediate=False)
    return float(cutoffs[sensitivity >= target_sensitivity][0])


def evaluate_periodontitis(y, probability, weight, threshold):
    predicted = probability >= threshold
    tp = weight[predicted & (y == 1)].sum()
    fp = weight[predicted & (y == 0)].sum()
    pos = weight[y == 1].sum()
    neg = weight[y == 0].sum()
    total = weight.sum()
    return {
        "auroc": roc_auc_score(y, probability, sample_weight=weight),
        "average_precision": average_precision_score(y, probability, sample_weight=weight),
        "brier": np.average((probability - y) ** 2, weights=weight),
        "sensitivity": tp / pos, "specificity": 1 - fp / neg,
        "ppv": tp / (tp + fp) if (tp + fp) else np.nan,
        "referral_fraction": (tp + fp) / total, "threshold": threshold,
        "prevalence": pos / total, "mean_prediction": np.average(probability, weights=weight),
    }


def decision_curve(y, probability, weight):
    """Illustrative risk thresholds; a threshold encodes a relative false-positive cost."""
    rows = []
    for cutoff in (0.05, 0.10, 0.15, 0.20):
        flagged = probability >= cutoff
        penalty = cutoff / (1 - cutoff)
        positive = (y == 1).astype(float)
        benefit = positive - (1 - positive) * penalty
        rows.append({"risk_threshold": cutoff, "net_benefit": np.average(flagged * benefit, weights=weight),
                     "refer_all": np.average(benefit, weights=weight), "refer_none": 0.0})
    return rows


def evaluate_teeth(y, expected, weight):
    errors = expected - y
    return {"rmse": np.sqrt(np.average(errors ** 2, weights=weight)),
            "mae": np.average(np.abs(errors), weights=weight),
            "mean_prediction": np.average(expected, weights=weight),
            "mean_observed": np.average(y, weights=weight)}
