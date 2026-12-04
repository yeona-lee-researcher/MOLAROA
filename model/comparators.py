"""Fit simple and stacked models on exactly the same temporal partitions as attention.

The supervised stack learns two nonnegative weights (one free parameter) from
out-of-fold predictions. The validation participants set the probability
calibration and operating threshold. Test participants enter only the final scores.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .features import ModalityEncoder, as_flat_matrix
from .metrics import (calibrate, decision_curve, evaluate_periodontitis,
                      evaluate_teeth, fit_calibrator, select_threshold)
from .train import SEED, TEST_CYCLE, temporal_partitions


class BoundedToothCount:
    """Separate the probability of zero teeth from the expected positive count."""

    def fit(self, features, teeth, weights):
        self.zero = LogisticRegression(C=0.5, max_iter=800)
        self.zero.fit(features, teeth == 0, sample_weight=weights / weights.mean())

        # In dentate people, 0 to 27 further teeth can remain after the first.
        observed = teeth > 0
        x = np.column_stack([np.ones(observed.sum()), features[observed]])
        y = (teeth[observed] - 1) / 27.0
        w = weights[observed] / weights[observed].sum()

        def objective(beta):
            linear = x @ beta
            loss = np.dot(w, np.logaddexp(0, linear) - y * linear)
            gradient = x.T @ (w * (expit(linear) - y))
            # The intercept stays unpenalized. Fixed shrinkage stabilizes small groups.
            loss += 0.005 * np.dot(beta[1:], beta[1:])
            gradient[1:] += 0.01 * beta[1:]
            return loss, gradient

        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
        if not result.success:
            raise RuntimeError(result.message)
        self.beta = result.x
        return self

    def predict(self, features):
        zero_probability = self.zero.predict_proba(features)[:, 1]
        proportion = expit(self.beta[0] + features @ self.beta[1:])
        return (1 - zero_probability) * (1 + 27 * proportion)


def two_predictions(fitting, evaluation, task, feature_set):
    encoder = ModalityEncoder(feature_set=feature_set).fit(fitting)
    x = as_flat_matrix(encoder.transform(fitting)[0]).astype(float)
    z = as_flat_matrix(encoder.transform(evaluation)[0]).astype(float)
    y = fitting[task].to_numpy()
    w = fitting.weight.to_numpy()
    if task == 'severe':
        linear = LogisticRegression(solver='saga', C=0.4, l1_ratio=0.5,
                                    max_iter=5000, tol=0.0005, random_state=SEED)
        tree = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=10,
                                               early_stopping=False, random_state=SEED)
        return np.column_stack([
            classifier.fit(x, y, sample_weight=w / w.mean()).predict_proba(z)[:, 1]
            for classifier in (linear, tree)
        ])
    count = BoundedToothCount().fit(x, y, w)
    tree = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=10,
                                         early_stopping=False, random_state=SEED)
    tree.fit(x, y, sample_weight=w / w.mean())
    return np.column_stack([count.predict(z), np.clip(tree.predict(z), 0, 28)])


def mixture_weight(y, w, candidates, task):
    """Choose the mixture on development-only predictions for held-out PSUs."""
    def loss(fraction):
        predictions = fraction * candidates[:, 0] + (1 - fraction) * candidates[:, 1]
        if task == 'severe':
            probabilities = np.clip(predictions, 1e-8, 1 - 1e-8)
            errors = -y * np.log(probabilities) - (1 - y) * np.log1p(-probabilities)
        else:
            errors = (y - predictions) ** 2
        return np.average(errors, weights=w)
    interior = minimize_scalar(loss, bounds=(0, 1), method='bounded')
    return min([0.0, float(interior.x), 1.0], key=loss)


def run(frame, output):
    output.mkdir(parents=True, exist_ok=True)
    metrics, mixing, curves = [], [], []
    for task in TEST_CYCLE:
        training, validation, test = temporal_partitions(frame, task)
        training = training.dropna(subset=[task])
        validation = validation.dropna(subset=[task])
        groups = training.groupby(['year', 'strata', 'psu']).ngroup()
        for feature_set in ('shared', 'full'):
            held_out = np.full((len(training), 2), np.nan)
            for fit, hold in GroupKFold(n_splits=5).split(training, groups=groups):
                held_out[hold] = two_predictions(training.iloc[fit], training.iloc[hold],
                                                 task, feature_set)
            if not np.isfinite(held_out).all():
                raise ValueError('Every development observation needs two OOF predictions.')
            fraction = mixture_weight(training[task].to_numpy(), training.weight, held_out, task)
            classical = 'elastic_net' if task == 'severe' else 'hurdle_count'
            mixing.append(dict(task=task, feature_set=feature_set, folds=5,
                               classical_model=classical, classical_weight=fraction,
                               boosting_weight=1 - fraction))
            evaluation = pd.concat([validation, test])
            candidates = two_predictions(training, evaluation, task, feature_set)
            stack = fraction * candidates[:, 0] + (1 - fraction) * candidates[:, 1]
            for name, scores in zip([classical, 'boosting', 'super_learner'],
                                    [candidates[:, 0], candidates[:, 1], stack]):
                val_score = scores[:len(validation)]
                test_score = scores[len(validation):]
                key = dict(task=task, feature_set=feature_set, model=name, test_n=len(test))
                if task == 'severe':
                    intercept, slope = fit_calibrator(val_score, validation[task], validation.weight)
                    val_score = calibrate(val_score, intercept, slope)
                    test_score = calibrate(test_score, intercept, slope)
                    threshold = select_threshold(validation[task], val_score, validation.weight)
                    values = evaluate_periodontitis(test[task].to_numpy(), test_score,
                                                    test.weight.to_numpy(), threshold)
                    for row in decision_curve(test[task], test_score, test.weight):
                        curves.append({**key, **row})
                else:
                    values = evaluate_teeth(test[task], test_score, test.weight)
                for metric, value in values.items():
                    metrics.append({**key, 'metric': metric, 'value': value})
    pd.DataFrame(metrics).to_csv(output / 'comparator_metrics.csv', index=False)
    pd.DataFrame(mixing).to_csv(output / 'super_learner_weights.csv', index=False)
    pd.DataFrame(curves).to_csv(output / 'comparator_net_benefit.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results/model'))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(pd.read_csv(args.data), args.output)
