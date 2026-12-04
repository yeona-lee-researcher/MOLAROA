"""Rebuild the manuscript's tooth-count analysis from an eligible study CSV.

The original tooth-model program was not supplied. This executable therefore records
the chosen predictors, seeds, folds and tree settings alongside the measured results.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

# First categories are the clinical reference groups. All other levels come from training.
REFERENCES = {
    "sex": "Female", "race": "White", "education": "> High School",
    "poverty_level": ">= 400% FPL", "marital_status": "Living with Partner",
    "insurance_type": "Private", "Food_Security_4lvl": "full food security",
    "smoking_status": "Never", "imputed_drinking_status": "Never Drinker",
    "depression_status": "Minimal",
}
NUMERIC = ["severe", "age", "HEI_MC2D", "diabetes", "arthritis"]
DESIGN = ["WTMEC6YR", "SDMVSTRA", "SDMVPSU"]


def eligible_rows(data):
    """Keep subjects with more than ten teeth and observed modeled variables."""
    people = data.loc[data.tooth_count > 10].copy()
    observed = people.imputed_PD_severity.notna()
    people["severe"] = people.imputed_PD_severity.eq("Severe").where(observed)
    required = ["missing_teeth", *DESIGN, *NUMERIC, *REFERENCES]
    people = people.dropna(subset=required)
    people = people.loc[people.WTMEC6YR > 0].reset_index(drop=True)
    if not people.missing_teeth.between(0, 28).all():
        raise ValueError("Unexpected tooth-count range.")
    if people.SEQN.duplicated().any():
        raise ValueError("One participant has more than one row.")
    return people


def make_design(train, test):
    """Fit category mapping using training rows; preserve the intercept for NB."""
    categories = []
    for column, reference in REFERENCES.items():
        levels = set(train[column].unique())
        if reference not in levels:
            raise ValueError(f"Expected reference category missing for {column}.")
        categories.append([reference] + sorted(levels - {reference}))
    encoder = OneHotEncoder(categories=categories, drop="first", sparse_output=False)
    encoder.fit(train[list(REFERENCES)])

    # Scaling improves numerical conditioning. Convert slopes back to natural units later.
    means = train[NUMERIC].astype(float).mean().values
    scales = train[NUMERIC].astype(float).std(ddof=0).values
    scales[scales == 0] = 1
    def encode(rows):
        continuous = (rows[NUMERIC].to_numpy(dtype=float) - means) / scales
        categories = encoder.transform(rows[list(REFERENCES)])
        return np.column_stack([np.ones(len(rows)), continuous, categories])
    names = ["Intercept", *NUMERIC, *encoder.get_feature_names_out(list(REFERENCES))]
    return encode(train), encode(test), names, means, scales


def nb_fit(x, y, w, initial=None):
    """Fit an NB2 log-mean, Var(Y|X) = mu + mu**2/k, via weighted likelihood."""
    w = w / w.sum()
    log_factorial = gammaln(y + 1)
    def objective(parameters):
        beta = parameters[:-1]
        k = np.exp(parameters[-1])
        log_mu = x @ beta
        mu = np.exp(log_mu)
        log_sum = np.log(k + mu)
        likelihood = (gammaln(y+k) - gammaln(k) - log_factorial
                      + k*(np.log(k)-log_sum) + y*(log_mu-log_sum))
        # Score equations for beta and log(k). Each person contributes their survey weight.
        score_beta = x.T @ (w * (y - mu) * k / (k + mu))
        score_k = digamma(y+k) - digamma(k) + np.log(k) - log_sum + 1 - (k+y)/(k+mu)
        return -w @ likelihood, -np.r_[score_beta, k * (w @ score_k)]
    if initial is None:
        initial = np.zeros(x.shape[1]+1)
        initial[0] = np.log(w @ y)
    result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                      bounds=[(None, None)] * x.shape[1] + [(-8, 12)],
                      options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 700})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, -result.fun


def natural_slopes(parameters, means, scales):
    """Report IRRs per year, HEI point, or one indicator change."""
    beta = parameters[:-1].copy()
    count = len(NUMERIC)
    beta[1:count+1] /= scales
    beta[0] -= means @ beta[1:count+1]
    return beta


def weight_errors(observed, predicted, weights):
    residual = observed - predicted
    return np.sqrt(np.average(residual**2, weights=weights)), np.average(abs(residual), weights=weights)


def cluster_multipliers(people, rng):
    """Draw PSUs with replacement within each stratum; repeat all members of a PSU."""
    multiplicity = np.zeros(len(people))
    for _, group in people.groupby("SDMVSTRA"):
        units = group.SDMVPSU.unique()
        draw = rng.choice(units, size=len(units), replace=True)
        for unit in units:
            multiplicity[group.index[group.SDMVPSU == unit]] = (draw == unit).sum()
    return multiplicity


def run(data, destination, bootstraps=400):
    destination.mkdir(parents=True, exist_ok=True)
    people = eligible_rows(data)
    y = people.missing_teeth.to_numpy()
    weights = people.WTMEC6YR.to_numpy()
    x, _, names, means, scales = make_design(people, people)
    theta, likelihood = nb_fit(x, y, weights)
    _, null_likelihood = nb_fit(x[:, :1], y, weights)
    calibration_rows = pd.DataFrame({"observed": y, "predicted": np.exp(x @ theta[:-1]), "weight": weights})
    calibration_rows["decile"] = pd.qcut(calibration_rows.predicted, 10, duplicates="drop")
    bins = []
    for group, rows in calibration_rows.groupby("decile", observed=True):
        bins.append({"predicted": np.average(rows.predicted,weights=rows.weight),
                     "observed": np.average(rows.observed,weights=rows.weight), "weight": rows.weight.sum()})
    bins = pd.DataFrame(bins)
    bins.to_csv(destination/"tooth_calibration.csv", index=False)
    slope, intercept = np.polyfit(bins.predicted, bins.observed, 1, w=np.sqrt(bins.weight))
    fitted = slope * bins.predicted + intercept
    observed_mean = np.average(bins.observed, weights=bins.weight)
    calibration_r2 = 1 - sum(bins.weight*(bins.observed-fitted)**2)/sum(bins.weight*(bins.observed-observed_mean)**2)
    pd.DataFrame([dict(n=len(people), age_min=people.age.min(), age_max=people.age.max(),
                       min_missing=y.min(), max_missing=y.max(), alpha=1/np.exp(theta[-1]),
                       mcfadden_r2=1-likelihood/null_likelihood, calibration_slope=slope,
                       calibration_intercept=intercept, calibration_decile_r2=calibration_r2)]).to_csv(
                           destination/"tooth_diagnostics.csv", index=False)

    allocation = KFold(5, shuffle=True, random_state=42)
    folds = [("apparent", 0, np.arange(len(y)), np.arange(len(y)))]
    folds.extend(("held-out", k, tr, te) for k,(tr,te) in enumerate(allocation.split(y), 1))
    scores = []
    for design, fold, train, test in folds:
        train_x, test_x, _, _, _ = make_design(people.iloc[train], people.iloc[test])
        fold_weights = weights[train] / weights[train].mean()
        parameters, _ = nb_fit(train_x, y[train], fold_weights)
        predictions = {"negative_binomial":np.exp(test_x @ parameters[:-1])}
        models = {
            "rf":RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.7, n_jobs=2,
                                        random_state=100+fold),
            "xgb":XGBRegressor(n_estimators=300,max_depth=3,learning_rate=.05,objective="count:poisson",
                               n_jobs=1,random_state=100+fold),
        }
        for name, model in models.items():
            model.fit(train_x[:,1:], y[train], sample_weight=fold_weights)
            predictions[name] = model.predict(test_x[:,1:])
        for name, predicted in predictions.items():
            rmse, mae = weight_errors(y[test], predicted, weights[test])
            scores.append(dict(model=name,design=design,fold=fold,n=len(test),rmse=rmse,mae=mae))
    measured = pd.DataFrame(scores)
    measured.to_csv(destination/"tooth_folds.csv", index=False)
    print(measured.groupby(["model","design"])[["rmse","mae"]].mean(), flush=True)
    coefficients = pd.DataFrame({"term": names, "irr": np.exp(natural_slopes(theta, means, scales))})
    if bootstraps:
        draws = []
        rng = np.random.default_rng(42)
        for i in range(bootstraps):
            w = weights * cluster_multipliers(people, rng)
            sampled, _ = nb_fit(x,y,w,initial=theta)
            draws.append(np.exp(natural_slopes(sampled, means, scales)))
        coefficients["lower"], coefficients["upper"] = np.percentile(draws,[2.5,97.5],axis=0)
    coefficients.to_csv(destination/"tooth_irr.csv",index=False)
    fig, ax = plt.subplots(figsize=(5.7,4))
    ax.plot([0,max(bins.predicted.max(),bins.observed.max())],[0,max(bins.predicted.max(),bins.observed.max())],ls="--",c="grey")
    ax.scatter(bins.predicted,bins.observed,c="#24665d")
    ax.set(xlabel="Mean predicted missing teeth",ylabel="Mean observed missing teeth",title="Ten groups in the fitted cohort")
    fig.tight_layout()
    fig.savefig(destination/"tooth_calibration.png",dpi=140)
    plt.close(fig)
    return measured


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,required=True)
    parser.add_argument("--output", type=Path,required=True)
    parser.add_argument("--bootstraps", type=int,default=400)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(pd.read_csv(args.input,low_memory=False),args.output,args.bootstraps)
