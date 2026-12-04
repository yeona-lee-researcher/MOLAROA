"""Reconstruct the descriptive Poisson LASSO selection step for missing-tooth counts.

We fit the screen on its own complete-case sample. The separate validation runner
uses the fixed predictors listed in the manuscript. It never uses this screen to
choose its held-out predictions.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import xlogy
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from run_tooth_counts import eligible_rows, REFERENCES, NUMERIC

EXTRA = ["food_exp_per_capita", "CVD", "gout", "high_chol", "US_Citizen", "employment",
         "BMI_category", "Rountine_Care", "hypertension"]


def standardized(x, weights):
    center = np.average(x,weights=weights,axis=0)
    scale = np.sqrt(np.average((x-center)**2,weights=weights,axis=0))
    scale[scale == 0] = 1.0
    return (x-center)/scale, center, scale


def path(x, y, weights, penalties):
    """Positive and negative parts enforce |beta| with simple bounds."""
    n_terms = x.shape[1]
    normalized = weights / weights.sum()
    initial = np.zeros(1+2*n_terms)
    initial[0] = np.log(normalized @ y)
    solutions = []
    for penalty in penalties:
        def objective(theta):
            slopes = theta[1:n_terms+1] - theta[n_terms+1:]
            linear = theta[0] + x @ slopes
            mean = np.exp(linear)
            residual = normalized * (mean - y)
            gradient = x.T @ residual
            loss = normalized @ (mean-y*linear) + penalty*theta[1:].sum()
            return loss, np.r_[residual.sum(),gradient+penalty,-gradient+penalty]
        fit = minimize(objective,initial,method="L-BFGS-B",jac=True,
                       bounds=[(None,None)] + [(0,None)]*(2*n_terms),
                       options=dict(maxiter=600,ftol=1e-10,gtol=1e-7))
        if not fit.success:
            raise ValueError(f"Poisson screen failed at lambda={penalty}. {fit.message}")
        initial = fit.x
        solutions.append(np.r_[initial[0],initial[1:n_terms+1]-initial[n_terms+1:]])
    return solutions


def run(source, output):
    people = eligible_rows(pd.read_csv(source, low_memory=False)).dropna(subset=EXTRA)
    # Study factor columns are known before fitting. Fixed categories describe this retrospective screen.
    terms = [*NUMERIC,*REFERENCES,*EXTRA]
    categorical = [*REFERENCES,"US_Citizen","employment","BMI_category","Rountine_Care"]
    design = pd.get_dummies(people[terms],columns=categorical,drop_first=True,dtype=float)
    x = design.to_numpy(dtype=float)
    y = people.missing_teeth.to_numpy(dtype=float)
    w = people.WTMEC6YR.to_numpy(dtype=float)
    z, _, _ = standardized(x,w)
    largest = np.abs(z.T @ (w * (y - np.average(y,weights=w)))).max()/w.sum()
    penalties = np.geomspace(largest,largest*1e-3,32)
    losses = []
    for train,test in KFold(10,shuffle=True,random_state=42).split(y):
        train_x, center, scale = standardized(x[train],w[train])
        test_x = (x[test]-center)/scale
        path_loss = []
        for solution in path(train_x,y[train],w[train],penalties):
            prediction = np.exp(solution[0]+test_x @ solution[1:])
            deviance = 2*(xlogy(y[test],y[test]/prediction)-(y[test]-prediction))
            path_loss.append(np.average(deviance,weights=w[test]))
        losses.append(path_loss)
    losses = np.array(losses)
    mean, se = losses.mean(axis=0), losses.std(axis=0,ddof=1)/np.sqrt(len(losses))
    best = int(mean.argmin())
    selected = np.flatnonzero(mean <= mean[best]+se[best])[0]
    solutions = path(z,y,w,penalties)
    coefficients = pd.DataFrame(dict(term=design.columns, standardized_log_slope=solutions[selected][1:]))
    coefficients["retained"] = coefficients.standardized_log_slope.abs()>1e-7
    coefficients.to_csv(output/"tooth_poisson_screen.csv",index=False)
    result = pd.DataFrame(dict(penalty=penalties,mean_deviance=mean,se=se))
    result["min"] = np.arange(len(result))==best
    result["one_se"] = np.arange(len(result))==selected
    result["sample_n"] = len(y)
    result.to_csv(output/"tooth_poisson_path.csv",index=False)
    fig,ax=plt.subplots(figsize=(5.7,3.6))
    ax.errorbar(penalties,mean,yerr=se,color="#397365",lw=1)
    ax.axvline(penalties[selected],color="#af5545",ls="--",label="One standard error")
    ax.set(xscale="log",xlabel="Penalty",ylabel="Held-out mean Poisson deviance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/"tooth_poisson_path.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        run(args.input,args.output)
