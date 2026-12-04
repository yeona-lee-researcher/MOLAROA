"""Refit the DOC-M candidate annual percentage changes from survey-period means.

Each input row represents a survey-weighted period estimate and its design-based
standard error. The slope is a descriptive population trend, not an individual
response to a policy.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def fit_annual_change(periods):
    """Fit log(mean) on year and allow extra variation between survey periods."""
    periods = periods.sort_values("mid")
    year = periods["mid"].to_numpy() - 2010
    mean = periods["mean"].to_numpy()
    standard_error = periods["se"].to_numpy()
    if len(mean) < 4 or np.any(mean <= 0) or np.any(standard_error <= 0):
        raise ValueError("Need four or more positive means and positive standard errors.")
    design = np.column_stack((np.ones(len(year)), year))
    # A log-mean's approximate standard error is SE(mean) / mean.
    inverse_error = mean / standard_error
    weighted_design = inverse_error[:, None] * design
    weighted_log_mean = inverse_error * np.log(mean)
    coefficients, _, rank, _ = np.linalg.lstsq(weighted_design, weighted_log_mean, rcond=None)
    if rank != 2:
        raise ValueError("At least two different survey midpoints are needed.")
    residuals = weighted_log_mean - weighted_design @ coefficients
    degrees_of_freedom = len(year) - 2
    scale = max(1.0, residuals.dot(residuals) / degrees_of_freedom)
    coefficient_variance = scale * np.linalg.inv(weighted_design.T @ weighted_design)
    slope = coefficients[1]
    slope_error = np.sqrt(coefficient_variance[1, 1])
    margin = t.ppf(0.975, degrees_of_freedom) * slope_error
    return {
        "periods": len(year), "min_n": int(periods["n"].min()),
        "APC": 100 * np.expm1(slope), "APC_SE": 100 * np.exp(slope) * slope_error,
        "lo": 100 * np.expm1(slope - margin), "hi": 100 * np.expm1(slope + margin),
    }


def refit_all(period_means):
    rows = []
    for (factor, age, group), series in period_means.groupby(["factor", "age", "group"]):
        for label, end_year in [("1999–2016", 2017), ("1999–2023", 2024)]:
            included = series[series["mid"].lt(end_year) & series["se"].gt(0)]
            if len(included) >= 4:
                rows.append({"factor": factor, "age": age, "group": group, "window": label,
                             **fit_annual_change(included)})
    return pd.DataFrame(rows)


def verify(results):
    calculated = refit_all(pd.read_csv(results / "apc_input_means.csv"))
    saved = pd.read_csv(results / "apc_candidates.csv")
    keys = ["factor", "age", "group", "window"]
    fields = ["periods", "min_n", "APC", "APC_SE", "lo", "hi"]
    calculated = calculated.set_index(keys).sort_index()
    reference = saved.set_index(keys).sort_index()
    pd.testing.assert_index_equal(calculated.index, reference.index)
    np.testing.assert_allclose(calculated[fields], reference[fields], atol=1e-9, rtol=0)
    return calculated.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    result = verify(parser.parse_args().results)
    print(f"Matched {len(result)} fits.")
    print(result.query("factor == 'BMI' and age == '65+'").to_string(index=False))
