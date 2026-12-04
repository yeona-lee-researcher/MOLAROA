"""Audit whether the analytic population changes when reliable dietary data are required."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from build_cohort import CYCLES, FEATURES, person_table


def weighted_domain_mean(people, value, weight_name, eligible, design_psus):
    """Taylor linearization of a weighted ratio within one release and observed domain."""
    weight = people[weight_name]
    valid = eligible & value.notna() & weight.gt(0)
    x = value.loc[valid]
    w = weight.loc[valid]
    if x.empty:
        return None
    estimate = np.average(x, weights=w)
    linear = people.loc[valid, ["strata", "psu"]].copy()
    linear["contribution"] = w * (x - estimate) / w.sum()
    totals = linear.groupby(["strata", "psu"]).contribution.sum()
    # Respondents outside the domain have zero influence. Keep every sampled PSU.
    totals = totals.reindex(design_psus, fill_value=0.0)
    by_stratum = totals.groupby(level="strata")
    count = by_stratum.transform("size")
    if count.le(1).any():
        raise ValueError("A single-PSU stratum needs an explicit variance policy.")
    deviations = totals - by_stratum.transform("mean")
    variance = (count / (count - 1) * deviations**2).sum()
    degrees = len(totals) - by_stratum.ngroups
    margin = student_t.ppf(0.975, degrees) * np.sqrt(variance)
    return {"n": len(x), "sum_weights": w.sum(), "estimate": estimate, "se": np.sqrt(variance),
            "df": degrees, "ci_low": estimate - margin, "ci_high": estimate + margin}


def summarize(cohort, raw):
    records = []
    for year, people in cohort.groupby("year"):
        demo = person_table(raw, year, "DEMO")
        wfield = "WTMECPRP" if year == 2017 else "WTMEC2YR"
        sampled = demo.loc[demo[wfield].gt(0), ["SDMVSTRA", "SDMVPSU"]].drop_duplicates()
        design_psus = pd.MultiIndex.from_frame(sampled, names=["strata", "psu"])

        all_examined = pd.Series(True, index=people.index)
        # Check all diet inputs to represent a deployment requiring an observed diet branch.
        complete_diet = people[FEATURES["diet"]].notna().all(axis=1) & people.dietary_day1_weight.gt(0)
        comparisons = [("mec_all", all_examined, "weight"),
                       ("complete_diet_mec", complete_diet, "weight"),
                       ("complete_diet_day1", complete_diet, "dietary_day1_weight")]
        targets = {"severe_prevalence": people.severe,
                   "mean_retained_teeth": people.retained,
                   "mean_kcal": people.kcal}
        for scope, eligible, weight_name in comparisons:
            for label, value in targets.items():
                if scope == "mec_all" and label == "mean_kcal":
                    continue    # There is no observed intake for people without a recall.
                result = weighted_domain_mean(people, value, weight_name, eligible, design_psus)
                if result:
                    records.append({"year": year, "population_weight": scope, "summary": label, **result})
    return pd.DataFrame.from_records(records)


def draw(results, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    groups = {"mec_all": ("All labeled · MEC", "#544274", -0.14),
              "complete_diet_mec": ("Complete diet · MEC", "#ad5843", 0),
              "complete_diet_day1": ("Complete diet · day-one", "#147969", 0.14)}
    for ax, summary, title, unit in zip(axes, ["severe_prevalence", "mean_retained_teeth"],
                                        ["Severe periodontitis", "Retained permanent teeth"],
                                        ["Prevalence (%)", "Mean teeth (of 28)"]):
        subset = results.loc[results.summary.eq(summary)]
        years = sorted(subset.year.unique())
        for scope, (label, color, shift) in groups.items():
            points = subset.loc[subset.population_weight.eq(scope)].set_index("year").reindex(years)
            factor = 100 if summary == "severe_prevalence" else 1
            y = points.estimate * factor
            margin = (points.ci_high - points.estimate) * factor
            ax.errorbar(np.arange(len(years)) + shift, y, yerr=margin, fmt="o", markersize=4,
                        capsize=2, elinewidth=1, color=color, label=label)
        ax.set(title=title, xlabel="Release start year", ylabel=unit)
        ax.set_xticks(range(len(years)), labels=years)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Oral outcomes by dietary eligibility and survey weight", fontsize=13)
    fig.tight_layout(rect=(0, .10, 1, .97))
    fig.savefig(destination, bbox_inches="tight", dpi=150)
    plt.close(fig)


def compare_prior_eda(results, reference_path):
    """Match the original meeting summaries to this independent extraction."""
    reference = pd.read_csv(reference_path)
    period_names = {2009: "2009–10", 2011: "2011–12", 2013: "2013–14",
                    2015: "2015–16", 2017: "2017–Mar20"}
    target_names = {"severe_prevalence": "severe", "mean_retained_teeth": "retained"}
    comparisons = []
    for row in results.loc[results.population_weight.eq("mec_all")].itertuples():
        target = target_names[row.summary]
        match = reference.period.eq(period_names[row.year]) & reference.variable.eq(target)
        if match.sum() != 1:
            raise ValueError(f"Expected one historical reference for {row.year}, {target}.")
        old = reference.loc[match].iloc[0]
        comparisons.append({"year": row.year, "target": target, "n": row.n,
                            "old_n": int(old["n"]), "estimate": row.estimate,
                            "old_estimate": old["mean"], "se": row.se, "old_se": old["se"],
                            "abs_point_error": abs(row.estimate - old["mean"]),
                            "abs_se_error": abs(row.se - old["se"])})
    return pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Optional original meeting outcomes.csv")
    args = parser.parse_args()
    cohort = pd.read_csv(args.cohort)
    if set(cohort.year) != set(CYCLES):
        raise ValueError("Expected all six release years for this report.")
    args.reports.mkdir(parents=True, exist_ok=True)
    results = summarize(cohort, args.raw)
    results.to_csv(args.reports / "diet_weight_sensitivity.csv", index=False)
    draw(results, args.reports / "diet_weight_sensitivity.png")
    if args.reference is not None:
        comparison = compare_prior_eda(results, args.reference)
        comparison.to_csv(args.reports / "prior_eda_agreement.csv", index=False)
        if (comparison.n != comparison.old_n).any() or comparison[["abs_point_error", "abs_se_error"]].gt(1e-10).any().any():
            raise ValueError("The weighted outcome summaries differ. Inspect prior_eda_agreement.csv.")


if __name__ == "__main__":
    main()
