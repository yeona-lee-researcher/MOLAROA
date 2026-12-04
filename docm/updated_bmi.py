"""Run a paired descriptive BMI-trend sensitivity in the original DOC-M cohort.

The historical code chooses an age band at 45. Fresh NHANES APC fits refer to
40–59 and 60–79. Report the boundary-only change and the trend change separately.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

if __package__:
    from .replay import locate_workspace
    from .reference_default import paired_inputs, run_paired
    from .apc import verify
else:
    from replay import locate_workspace
    from reference_default import paired_inputs, run_paired
    from apc import verify


def match_bmi_rows(trends, latest):
    """Match only age, sex, ethnicity strata with the same explicit definition."""
    latest = latest.query("factor == 'BMI' and window == '1999–2023'")
    latest = latest.set_index(["age", "group"])
    rows = []
    for position, entry in trends[trends.Predictors.eq("BMI")].iterrows():
        age = "40–59" if entry.Age_40_59 == 1 else "60–79"
        updated = (age, entry.DEMO) in latest.index
        row = {"position": position, "age": age, "group": entry.DEMO,
               "old_apc": entry.APC, "old_se": entry.APC_SE,
               "new_apc": entry.APC, "new_se": entry.APC_SE, "changed": updated,
               "reason": "direct age/sex/ethnicity match" if updated else "historical sex-only fallback"}
        if updated:
            candidate = latest.loc[age, entry.DEMO]
            row.update(new_apc=candidate.APC, new_se=candidate.APC_SE)
        rows.append(row)
    return pd.DataFrame(rows)


def run_sensitivity(workspace, results):
    output = results / "docm" / "updated_bmi"
    output.mkdir(parents=True, exist_ok=True)
    inputs, config, draws, uniforms = paired_inputs(workspace, results / "docm")
    from decision_garden.docm import simulation

    original_update = simulation.update_risk_factor
    fits = verify(results)
    mapped = match_bmi_rows(inputs.trends, fits)
    mapped.to_csv(output / "apc_mapping.csv", index=False)
    keep = mapped[mapped.changed]
    positions = keep.position.to_numpy()
    eligible_groups = keep.group.unique()
    tables = []
    economy = []
    for scenario in ("source", "age_band_only", "updated_bmi"):
        def update(values, ages, groups, predictor, trends, sampled, **options):
            source_values = original_update(values, ages, groups, predictor, trends, sampled, **options)
            if scenario == "source" or predictor != "BMI":
                return source_values
            # People aging past 79 and the sex-only fallback retain their original update.
            eligible = (ages >= 40) & (ages <= 79) & np.isin(groups, eligible_groups)
            coefficients = sampled.copy()
            if scenario == "updated_bmi":
                # Standardize each historical normal draw and reuse that same draw under the new APC.
                z = (sampled[positions] - keep.old_apc.to_numpy()) / keep.old_se.to_numpy()
                coefficients[positions] = keep.new_apc.to_numpy() + z * keep.new_se.to_numpy()
            corrected = original_update(values, ages, groups, predictor, trends, coefficients,
                                        preserve_source_quirks=False)
            return np.where(eligible, corrected, source_values)

        with patch.object(simulation, "update_risk_factor", update):
            fitted = run_paired(inputs, config, draws, uniforms)
        tables.append(fitted.summary.assign(scenario=scenario))
        people = fitted.final_people
        for field in ["HCE_disc", "effect_disc", "Life Years"]:
            economy.append({"scenario":scenario,"metric":field,"last_draw_weighted_mean":
                            np.average(people[field], weights=people.wtmec2yr)})
    curve = pd.concat(tables, ignore_index=True)
    curve.to_csv(output / "annual.csv", index=False)
    pd.DataFrame(economy).to_csv(output / "last_draw_economics.csv", index=False)
    annual = curve.pivot(index=["Year", "Outcome", "RE"], columns="scenario", values="mean")
    final = annual.xs(annual.index.get_level_values("Year").max()).copy()
    final["age_boundary_difference_pp"] = 100 * (final.age_band_only - final.source)
    final["updated_trend_difference_pp"] = 100 * (final.updated_bmi - final.age_band_only)
    final["combined_difference_pp"] = 100 * (final.updated_bmi - final.source)
    final.to_csv(output / "year5.csv")
    reference = pd.read_csv(results / "docm" / "r_default.csv").set_index(["Year", "Outcome", "RE"])
    np.testing.assert_allclose(annual.source.sort_index(), reference["mean"].sort_index(), atol=1e-10, rtol=0)
    baseline = annual.xs(2001)
    np.testing.assert_allclose(baseline.source, baseline.updated_bmi, atol=1e-15)
    report = {"scenarios": 3, "common_event_uniforms_per_scenario": int(uniforms.size),
              "calibrated_BMI_rows_replaced": len(keep), "original_BMI_rows": len(mapped),
              "other_factor_rows_changed": 0,
              "sample": f"Historical 2001–2002 baseline, ages 40 to 79, {inputs.participants.SEQN.nunique():,} unique people",
              "interpretation": "Counterfactual descriptive BMI-only trend; effects of treatment or oral policy are unestimated.",
              "age_rule": "Use 40–59/60–79 for six matched race/sex groups; retain historical BMI outside support.",
              "uncertainty": "Ten paired historical PSA normals and identical annual uniforms. Intervals in annual.csv describe scenarios separately, not the uncertainty of their differences."}
    (output / "metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return final


def plot_obesity(final, output):
    """Show year-five paired obesity estimates without compressing away subgroups."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    data = final.xs("Obesity").loc[["all", "NHW", "NHB", "Hisp"]]
    groups = ["All", "Non-Hispanic White", "Non-Hispanic Black", "Hispanic"]
    settings = [("source", "Original DOC-M", "#355954", -.17),
                ("age_band_only", "Updated age bands", "#b38450", 0),
                ("updated_bmi", "Updated age bands and BMI trend", "#55598f", .17)]
    fig, axis = plt.subplots(figsize=(7.1, 3.6), layout="constrained")
    positions = np.arange(len(groups))
    for column, label, color, offset in settings:
        axis.scatter(data[column], positions + offset, color=color, label=label, s=46)
    axis.set_yticks(positions, groups)
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.set_xlabel("Survey-weighted obesity prevalence after five annual cycles")
    axis.set_title("Age bands and updated BMI trends have different effects by group", loc="left", fontsize=11)
    axis.grid(axis="x", alpha=.2)
    axis.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(*axis.get_legend_handles_labels(), loc="outside lower center", frameon=False, ncols=3, fontsize=8)
    fig.savefig(output / "obesity.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    final = run_sensitivity(locate_workspace(args.workspace), args.results)
    plot_obesity(final, args.results / "docm" / "updated_bmi")
    print(final.xs("all", level="RE").to_string())
