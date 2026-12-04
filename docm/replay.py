"""Replay the archived no-policy DOC-M study with the lab's native Python port.

The first argument points to a local private Decision_Garden checkout. This
script writes aggregate tables only. It can run with the original data on an
ordinary CPU, independently of the oral-health prediction training.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def locate_workspace(directory=None):
    """Look for the private engine in the selected folder or beside this kit."""
    candidates = []
    if directory:
        candidates.append(Path(directory))
    elif os.environ.get("DOCM_WORKSPACE"):
        candidates.append(Path(os.environ["DOCM_WORKSPACE"]))
    else:
        kit = Path(__file__).resolve().parents[1]
        candidates.extend([kit / "private_engine", Path.cwd(), kit, kit.parent, kit.parent / "Decision_Garden"])
    for candidate in candidates:
        engine = candidate / "python" / "decision_garden" / "docm" / "simulation.py"
        cohort = candidate / "DOC-M-Model-Development-and-Validation" / "01_Input" / "NHANES" / "NHANES0102_input.csv"
        if engine.is_file() and cohort.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Set --workspace to the private checkout containing "
        "python/decision_garden/docm and DOC-M-Model-Development-and-Validation."
    )


def historical_inputs(source):
    """Preserve the integer-factor lookup in the original R main program.

    R reads DEMO as a factor, then uses it to index the rows of transposed
    Prop_CHD. The integer positions correspond to alphabetically sorted levels.
    Relabel the probability columns once so the engine's named lookup reproduces
    those positions. This reproduces a historical behavior for validation.
    """
    from decision_garden.docm import load_inputs

    inputs = load_inputs(source)
    factor_levels = sorted(inputs.participants["DEMO"].unique())
    probabilities = inputs.prop_chd.copy()
    probabilities.columns = factor_levels
    return replace(inputs, prop_chd=probabilities)


def run_no_policy(workspace, output, seed=1234, draws=10, cycles=5):
    """Run the original prepared cohort, then summarize the last draw's economics."""
    workspace = locate_workspace(workspace)
    sys.path.insert(0, str(workspace / "python"))
    from decision_garden.docm import DocmConfig, run_model

    source = workspace / "DOC-M-Model-Development-and-Validation"
    inputs = historical_inputs(source)
    config = DocmConfig(seed=seed, n_sim=draws, n_cycle=cycles, n_loop=1)
    result = run_model(config, inputs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result.summary.to_csv(output / "population.csv", index=False)
    result.by_simulation.to_csv(output / "by_draw.csv", index=False)

    # Each final row contains one trajectory. Each survey weight describes how
    # much that trajectory contributes to a population mean in this draw.
    people = result.final_people
    fields = [
        ("discounted_healthcare_cost", "HCE_disc", "source US dollars"),
        ("discounted_quality_adjusted_life_years", "effect_disc", "QALYs"),
        ("years_alive_after_baseline", "Life Years", "years"),
    ]
    econ = []
    for name, column, unit in fields:
        value = np.average(people[column], weights=people.wtmec2yr)
        econ.append({"metric": name, "weighted_mean": value, "unit": unit})
    pd.DataFrame(econ).to_csv(output / "economics.csv", index=False)

    metadata = {
        "baseline_rows": len(people),
        "distinct_respondents": int(inputs.participants.SEQN.nunique()),
        "baseline_age_range": [int(people.Age.min()), int(people.Age.max())],
        "cycles": cycles,
        "psa_draws": draws,
        "seed": seed,
        "source_commit": result.metadata["source_commit"],
        "comparison": "Original prepared cardiometabolic cohort and no-policy inputs.",
        "rng": result.metadata["rng"],
        "chd_mapping": "Original R factor-index positions in Prop_CHD; historical validation only.",
        "economic_summary": (
            "Survey-weighted mean of the final PSA draw. Discounted costs and "
            "utilities include the baseline value and subsequent annual cycles."
        ),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result.summary, pd.DataFrame(econ)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", help="Path to private Decision_Garden checkout")
    parser.add_argument("--output", default=Path(__file__).resolve().parents[1] / "results" / "docm")
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--cycles", type=int, default=5)
    args = parser.parse_args()
    summary, economics = run_no_policy(args.workspace, args.output, draws=args.draws, cycles=args.cycles)
    print(summary.loc[summary.RE.eq("all")].tail(7).to_string(index=False))
    print(economics.to_string(index=False))
