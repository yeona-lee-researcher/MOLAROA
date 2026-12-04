"""Rebuild the three pre-exam questionnaire inputs from checksummed NHANES releases."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RELEASES = {2009: "F", 2011: "G", 2013: "H", 2015: "I", 2017: "P", 2021: "L"}
FIELDS = {"OHQ": {"OHQ845": ("oral_rating", 1, 5)},
          "SMQ": {"SMD641": ("smoking_days", 0, 30), "SMD650": ("cigarettes_per_smoking_day", 1, 95)}}


def build(cohort, directory, manifest):
    keys = cohort[["SEQN", "year"]].copy()
    manifest = manifest.set_index("file", verify_integrity=True)
    blocks = []
    for year, suffix in RELEASES.items():
        block = keys.loc[keys.year == year].copy()
        for prefix, variables in FIELDS.items():
            stem = "P_" + prefix if suffix == "P" else f"{prefix}_{suffix}"
            raw = directory / (stem + ".xpt")
            with raw.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != manifest.loc[stem, "sha256"]:
                    raise ValueError(f"Unexpected source bytes for {stem}.")
            survey = pd.read_sas(raw, format="xport")
            clean = survey[["SEQN"]].copy()
            for field, (name, low, high) in variables.items():
                value = survey[field].mask(survey[field].abs() < 1e-12, 0)
                clean[name] = value.where(value.between(low, high) & value.eq(value.round()))
            block = block.merge(clean, on="SEQN", how="left", validate="one_to_one")
        blocks.append(block)
    result = pd.concat(blocks, ignore_index=True)
    result = keys.merge(result, how="left", on=["SEQN", "year"], validate="one_to_one", indicator=True)
    if not result["_merge"].eq("both").all():
        raise ValueError("One or more releases are missing.")
    return result.drop(columns="_merge")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, default=ROOT / "data/nhanes65_model.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = pd.read_csv(Path(__file__).with_name("screening_sources.csv"))
    data = build(pd.read_csv(args.cohort), args.raw, manifest)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    data.to_csv(args.output, index=False)
    print(data.groupby("year")[["oral_rating", "smoking_days", "cigarettes_per_smoking_day"]].count())
