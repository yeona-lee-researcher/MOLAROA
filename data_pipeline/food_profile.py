"""Sum grams within each recorded first-day major food group for eligible participants."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .build_cohort import CYCLES, component_path

ROOT = Path(__file__).resolve().parents[1]
FOOD = [f"food_grams_{group}" for group in range(1, 10)]


def build(cohort, raw):
    manifest = pd.read_csv(Path(__file__).with_name("source_files.csv")).set_index("file")
    profiles = []
    for year in CYCLES:
        people = cohort.loc[cohort.year.eq(year), ["SEQN", "year", "food_items"]]
        path = component_path(raw, year, "DR1IFF")
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != manifest.loc[path.stem, "sha256"]:
                raise ValueError(f"Unexpected checksum for {path.name}")
        blocks = []
        with pd.read_sas(path, format="xport", chunksize=10000) as survey:
            for block in survey:
                eligible = block.SEQN.isin(people.SEQN) & block.DR1DRSTZ.eq(1)
                blocks.append(block.loc[eligible, ["SEQN", "DR1ILINE", "DR1IFDCD", "DR1IGRMS"]])
        foods = pd.concat(blocks)
        if foods.duplicated(["SEQN", "DR1ILINE"]).any():
            raise ValueError("Duplicate food line within a recall")
        foods["group"] = np.floor(foods.DR1IFDCD / 10000000)
        invalid = ~foods.group.isin(range(1, 10)) | foods.DR1IGRMS.isna() | foods.DR1IGRMS.lt(0)
        # A partial profile cannot establish that a group has zero intake.
        complete = foods.loc[~foods.SEQN.isin(foods.loc[invalid, "SEQN"])]
        wide = complete.pivot_table(index="SEQN", columns="group", values="DR1IGRMS", aggfunc="sum")
        wide = wide.reindex(columns=range(1, 10)).fillna(0)
        wide.columns = FOOD
        np.testing.assert_allclose(wide.sum(axis=1), complete.groupby("SEQN").DR1IGRMS.sum().loc[wide.index])
        joined = people.join(wide, on="SEQN", validate="one_to_one")
        joined.loc[joined.food_items.isna(), FOOD] = np.nan
        profiles.append(joined.drop(columns="food_items"))
    result = pd.concat(profiles, ignore_index=True)
    assert not result.duplicated(["SEQN", "year"]).any() and len(result) == len(cohort)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, default=ROOT / "data/nhanes65_model.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/food65.csv")
    args = parser.parse_args()
    result = build(pd.read_csv(args.cohort), args.raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.groupby("year").agg(people=("SEQN", "size"), complete_recalls=(FOOD[0], "count")))
