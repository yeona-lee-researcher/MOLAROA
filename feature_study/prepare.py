"""Gather only candidate inputs for people in the frozen development cohorts."""
from pathlib import Path
import argparse
import hashlib

import numpy as np
import pandas as pd

from age_study.run import ROOT, TASKS, source

HERE = Path(__file__).parent
DATA = ROOT / "data/feature_study"
REGISTRY = HERE / "candidates.csv"


def assemble(raw, output):
    registry = pd.read_csv(REGISTRY)
    keys = pd.concat([source(track)[0][["SEQN", "year"]] for track in TASKS]).drop_duplicates()
    if not keys.SEQN.is_unique:
        raise ValueError("A participant has two cycle assignments.")
    manifest = pd.read_csv(ROOT / "results/download_manifest.csv").set_index("file", verify_integrity=True)
    pieces, sources = [], []
    for year, group in keys.groupby("year"):
        suffix = {2009: "F", 2011: "G", 2013: "H", 2015: "I"}[year]
        people = group.copy().set_index("SEQN")
        for component, rows in registry.groupby("component"):
            name = f"{component}_{suffix}"
            path = raw / (name + ".xpt")
            with path.open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            if checksum != manifest.loc[name, "sha256"]:
                raise ValueError(f"Unexpected source bytes for {name}")
            data = pd.read_sas(path, format="xport").set_index("SEQN", verify_integrity=True)
            for row in rows.itertuples():
                values = data[row.code].mask(data[row.code].abs() < 1e-65, 0)
                valid = values.between(row.low, row.high)
                if row.kind == "categorical":
                    valid &= values.eq(values.round())
                people[row.code] = values.where(valid).reindex(people.index)
                sources.append(dict(year=year, field=row.code, file=name, sha256=checksum,
                                    codebook=manifest.loc[name,"codebook"]))
        pieces.append(people.reset_index())
    result = pd.concat(pieces).sort_values("SEQN")
    if not result.SEQN.is_unique or len(result) != len(keys):
        raise ValueError("The join changed the cohort.")
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output/"input.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    pd.DataFrame(sources).to_csv(output/"sources.csv",index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--output", default=DATA, type=Path)
    args = p.parse_args()
    assemble(args.raw, args.output)
