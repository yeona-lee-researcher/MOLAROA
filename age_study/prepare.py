"""Rebuild development rows using the existing senior PSU assignment for each target."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from data_pipeline.build_cohort import build_cycle
from data_pipeline.enrich_screening import build as attach_survey
from gpu.neural.cohorts import ROOT, prepare
from model.tabm_candidates import CORE, EXTRA

DESIGN = ["year", "strata", "psu"]
FIELDS = CORE + EXTRA


def build(raw, output):
    manifest_dir = ROOT / "data_pipeline"
    sources = pd.read_csv(manifest_dir / "source_files.csv")
    for row in sources[sources.year.isin([2009, 2011, 2013, 2015])].itertuples():
        with (raw / (row.file + ".xpt")).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row.sha256:
                raise ValueError(f"Source checksum mismatch: {row.file}")
    # Use age 30 as the common starting age for both outcomes.
    people = pd.concat([build_cycle(raw, year, minimum_age=30) for year in (2009, 2011, 2013, 2015)])
    extra = attach_survey(people, raw, pd.read_csv(manifest_dir / "screening_sources.csv"))
    people = people.merge(extra, on=["SEQN", "year"], validate="one_to_one")
    output.mkdir(parents=True, exist_ok=True)
    for track, senior_track, outcome in [("screen", "severe65", "severe"), ("teeth", "teeth65", "retained")]:
        seniors, _ = prepare(senior_track)
        assignments = seniors[DESIGN + ["fold"]].drop_duplicates()
        observed = people[people[outcome].notna()]
        fit = observed.merge(assignments, on=DESIGN, validate="many_to_one").sort_values("SEQN")
        fit = fit.rename(columns={outcome: "y", "weight": "w"})
        reference = seniors.set_index("SEQN").sort_index()
        older = fit[fit.age.ge(65)].set_index("SEQN").sort_index()
        pd.testing.assert_frame_equal(older[["y", "w", "fold", *FIELDS]],
                                      reference[["y", "w", "fold", *FIELDS]], check_dtype=False)
        if not fit.SEQN.is_unique or not fit.w.gt(0).all():
            raise ValueError("Invalid participant identifier or exam weight.")
        fit[["SEQN", *DESIGN, "fold", "w", "y", *FIELDS]].to_csv(
            output / f"{track}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        print(track, len(fit), "older", len(older), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/age_study")
    args = parser.parse_args()
    build(args.raw, args.output)
