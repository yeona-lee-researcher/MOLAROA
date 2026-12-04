"""Revisit the CAL/PD imputation notebook on a private, locally held study extract.

The historical R workflow used ten completed datasets and fifty sweeps per method.
The meeting preset tests both algorithms on the complete input with two draws and one
sweep. Individual draws and subject-level CSVs belong in a private working directory.
"""
import argparse
from pathlib import Path
import re
import shutil

import pandas as pd
from threadpoolctl import threadpool_limits
from run_periodontal import load_private_engine


def absent_tooth_mask(people, directory):
    """Only mark confirmed absent positions (dentition code 4) without an observed CAL/PD."""
    frames = []
    for cycle in ["F", "G", "H"]:
        stem = f"OHXDEN_{cycle}"
        options = sorted(file for file in directory.rglob("*") if file.is_file()
                         and file.stem.upper() == stem and file.suffix.lower() in {".csv", ".xpt"})
        if not options:
            raise FileNotFoundError(f"Expected a {stem}.csv or {stem}.xpt in {directory}.")
        # Prefer the compact teaching extract if an original XPT is present as well.
        file = min(options, key=lambda name: name.suffix.lower() != ".csv")
        if file.suffix.lower() == ".csv":
            frame = pd.read_csv(file)
        else:
            frame = pd.read_sas(file, format="xport")
        frames.append(frame.filter(regex=r"^SEQN$|^OHX[0-9]{2}TC$"))
    teeth = pd.concat(frames).set_index("SEQN", verify_integrity=True)
    state = teeth.reindex(people.SEQN).set_axis(people.index)
    columns = [c for c in people if re.fullmatch(r"tooth_[0-9]{2}_(ICAL|PD)", c)]
    mask = {}
    conflicts = 0
    for column in columns:
        position = column.split("_")[1]
        absent = state[f"OHX{position}TC"].eq(4)
        conflicts += int((absent & people[column].notna()).sum())
        mask[column] = absent & people[column].isna()
    return pd.DataFrame(mask,index=people.index), conflicts


def run(source, tooth_directory, private_output, aggregate_output, mode):
    from decision_garden.oral_health.imputation import run_imputation_pipeline
    people = pd.read_csv(source,low_memory=False)
    mask, conflicts = absent_tooth_mask(people,tooth_directory)
    count, sweeps = (2,1) if mode == "meeting" else (10,50)
    result = run_imputation_pipeline(people, private_output, m=count, maxit=sweeps,
                                     structural_mask=mask, lonely_psu="average", make_plots=True)
    aggregate_output.mkdir(parents=True,exist_ok=True)
    summary = []
    for method, fitted in result["results"].items():
        summary.append(dict(method=method,participants=len(people),draws=count,sweeps=sweeps,
                            absent_measurements=int(mask.sum().sum()),observed_conflicts=conflicts))
    pd.DataFrame(summary).to_csv(aggregate_output/"imputation_run.csv",index=False)
    for file in (private_output / "validation").iterdir():
        if file.name.startswith(("age_group_", "sex_")) and file.suffix in {".csv", ".png"}:
            shutil.copy2(file, aggregate_output / ("new_imputation_" + file.name))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dentition",type=Path,required=True)
    parser.add_argument("--private-work",type=Path,required=True)
    parser.add_argument("--summary",type=Path,required=True)
    parser.add_argument("--mode",choices=["meeting","original-budget"], default="meeting")
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1] / "private_engine")
    args = parser.parse_args()
    load_private_engine(args.repo)
    with threadpool_limits(limits=1):
        run(args.input,args.dentition,args.private_work,args.summary,args.mode)
