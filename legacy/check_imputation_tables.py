"""Recompute Rubin pooling from the original per-imputation summaries."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from run_periodontal import load_private_engine


def compare(observed, reference, keys, output, name):
    result = observed.merge(reference,on=keys,suffixes=("_python","_r"),validate="one_to_one")
    if len(result) != len(reference) or len(result) != len(observed):
        raise ValueError(f"Distinct group sets in {name}.")
    records = []
    for column in reference.columns.difference(keys):
        difference = abs(result[column+"_python"] - result[column+"_r"])
        maximum = difference.max()
        records.append(dict(table=name,statistic=column,groups=len(result),max_absolute_difference=maximum))
        np.testing.assert_allclose(result[column+"_python"],result[column+"_r"],rtol=1e-10,atol=1e-12)
    observed.to_csv(output/(name+"_python.csv"),index=False)
    return records


def run(directory, output):
    from decision_garden.oral_health.pooling import pool_rubin, compare_methods
    source = pd.read_csv(directory/"age_trend_per_imputation.csv")
    archived = pd.read_csv(directory/"age_trend_pooled_by_method.csv")
    pooled = pool_rubin(source, group_cols=["method","age_group","outcome"])
    records = compare(pooled,archived,["age_group","outcome","method"],output,"historical_rubin")
    archived = pd.read_csv(directory/"cart_vs_pmm_pooled_diff.csv")
    records += compare(compare_methods(pooled), archived, ["age_group","outcome"],output,"historical_contrasts")
    pd.DataFrame(records).to_csv(output/"historical_rubin_parity.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1]/"private_engine")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    load_private_engine(args.repo)
    run(args.repo/"Oral_Health_Project/Graphs/Imputation_CAL_PD",args.output)
