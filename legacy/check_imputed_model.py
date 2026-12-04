"""Connect freshly imputed, person-aligned labels to the legacy logistic model.

This sensitivity run holds the people, six-year exam weights, predictor columns and
outer folds fixed. Its labels change, so its AUROCs address different targets.
Only the aggregate confusion tables and model metrics leave the private workspace.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from r_folds import caret_binary_folds
from run_periodontal import load_private_engine


def run(source, labels_dir, output):
    from decision_garden.oral_health.modeling import prepare_model_data
    from decision_garden.oral_health.cv import run_model_comparison
    from decision_garden.metrics import weighted_auc

    output.mkdir(parents=True,exist_ok=True)
    people = pd.read_csv(source, low_memory=False)
    original = people.imputed_PD_severity.copy()
    baseline = prepare_model_data(people,profile="ml").complete_frame()
    folds = caret_binary_folds(baseline.severe_PD)
    metrics = []
    comparisons = []
    for method in ["archived","CART","PMM"]:
        inputs = people.copy()
        if method != "archived":
            labels = pd.read_csv(labels_dir/f"{method}_individual_labels.csv").set_index("SEQN",verify_integrity=True)
            if set(labels.index)!=set(people.SEQN) or people.SEQN.duplicated().any():
                raise ValueError("The fresh and archived cohorts must contain the same unique participants.")
            inputs["imputed_PD_severity"] = inputs.SEQN.map(labels.imputed_severity)
            if inputs.imputed_PD_severity.isna().any():
                raise ValueError("A participant lacked a newly estimated outcome.")
            counts = pd.crosstab(original,inputs.imputed_PD_severity)
            for old, row in counts.iterrows():
                for new, n in row.items():
                    comparisons.append(dict(method=method,archived=old,new=new,n=n))
        comparison = run_model_comparison(inputs,models=("full",),fold_ids=folds,B_auc=0)
        frame = comparison.frame
        if not np.array_equal(baseline.index,frame.index):
            raise ValueError("The analytic row order changed with the new outcome.")
        outcome = frame.severe_PD
        probability = frame[comparison.results["full"]["prediction_column"]]
        metrics.append(dict(label_source=method,n=len(frame),cases=int(outcome.sum()),
                            weighted_auc=weighted_auc(outcome,probability,frame.WTMEC6YR)))
    pd.DataFrame(metrics).to_csv(output/"fixed_fold_logistic.csv",index=False)
    pd.DataFrame(comparisons).to_csv(output/"label_transitions.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--labels-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1]/"private_engine")
    args=parser.parse_args()
    load_private_engine(args.repo)
    with threadpool_limits(limits=1):
        run(args.input,args.labels_dir,args.output)
