"""Run complete CART and PMM chains in parallel and preserve private resumable checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_imputation import absent_tooth_mask
from run_periodontal import load_private_engine


def fit_chain(source, directory, method, chain, sweeps, cache, repo):
    load_private_engine(repo)
    from decision_garden.oral_health.imputation import build_mids
    start = time.monotonic()
    name = f"{method}_{chain:02d}"
    done = cache / (name + ".done")
    datafile = cache / (name + ".pkl")
    if done.is_file() and datafile.is_file():
        return datafile
    people = pd.read_csv(source, low_memory=False)
    mask, conflicts = absent_tooth_mask(people,directory)
    if conflicts:
        raise ValueError("Inspect observed data in positions marked absent before running the long job.")
    def progress(chain_number, iteration):
        if iteration == 1 or iteration % 10 == 0:
            print(f"{method} chain {chain_number}, sweep {iteration}/{sweeps}, {time.monotonic()-start:.0f}s",flush=True)
    with threadpool_limits(limits=1):
        result = build_mids(people,method=method,m=1,maxit=sweeps,seed=123 if method=="cart" else 124,
                            chain_offset=chain-1,structural_mask=mask,progress_callback=progress)
    observed = people[list(mask)].to_numpy(dtype=float)
    filled_columns = ["imputed_"+k for k in mask]
    completed = result.completed[0][filled_columns].to_numpy()
    # Some study rows report zero teeth but still carry measured site values. The
    # original R workflow gives whole-mouth edentulism priority; count these conflicts.
    edentulous = (people.tooth_count.eq(0) | people.missing_teeth.eq(28)).to_numpy()
    conflicts = int(np.isfinite(observed[edentulous]).sum())
    measured = np.isfinite(observed) & ~edentulous[:, None]
    result.diagnostics["observed_cells_on_edentulous_rows"] = conflicts
    np.testing.assert_array_equal(observed[measured],completed[measured])
    if np.isfinite(completed[mask.to_numpy()]).any():
        raise ValueError("An absent tooth received a finite measurement.")
    # Write a complete frame to our own private directory. Only load checkpoints from this run.
    result.completed[0].to_pickle(datafile)
    result.trace.to_csv(cache / (name+"_trace.csv"),index=False)
    (cache/(name+"_diagnostics.json")).write_text(json.dumps(result.diagnostics,indent=2))
    done.write_text(f"{time.monotonic()-start:.2f}")
    return datafile


def run(args):
    from decision_garden.oral_health.imputation import average_imputations
    from decision_garden.oral_health import imputation
    from decision_garden.oral_health.pooling import validate_imputations
    start = time.monotonic()
    digest = hashlib.sha256()
    for file in [args.input,Path(imputation.__file__),Path(__file__),*sorted(args.dentition.glob("*"))]:
        if file.is_file():digest.update(file.read_bytes())
    digest.update(str((args.chains,args.sweeps)).encode())
    cache = args.private_cache / digest.hexdigest()[:20]
    cache.mkdir(parents=True,exist_ok=True)
    args.output.mkdir(parents=True,exist_ok=True)
    # Alternate the two families so that every worker can be monitored early.
    jobs = [(method,chain) for chain in range(1,args.chains+1) for method in ("cart","pmm")]
    paths = Parallel(n_jobs=args.workers,verbose=0)(
        delayed(fit_chain)(args.input,args.dentition,method,chain,args.sweeps,cache,args.repo)
        for method,chain in jobs)
    frames = {"CART":[],"PMM":[]}
    for (method, chain),path in zip(jobs,paths):
        frames[method.upper()].append(pd.read_pickle(path))
    validation = validate_imputations(frames,args.output,make_plots=True,lonely_psu="average")
    for method,group in frames.items():
        average=average_imputations(group)
        # Per-person averaged labels stay in the private cache, including their group identifiers.
        average[["SEQN","imputed_severity"]].to_csv(cache/(method+"_individual_labels.csv"),index=False)
        counts=average.imputed_severity.value_counts().rename_axis("label").reset_index(name="n")
        counts.to_csv(args.output/(method+"_mean_tooth_class_counts.csv"),index=False)
    pooled=validation["age_group_pooled"] if "age_group_pooled" in validation else pd.read_csv(args.output/"age_group_pooled.csv")
    archived=pd.read_csv(args.repo/"Oral_Health_Project/Graphs/Imputation_CAL_PD/age_trend_pooled_by_method.csv")
    comparison=pooled.merge(archived,on=["method","age_group","outcome"],validate="one_to_one",suffixes=("_python","_archived"))
    comparison["difference_percentage_points"]=100*(comparison.qbar_python-comparison.qbar_archived)
    comparison.to_csv(args.output/"age_groups_vs_archived.csv",index=False)
    seconds=[float(p.with_suffix(".done").read_text()) for p in paths]
    diagnostics=json.loads((cache/"cart_01_diagnostics.json").read_text())
    report=dict(chains_per_method=args.chains,sweeps_per_chain=args.sweeps,rows_per_chain=len(frames["CART"][0]),
                methods=["CART","PMM"],seeds=[123,124],complete_chains=len(paths),
                observed_cells_outside_edentulous_rows_preserved=True,
                observed_cells_on_edentulous_rows=diagnostics["observed_cells_on_edentulous_rows"],confirmed_absent_positions_preserved=True,
                workers=args.workers,wall_seconds=time.monotonic()-start,chain_seconds=seconds)
    (args.output/"run.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--dentition",type=Path,required=True)
    parser.add_argument("--private-cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1]/"private_engine")
    parser.add_argument("--chains",type=int,default=10)
    parser.add_argument("--sweeps",type=int,default=50)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    load_private_engine(args.repo)
    run(args)
