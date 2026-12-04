"""Add one NHANES field to a frozen baseline, training on adults and scoring held-out seniors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from age_study.run import ROOT, predict, source
from feature_study.prepare import DATA, REGISTRY
from gpu.neural.study import state_id
from gpu.research import single_worker, write
from gpu.tabm_night import keep_awake

MODELS = {"strict": ("spline", "mini"), "screen": ("spline", "mini"), "teeth": ("resnet",)}
SEEDS = (771, 772, 773)


def setup(track):
    original, fields = source(track)
    registry = pd.read_csv(REGISTRY)
    candidates = registry[registry.tracks.map(lambda value: track in value.split("|"))]
    extra = pd.read_csv(DATA / "input.csv.gz", float_precision="round_trip")
    frame = original.merge(extra[["SEQN", "year", *candidates.code]], on=["SEQN","year"],
                           how="left", validate="one_to_one", indicator=True)
    if not frame._merge.eq("both").all() or not np.array_equal(original.SEQN, frame.SEQN):
        raise ValueError("The addition changed the assessment or training population.")
    if set(candidates.code) & set(fields["numeric"] + fields["categorical"]):
        raise ValueError("A candidate is already in the baseline.")
    return frame.drop(columns="_merge"), fields, candidates


def signature(device):
    base, env = state_id(device)
    digest = hashlib.sha256(base.encode())
    for name in ("run.py", "models.py"):
        digest.update((ROOT / "age_study" / name).read_bytes())
    for path in [Path(__file__), REGISTRY, DATA/"input.csv.gz", *sorted((ROOT/"data/age_study").glob("*.gz"))]:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16], env


def run(device, output, tracks, models=None):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check 07_SETUP_GPU.cmd.")
    torch.set_num_threads(2)
    key, environment = signature(device)
    directory = output / key
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / "environment.json",json.dumps(environment,indent=2))
    for track in tracks:
        frame, fields, candidates = setup(track)
        seniors = frame[frame.age.ge(65)]
        task = "retained" if track == "teeth" else "severe"
        kinds = candidates.set_index("code").kind.to_dict()
        for model in MODELS[track]:
            if models and model not in models:
                continue
            for field in ["baseline", *kinds]:
                use = {kind:list(fields[kind]) for kind in ("numeric","categorical")}
                if field != "baseline":
                    use[kinds[field]].append(field)
                for seed in ([771] if model == "spline" else SEEDS):
                    parent = directory / track / model / field / str(seed)
                    seen = []
                    for fold in sorted(seniors.fold.unique()):
                        folder = parent / f"fold-{fold}"
                        folder.mkdir(parents=True, exist_ok=True)
                        target = seniors[seniors.fold.eq(fold)]
                        path = folder / "predictions.csv"
                        if not path.exists():
                            train = frame[frame.fold.ne(fold)]
                            columns = ["year", "strata", "psu"]
                            train_groups = pd.MultiIndex.from_frame(train[columns])
                            test_groups = pd.MultiIndex.from_frame(target[columns])
                            if not train_groups.intersection(test_groups).empty or set(train.SEQN)&set(target.SEQN):
                                raise ValueError("Assessment participants or PSUs appeared in training.")
                            tag = f"{device} | {track} | {model} | +{field} | seed {seed} | fold {fold}"
                            print(tag, flush=True)
                            write(output/"CHAT_STATUS.md", tag)
                            def progress(epoch):
                                write(output/"CHAT_STATUS.md", f"{tag} | epoch {epoch}/10")
                            prediction, zero = predict(train,target,use,model,task,seed+int(fold),device,folder,progress)
                            rows = pd.DataFrame({"SEQN":target.SEQN,"fold":fold,"prediction":prediction,"p_zero":zero})
                            write(path, rows.to_csv(index=False))
                        actual = pd.read_csv(path, float_precision="round_trip")
                        if not np.array_equal(actual.SEQN,target.SEQN) or not np.isfinite(actual.prediction).all():
                            raise ValueError(f"Invalid held-out predictions in {path}.")
                        seen.extend(actual.SEQN)
                    if len(seen) != len(seniors) or set(seen) != set(seniors.SEQN):
                        raise ValueError("Incomplete assessment coverage.")
    write(output/"CHAT_STATUS.md", f"Requested fits complete. Run folder: {key}")
    return directory


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", required=True, choices=["cpu","cuda"])
    p.add_argument("--tracks", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--models", nargs="+", choices=["spline","mini","resnet"])
    p.add_argument("--output", type=Path, default=ROOT/"runs/feature_study")
    args=p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with single_worker(args.output/"worker.lock"),keep_awake(),threadpool_limits(limits=2):
        run(args.device,args.output,args.tracks,args.models)
