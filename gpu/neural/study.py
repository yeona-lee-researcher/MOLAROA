"""Run predeclared neural ablations on fixed development PSUs. Resume from the last epoch."""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits

from gpu.research import single_worker,write
from model.metrics import decision_curve,evaluate_periodontitis
from .cohorts import ROOT,partition,plan,prepare
from .networks import fit_encoder
from .train_fold import neural,trees

TRACKS=["severe65","strict65","teeth65"]


def measures(y,p,w,task):
    if task=="retained":
        return dict(mae=np.average(abs(y-p),weights=w),rmse=np.sqrt(np.average((y-p)**2,weights=w)))
    return dict(auroc=roc_auc_score(y,p,sample_weight=w),ap=average_precision_score(y,p,sample_weight=w),
                brier=np.average((y-p)**2,weights=w))


def state_id(device):
    import catboost,sklearn,tabm,xgboost,rtdl_num_embeddings
    sha=hashlib.sha256()
    paths=[*sorted(Path(__file__).parent.glob("*.py")),ROOT/"model/metrics.py",ROOT/"model/train.py",
           ROOT/"model/tabm_candidates.py",ROOT/"model/explore65.py",ROOT/"model/features.py",
           ROOT/"data/nhanes65_model.csv",ROOT/"data/screening65.csv",ROOT/"data/neural/development37.csv.gz",
           ROOT/"data/neural/fields.json",Path(tabm.__file__),Path(rtdl_num_embeddings.__file__)]
    for path in paths:
        sha.update(path.read_bytes())
    env=dict(device=device,python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name() if device=="cuda" else None,numpy=np.__version__,pandas=pd.__version__,
             sklearn=sklearn.__version__,xgboost=xgboost.__version__,catboost=catboost.__version__)
    sha.update(json.dumps(env,sort_keys=True).encode())
    return sha.hexdigest()[:16],env


def summarize(frame,results,task):
    exact=pd.concat(results).set_index("SEQN",verify_integrity=True)
    strict=frame.loc[frame["sample"].eq("strict") & frame.age.ge(65)].set_index("SEQN")
    if set(exact.index)!=set(strict.index):
        raise ValueError("Missing or duplicate out-of-fold prediction.")
    x=exact.loc[strict.index]
    y,w=strict.y.to_numpy(),strict.w.to_numpy()
    member=x.filter(regex=r"^member_").to_numpy()
    p=member.mean(axis=1)
    row=measures(y,p,w,task)
    row["members"]=member.shape[1]
    row["mean_member_sd"]=np.average(member.std(axis=1),weights=w)
    primary="brier" if task=="severe" else "mae"
    row["mean_member_"+primary]=np.mean([measures(y,m,w,task)[primary] for m in member.T])
    row.update(n=len(y),events=int((y==1 if task=="severe" else y==0).sum()),mean_prediction=np.average(p,weights=w))
    if task=="severe":
        operating=evaluate_periodontitis(y,p,w,.10)
        row.update({name:operating[name] for name in ["prevalence","sensitivity","specificity","ppv","referral_fraction"]})
        row["net_benefit_10pct"]=next(v["net_benefit"] for v in decision_curve(y,p,w) if v["risk_threshold"]==.1)
    else:
        row["zero_brier"]=np.average((x.zero.to_numpy()-(y==0))**2,weights=w)
    return row


def status(root,message):
    stamp=datetime.now(timezone.utc).isoformat()
    write(root/"CHAT_STATUS.md",f"# MOLAR-OA TabM\n\n{stamp}\n\n{message}\n")
    print(message,flush=True)


def one_arm(frame,fields,spec,seed,task,device,folder,root):
    cols=fields["numeric"]+fields["categorical"] if spec["view"]=="all" else fields["base"]
    nums=[c for c in fields["numeric"] if c in cols]
    cats=[c for c in fields["categorical"] if c in cols]
    result=[]
    for fold in sorted(frame.loc[frame["sample"].eq("strict"),"fold"].unique()):
        dest=folder/f"fold-{fold}"
        dest.mkdir(parents=True,exist_ok=True)
        path=dest/"members.csv"
        if not path.exists():
            train,test,w=partition(frame,fold,spec["pool"])
            rules=fit_encoder(train,nums,cats,w)
            write(dest/"encoder.json",json.dumps(rules))
            write(dest/"design.json",json.dumps(dict(training=len(train),assessed=len(test),
                older_training=int(train.age.ge(65).sum()),extra_training=int(train["sample"].eq("identified").sum()),
                n_fields=len(cols),shared_psus=0,shared_ids=0,seed=seed+int(fold),spec=spec)))
            message=f"{folder.parent.parent.name} · {spec['name']} · seed {seed} · fold {fold}"
            status(root,message)
            def progress(epoch,loss):
                write(dest/"progress.json",json.dumps(dict(epoch=epoch,loss=loss,device=device)))
                status(root,f"{message} · epoch {epoch}/{spec['epochs']} · loss {loss:.5f}")
            if spec["family"] in ("xgboost","catboost"):
                members,zero,count=trees(train,test,w,rules,spec["family"],task,seed+int(fold),dest)
            else:
                members,zero,count=neural(train,test,w,rules,spec,task,seed+int(fold),device,dest,progress)
            if not np.isfinite(members).all():
                raise ValueError("Non-finite held-out predictions")
            scores=pd.DataFrame(members,columns=[f"member_{i}" for i in range(members.shape[1])])
            scores.insert(0,"SEQN",test.SEQN.to_numpy())
            scores["zero"]=zero
            write(dest/"parameters.json",json.dumps(dict(trainable_parameter_count=count)))
            write(path,scores.to_csv(index=False))
        result.append(pd.read_csv(path,float_precision="round_trip"))
    return summarize(frame,result,task)


def run(args):
    device=args.device
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run 07_SETUP_GPU.cmd first.")
    torch.set_num_threads(2)
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    signature,env=state_id(device)
    dest=root/signature
    dest.mkdir(exist_ok=True)
    write(dest/"environment.json",json.dumps(env,indent=2))
    tracks=args.tracks
    for track in tracks:
        frame,fields=prepare(track)
        task="retained" if track=="teeth65" else "severe"
        available=plan(track)
        arms=[s for s in available if not args.arms or s["name"] in args.arms]
        if not arms:
            raise ValueError(f"No compatible arms for {track}.")
        for seed in args.seeds:
            for spec in arms:
                folder=dest/track/spec["name"]/str(seed)
                folder.mkdir(parents=True,exist_ok=True)
                finished=folder/"score.json"
                if not finished.exists():
                    scores=one_arm(frame,fields,spec,seed,task,device,folder,root)
                    write(finished,json.dumps(dict(track=track,model=spec["name"],seed=seed,**scores),allow_nan=True))
    records=[json.loads(p.read_text()) for p in sorted(dest.glob("*/*/*/score.json"))]
    scores=pd.DataFrame(records)
    write(dest/"scores.csv",scores.to_csv(index=False))
    lines=[]
    for track,g in scores.groupby("track"):
        metric="mae" if track=="teeth65" else "auroc"
        means=g.groupby("model")[metric].median().sort_values(ascending=metric=="mae")
        lines.append(f"{track} · {metric} · highest-ranked median {means.index[0]} {means.iloc[0]:.4f}")
    message=f"Completed requested development fits. Summary: {dest.name}/scores.csv\n\n"+"\n\n".join(lines)
    status(root,message)
    from .report import write_report
    write_report(dest,root)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],required=True)
    p.add_argument("--tracks",nargs="+",choices=TRACKS,default=TRACKS)
    p.add_argument("--seeds",type=int,nargs="+",default=[771,772,773])
    p.add_argument("--arms",nargs="+")
    p.add_argument("--output",type=Path,default=ROOT/"runs/neural")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with single_worker(args.output/"worker.lock"),threadpool_limits(limits=2):
        try:
            run(args)
        except (Exception,KeyboardInterrupt) as error:
            status(args.output,f"Stopped: {type(error).__name__}: {error}. Run the same command to resume.")
            raise


if __name__=="__main__":
    main()
