"""Follow-up diagnostic for same-visit dentition, contrasting response availability and days."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from age_study.run import predict
from feature_study.run import SEEDS, setup
from feature_study.report import read_predictions, scores
from gpu.research import write


def check(roots, output, device):
    frame, fields, _ = setup("teeth")
    frame["floss_response_available"] = frame.OHQ870.notna().astype(float)
    use = {k:list(fields[k]) for k in ["numeric","categorical"]}
    use["numeric"].append("floss_response_available")
    digest = hashlib.sha256(Path(__file__).read_bytes()+roots[0].name.encode()+device.encode()).hexdigest()[:16]
    older=frame[frame.age.ge(65)]
    predictions={}
    for seed in SEEDS:
        pieces=[]
        for fold in sorted(older.fold.unique()):
            train=frame[frame.fold.ne(fold)]
            test=older[older.fold.eq(fold)]
            folder=output.parent/"floss_missingness"/digest/str(seed)/f"fold-{fold}"
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/"predictions.csv"
            if not path.is_file():
                print(f"OHQ870 response availability only · seed {seed} · fold {fold}",flush=True)
                p,z=predict(train,test,use,"resnet","retained",seed+int(fold),device,folder,lambda e: None)
                write(path,pd.DataFrame(dict(SEQN=test.SEQN,prediction=p,p_zero=z)).to_csv(index=False))
            pieces.append(pd.read_csv(path,float_precision="round_trip"))
        predictions[seed]=pd.concat(pieces).set_index("SEQN",verify_integrity=True).loc[older.SEQN].to_numpy()
    estimates={"availability_only":np.mean(list(predictions.values()),axis=0)}
    for field in ["baseline","OHQ870"]:
        estimates[field]=np.mean([read_predictions(roots,"teeth","resnet",field,s,older) for s in SEEDS],axis=0)
    rows=[]
    groups={"all":np.ones(len(older),bool),"dentate":older.y.gt(0),"reported":older.OHQ870.notna(),
            "dentate_and_reported":older.y.gt(0)&older.OHQ870.notna(),"edentulous":older.y.eq(0)}
    for year in sorted(older.year.unique()):
        groups[str(year)]=older.year.eq(year)
    for group,keep in groups.items():
        part=older[keep]
        for label,estimate in estimates.items():
            rows.append(dict(group=group,model_input=label,n=len(part),unmeasured=part.OHQ870.isna().sum(),
                   edentulous=int(part.y.eq(0).sum()),**scores(part.y.to_numpy(),estimate[keep],part.w.to_numpy(),True)))
    output.mkdir(parents=True,exist_ok=True)
    write(output/"floss_sensitivity.csv",pd.DataFrame(rows).to_csv(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots",type=Path,nargs="+")
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        check(args.roots,args.output,args.device)
