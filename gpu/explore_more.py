"""Continue through registered data hypotheses and resume after the last completed seed."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gpu.research import DEFAULT,fingerprint,single_worker,update_status,write


def run(folder,device,config):
    import pandas as pd
    import torch
    from threadpoolctl import threadpool_limits
    from gpu.hypothesis_models import ARMS,evaluate
    from model.feature_search import development
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this interpreter.")
    torch.set_num_threads(2)
    registered=json.loads(config.read_text(encoding="utf-8"))
    plan=json.loads((ROOT/"gpu/research_plan.json").read_text(encoding="utf-8"))
    people=development()
    reference_markers=folder.glob("features-*/complete.json")
    markers=sorted(reference_markers,key=lambda p:p.stat().st_mtime_ns)
    if not markers:
        raise ValueError("Run gpu/research.py in this output root first.")
    ref_dir=folder/json.loads(markers[-1].read_text())["output"]
    ref=pd.read_csv(ref_dir/"development_oof.csv").query("inputs=='screen' and model=='catboost'").iloc[0]
    if not (folder/"comparison.csv").exists():
        raise ValueError("Base research queue is incomplete.")
    if pd.read_csv(folder/"comparison.csv").screen_pass.any():
        update_status(folder,"Candidate ready for a locked validation protocol",dict(results="comparison.csv"))
        return
    cache=folder/"hypotheses"
    cache.mkdir(exist_ok=True)
    base=fingerprint("followup",0,device)
    for p in ["explore_more.py","hypothesis_models.py"]:
        base+=hashlib.sha256((ROOT/"gpu"/p).read_bytes()).hexdigest()
    all_rows=[]
    pairs=set()
    for specification in registered:
        recipe,arm=specification["recipe"],specification["arm"]
        if arm not in ARMS.get(recipe,set()) or (recipe,arm) in pairs:
            raise ValueError(f"Unrecognized or duplicate hypothesis: {recipe}, {arm}")
        pairs.add((recipe,arm))
        rows=[]
        for seed in plan["seeds"]:
            tag=hashlib.sha256(f"{base}:{recipe}:{arm}:{seed}".encode()).hexdigest()[:12]
            path=cache/f"{recipe}-{arm}-{seed}-{tag}.json"
            if path.is_file():
                row=json.loads(path.read_text())
            else:
                update_status(folder,"Testing a new data hypothesis",dict(question=specification["question"],
                              recipe=recipe,model=arm,seed=seed,completed_followup_seeds=len(all_rows)))
                with threadpool_limits(limits=2):
                    metrics=evaluate(people,recipe,arm,seed,device)
                row=dict(recipe=recipe,model=arm,seed=seed,n=len(people),events=int(people.severe.sum()),**metrics)
                write(path,json.dumps(row,indent=2,allow_nan=False))
            rows.append(row)
            all_rows.append(row)
        results=pd.DataFrame(rows)
        pd.DataFrame(all_rows).to_csv(folder/"data_hypotheses.csv",index=False)
        if (results.auroc.min()>=plan["goal_auc"] and results.average_precision.min()>=ref.average_precision and
            results.brier.max()<=ref.brier):
            update_status(folder,"Candidate ready for a locked validation protocol",dict(recipe=recipe,arm=arm,
                          seeds=plan["seeds"],results="data_hypotheses.csv",historical_scored=False))
            return
    update_status(folder,"Registered data hypotheses evaluated",dict(completed_seed_runs=len(all_rows),goal_auc=plan["goal_auc"],
            candidates_passing=0,results="comparison.csv, data_hypotheses.csv",historical_scored=False,
            next="Local Codex: use the source audit to register the next distinct supported hypothesis in gpu/hypotheses.json, then resume."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--config",type=Path,default=ROOT/"gpu/hypotheses.json")
    a=p.parse_args()
    folder=a.root.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    with single_worker(folder/"worker.lock"):
        try:
            run(folder,a.device,a.config)
        except (Exception,KeyboardInterrupt) as error:
            update_status(folder,"Stopped during follow-up",dict(reason=str(error),resume="Rerun 10_CONTINUE_RESEARCH.cmd."))
            raise
