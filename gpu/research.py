"""Resume a development-only experiment queue in this workspace."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
DEFAULT = ROOT/"runs/research"


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, text):
    temp=path.with_suffix(".tmp")
    temp.write_text(text,encoding="utf-8")
    temp.replace(path)


@contextmanager
def single_worker(path):
    stream=path.open("a+b")
    try:
        if os.name=="nt":
            import msvcrt
            if not path.stat().st_size:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise SystemExit("An experiment worker is already running here. Use --status.")
    try:
        yield
    finally:
        stream.close()


def fingerprint(kind,seed,device):
    files=[*sorted((ROOT/"model").glob("*.py")),ROOT/"data_pipeline/food_profile.py",
           ROOT/"gpu/audit_sources.py",ROOT/"gpu/research.py",ROOT/"gpu/requirements.txt",
           ROOT/"requirements.txt",*(ROOT/"data"/n for n in ["nhanes65_model.csv","screening65.csv","food65.csv"])]
    if kind=="audit" and (ROOT/"results/variable_profile.csv").is_file():
        files.append(ROOT/"results/variable_profile.csv")
    from importlib.metadata import version, PackageNotFoundError
    import xgboost
    packages=[sys.version.split()[0],xgboost.__version__]
    for name in ["torch","catboost","tabm","numpy","pandas","scikit-learn"]:
        try:
            packages.append(version(name))
        except PackageNotFoundError:
            packages.append("unknown")
    sha=hashlib.sha256(json.dumps([kind,seed,device,packages]).encode())
    for path in files:
        sha.update(str(path.relative_to(ROOT)).replace(os.sep,"/").encode())
        sha.update(path.read_bytes())
    return sha.hexdigest()[:16]


def update_status(folder, message, details):
    lines=["# MOLAR-OA local research", "",utc(),"",message,""]
    for label, value in details.items():
        lines.append(f"- {label}: {value}")
    write(folder/"CHAT_STATUS.md","\n".join(lines)+"\n")
    print(message,flush=True)


def read_scores(directory):
    with (directory/"development_oof.csv").open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def run_job(folder,kind,seed,device):
    key=f"{kind}-{seed}-{fingerprint(kind,seed,device)}"
    location=folder/key
    location.mkdir(exist_ok=True)
    complete=location/"complete.json"
    if complete.exists():
        return Path(json.loads(complete.read_text())["output"])
    # Interrupted jobs restart only the unfinished job. Completed seeds remain intact.
    from uuid import uuid4
    attempt=location/("attempt-"+uuid4().hex[:8])
    attempt.mkdir()
    update_status(folder,"Running",dict(job=kind,seed=seed,device=device,
                  log=attempt/"console.log",completed_jobs=len(list(folder.glob("*/complete.json")))))
    if kind=="audit":
        from gpu.audit_sources import run
        run(attempt)
    else:
        if kind=="features":
            command=["-m","model.feature_search","--output",str(attempt),"--seed",str(seed)]
        else:
            command=["-m","model.residual_study","--device",device,"--seed",str(seed),"--output-root",str(attempt)]
        with (attempt/"console.log").open("w",encoding="utf-8") as log:
            completed=subprocess.run([sys.executable,"-u",*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(f"{kind} failed. Inspect {attempt/'console.log'}. Restart to retry this job.")
        if kind=="residual":
            attempt=next(attempt.glob("*/development_oof.csv")).parent
        if not read_scores(attempt):
            raise RuntimeError("Missing aggregate scores.")
    write(complete,json.dumps(dict(output=str(attempt.relative_to(folder)),completed=utc())))
    return attempt.relative_to(folder)


def run(folder,device,plan_path):
    plan=json.loads(plan_path.read_text(encoding="utf-8"))
    seeds=plan["seeds"]
    if len(set(seeds))!=len(seeds) or len(seeds)<3 or plan["historical_selection"] is not False:
        raise ValueError("Use at least three distinct seeds and development-only selection.")
    if device=="cuda":
        subprocess.run([sys.executable,str(ROOT/"gpu/check_gpu.py")],cwd=ROOT,check=True)
    run_job(folder,"audit",0,device)
    feature_directory=folder/run_job(folder,"features",seeds[0],device)
    # Use a prespecified practical comparator, regardless of observed rankings.
    comparator=next(r for r in read_scores(feature_directory) if r["inputs"]=="screen" and r["model"]=="catboost")
    rows=[]
    for seed in seeds:
        directory=folder/run_job(folder,"residual",seed,device)
        for record in read_scores(directory):
            rows.append(dict(seed=seed,**record))
    import pandas as pd
    results=pd.DataFrame(rows)
    numeric=["auroc","average_precision","brier"]
    results[numeric]=results[numeric].astype(float)
    results.to_csv(folder/"all_seeds.csv",index=False)
    summary=results.groupby(["inputs","model"])[numeric].agg(["min","median","max"])
    summary.columns=["_".join(c) for c in summary.columns]
    summary=summary.reset_index()
    # This gate describes an exploratory signal. New external outcome labels are required for confirmation.
    summary["screen_pass"]=(summary.auroc_min>=plan["goal_auc"]) & (summary.average_precision_min>=float(comparator["average_precision"])) & (summary.brier_max<=float(comparator["brier"]))
    summary.to_csv(folder/"comparison.csv",index=False)
    phase="Candidate ready for a locked validation protocol" if summary.screen_pass.any() else "Next data hypothesis needed"
    best=summary.sort_values("auroc_median",ascending=False).iloc[0]
    update_status(folder,phase,dict(seeds=seeds,goal_auc=plan["goal_auc"],
                  reference="screen CatBoost (development)",auc_reference=comparator["auroc"],
                  ap_reference=comparator["average_precision"],brier_reference=comparator["brier"],
                  leading_median_auc=f"{best['inputs']} / {best['model']} / {best.auroc_median:.4f}",
                  candidates_passing=int(summary.screen_pass.sum()),historical_scored=False,
                  next="Read GPU_CODEX_HANDOFF.md and the audit/discovery.csv before extending the feature blocks."))
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--root",type=Path,default=DEFAULT)
    parser.add_argument("--plan",type=Path,default=ROOT/"gpu/research_plan.json")
    parser.add_argument("--status",action="store_true")
    args=parser.parse_args()
    folder=args.root.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    if args.status:
        path=folder/"CHAT_STATUS.md"
        print(path.read_text(encoding="utf-8") if path.exists() else "No research job started.")
        raise SystemExit(0)
    with single_worker(folder/"worker.lock"):
        try:
            run(folder,args.device,args.plan)
        except (Exception,KeyboardInterrupt) as error:
            update_status(folder,"Stopped",dict(reason=str(error),resume="Rerun the same command."))
            raise
