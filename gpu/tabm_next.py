"""Select the next untested neural contrast locally and run it on development PSUs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import pandas as pd

from gpu.next_hypothesis import codex_binary
from gpu.neural.cohorts import plan,prepare
from gpu.neural.study import one_arm,status
from gpu.research import write

# Named, testable changes. A model-generated string can select a name, never a command.
OPTIONS={
    "strict_full_transfer":("strict65","full_tabm",{"pool":"expanded"},"mini_with_identified"),
    "strict_mlp_transfer":("strict65","mlp_pwl",{"pool":"expanded"},"mini_with_identified"),
    "strict_attention_transfer":("strict65","attention_pwl",{"pool":"expanded"},"mini_with_identified"),
    "strict_mini_long_transfer":("strict65","mini_pwl",{"pool":"expanded","epochs":20},"mini_with_identified"),
    "severe_no_pwl_long":("severe65","mini_scalar",{"epochs":20},"mini_e20"),
    "teeth_no_pwl_long":("teeth65","mini_scalar",{"epochs":20},"mini_e20"),
}


def choose(choices,aggregate,cli):
    if not cli:
        return choices[0],"registered order"
    env={k:v for k,v in os.environ.items() if k not in ("OPENAI_API_KEY","CODEX_API_KEY","OPENAI_BASE_URL")}
    try:
        auth=subprocess.run([cli,"login","status"],env=env,capture_output=True,text=True,timeout=20)
        if auth.returncode or "chatgpt" not in (auth.stdout+auth.stderr).lower():
            return choices[0],"registered order: ChatGPT login unavailable"
        schema=dict(type="object",properties={"choice":{"type":"string","enum":choices},
                    "reason":{"type":"string"}},required=["choice","reason"],additionalProperties=False)
        prompt=("Select the next controlled neural ablation for older-adult oral health. Use development summaries only. "
                "Give a one-sentence mechanism. No external calls or edits. Choices: "+json.dumps(choices)+"\n"+aggregate)
        with tempfile.TemporaryDirectory() as td:
            tmp=Path(td)
            (tmp/"schema.json").write_text(json.dumps(schema),encoding="utf-8")
            process=subprocess.run([cli,"exec","--skip-git-repo-check","--sandbox","read-only","--output-schema",
                                    "schema.json","-o","choice.json","-"],cwd=tmp,input=prompt,capture_output=True,
                                    text=True,encoding="utf-8",errors="replace",env=env,timeout=150)
            if not process.returncode:
                item=json.loads((tmp/"choice.json").read_text(encoding="utf-8"))
                if item["choice"] in choices and isinstance(item["reason"],str):
                    return item["choice"],"Codex: "+item["reason"][:500]
    except (OSError,ValueError,subprocess.SubprocessError):
        pass
    return choices[0],"registered order: local Codex suggestion unavailable"


def run(dest,root,device):
    signature=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    out=dest/("next_neural_"+signature)
    out.mkdir(exist_ok=True)
    selection_file=out/"queue.json"
    queue=json.loads(selection_file.read_text()) if selection_file.exists() else []
    baseline=pd.read_csv(dest/"scores.csv")
    primary=baseline.groupby(["track","model"])[["auroc","ap","brier","mae"]].median().round(4)
    cli=None if os.environ.get("MOLAR_CODEX_ORDER")=="registered" else codex_binary()
    complete=[]
    while len(complete)<len(OPTIONS):
        if len(queue)==len(complete):
            remaining=[k for k in OPTIONS if k not in complete]
            summary=primary.to_string()
            if (out/"results.csv").exists():
                extra=pd.read_csv(out/"results.csv").groupby("candidate").comparison_delta.median().round(4)
                summary+="\nCompleted follow-up contrasts: "+extra.to_string()
            name,reason=choose(remaining,summary,cli)
            queue.append(dict(name=name,reason=reason))
            write(selection_file,json.dumps(queue,ensure_ascii=False,indent=2))
        name=queue[len(complete)]["name"]
        track,base,change,reference=OPTIONS[name]
        f,fields=prepare(track)
        task="retained" if track=="teeth65" else "severe"
        metric="mae" if task=="retained" else "auroc"
        spec=dict(next(s for s in plan(track) if s["name"]==base),**change)
        spec["name"]=name
        for seed in [771,772,773]:
            folder=out/track/name/str(seed)
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/"score.json"
            if path.exists():
                continue
            score=one_arm(f,fields,spec,seed,task,device,folder,root)
            ref=baseline[(baseline.track==track)&(baseline.model==reference)&(baseline.seed==seed)].iloc[0]
            write(path,json.dumps(dict(candidate=name,track=track,seed=seed,reference=reference,
                        comparison_delta=score[metric]-ref[metric],**score)))
        complete.append(name)
        records=[json.loads(p.read_text()) for p in out.glob("*/*/*/score.json")]
        scored=pd.DataFrame(records)
        scored["development_gate"]=False
        for candidate,series in scored.groupby("candidate"):
            track=OPTIONS[candidate][0]
            ref_name="catboost_expanded" if OPTIONS[candidate][2].get("pool")=="expanded" else "catboost"
            matched=series.merge(baseline[(baseline.track==track)&(baseline.model==ref_name)],on="seed",suffixes=("","_ref"))
            if set(matched.seed)=={771,772,773}:
                passed=((matched.mae<matched.mae_ref)&(matched.zero_brier<=matched.zero_brier_ref)).all() if track=="teeth65" else ((matched.auroc>=.82)&(matched.ap>=matched.ap_ref)&(matched.brier<=matched.brier_ref)).all()
                scored.loc[scored.candidate.eq(candidate),"development_gate"]=bool(passed)
        write(out/"results.csv",scored.to_csv(index=False))
    return out
