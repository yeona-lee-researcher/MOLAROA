"""After the core experiment, test which kinds of intake information the neural candidate needs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from gpu.research import write
from gpu.neural.cohorts import ROOT,plan,prepare
from gpu.neural.study import one_arm,status

# Age and sex remain available in every view. Dropping a block removes its missingness signals too.
BLOCKS={
    "severe65":{"oral_self_report":["oral_rating"],"smoking":["ever_smoked","smoking_days","cigarettes_per_smoking_day"],
                "exam_lab":["bmi","hba1c"],"diet":["kcal","fiber_g","sugar_g","protein_g","food_items","food_groups"]},
    "teeth65":{"oral_self_report":["oral_rating"],"smoking":["ever_smoked","smoking_days","cigarettes_per_smoking_day"],
               "exam_lab":["bmi","hba1c"],"diet":["kcal","fiber_g","sugar_g","protein_g","food_items","food_groups"]},
    "strict65":{"oral_self_report":["OHQ835","OHQ850","OHQ855","OHQ860","floss_cat","rinse_cat","OHQ845","OHQ865","OHQ870","OHQ875"],
                "smoking":["smoking_status","SMD641","SMD650","SMD057","SMQ050_years"],
                "economic_access":["education","poverty_level","employment","insurance_type","Food_Insecure","food_exp_per_capita","INDFMPIR"]}}


def run(dest,root,device):
    import hashlib
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    scores=pd.read_csv(dest/"scores.csv")
    out=dest/("data_blocks_"+digest)
    out.mkdir(exist_ok=True)
    rows=[]
    for track in BLOCKS:
        f,fields=prepare(track)
        g=scores[scores.track==track]
        task="retained" if track=="teeth65" else "severe"
        metric="mae" if task=="retained" else "auroc"
        # Lock one mini training pool before dropping a field block. All results here are exploratory.
        options=["mini_pwl","mini_with_younger","mini_with_identified"]
        eligible=g[g.model.isin(options)].groupby("model")[metric].agg(["median","count"])
        eligible=eligible[eligible["count"]>=3]
        if eligible.empty:
            continue
        anchor=eligible["median"].idxmin() if task=="retained" else eligible["median"].idxmax()
        spec=next(s for s in plan(track) if s["name"]==anchor)
        for block,removed in BLOCKS[track].items():
            reduced={k:[n for n in fields[k] if n not in removed] for k in ["numeric","categorical","base"]}
            for seed in [771,772,773]:
                folder=out/track/(anchor+"_no_"+block)/str(seed)
                folder.mkdir(parents=True,exist_ok=True)
                path=folder/"score.json"
                if not path.exists():
                    score=one_arm(f,reduced,spec,seed,task,device,folder,root)
                    base=float(g[(g.model==anchor)&(g.seed==seed)].iloc[0][metric])
                    write(path,json.dumps(dict(track=track,anchor=anchor,omitted=block,seed=seed,
                                               metric=metric,anchor_score=base,score_after_removal=score[metric],
                                               difference=score[metric]-base,**score)))
                rows.append(json.loads(path.read_text()))
            write(out/"data_ablation.csv",pd.DataFrame(rows).to_csv(index=False))
    return out
