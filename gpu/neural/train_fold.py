"""A resumable fit on one training fold, followed by predictions for held-out respondents."""
import os
from pathlib import Path
import numpy as np
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from xgboost import XGBClassifier, XGBRegressor
from torch.nn import functional as F
from model.tabm_candidates import loss_by_person
from .networks import build,encode


def atomic_torch(path,state):
    temp=path.with_suffix(".partial")
    torch.save(state,temp)
    os.replace(temp,path)


def neural(train,test,weights,rules,spec,task,seed,device,folder,progress):
    torch.manual_seed(seed)
    outputs=2 if task=="retained" else 1
    net=build(rules,spec["family"],spec["embed"],outputs,device)
    y=torch.tensor(train.y.to_numpy(),dtype=torch.float32,device=device)
    w=torch.tensor(weights/weights.mean(),dtype=torch.float32,device=device)
    x,c=[torch.as_tensor(v,device=device) for v in encode(train,rules)]
    target=train.y.to_numpy()
    if spec["prior"]:
        prevalence=np.average(target if task=="severe" else target==0,weights=weights)
        starts=[prevalence]
        if task=="retained":
            mask=target>0
            starts.append(np.average((target[mask]-1)/27,weights=weights[mask]))
        values=np.clip(starts,1e-5,1-1e-5)
        with torch.no_grad():
            net.output.bias.copy_(torch.as_tensor(np.log(values/(1-values)),device=device).expand_as(net.output.bias))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.003)
    ckpt=folder/"training.pt"
    epoch=0
    if ckpt.exists():
        saved=torch.load(ckpt,map_location="cpu",weights_only=True)
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        if device=="cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        epoch=saved["epoch"]
    for epoch in range(epoch+1,spec["epochs"]+1):
        net.train()
        loss_sum=0.
        for batch in torch.randperm(len(train),device=device).split(256):
            prediction=net(x[batch],c[batch])
            loss=(loss_by_person(prediction,y[batch],task)*w[batch]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if spec["clip"]:
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            loss_sum+=loss.detach().item()*len(batch)
        atomic_torch(ckpt,dict(epoch=epoch,model=net.state_dict(),optimizer=optimizer.state_dict(),
                    cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None))
        progress(epoch,loss_sum/len(train))
    net.eval()
    x,c=[torch.as_tensor(v,device=device) for v in encode(test,rules)]
    with torch.no_grad():
        members=torch.cat([net(x[i:i+256],c[i:i+256]).sigmoid().cpu() for i in range(0,len(x),256)]).numpy()
    if task=="severe":
        pred=members[:,:,0]
        zero=np.full(len(test),np.nan)
    else:
        pred=(1-members[:,:,0])*(1+27*members[:,:,1])
        zero=members[:,:,0].mean(1)
    return pred,zero,sum(p.numel() for p in net.parameters())


def trees(train,test,weights,rules,family,task,seed,folder):
    # Match fields, missingness and folds. Use native category splits for CatBoost.
    import pandas as pd
    x,c=encode(train,rules)
    vx,vc=encode(test,rules)
    if family=="catboost":
        def table(numbers,categories):
            parts=pd.DataFrame(numbers)
            for j in range(categories.shape[1]):
                parts[numbers.shape[1]+j]=categories[:,j].astype(str)
            parts.columns=parts.columns.astype(str)
            return parts
        predictors,assessment=table(x,c),table(vx,vc)
        params=dict(iterations=400,depth=4,learning_rate=.04,l2_leaf_reg=10,random_seed=seed,thread_count=2,
                    verbose=False,allow_writing_files=False,cat_features=list(range(x.shape[1],x.shape[1]+c.shape[1])))
        clf,reg=CatBoostClassifier(**params),CatBoostRegressor(**params)
    else:
        def table(numbers,categories):
            parts=[numbers]
            for i,v in enumerate(rules["categories"].values()):
                parts.append(categories[:,i,None]==np.arange(len(v)+2))
            return np.column_stack(parts).astype("float32")
        predictors,assessment=table(x,c),table(vx,vc)
        params=dict(n_estimators=200,max_depth=3,learning_rate=.04,min_child_weight=5,reg_lambda=5,n_jobs=2,
                    tree_method="hist",random_state=seed)
        clf,reg=XGBClassifier(**params),XGBRegressor(**params)
    y=train.y.to_numpy()
    w=weights/weights.mean()
    clf.fit(predictors,y if task=="severe" else (y==0).astype(int),sample_weight=w)
    file_suffix=".cbm" if family=="catboost" else ".json"
    clf.save_model(str(folder/("classifier"+file_suffix)))
    p=clf.predict_proba(assessment)[:,1]
    if task=="severe":
        return p[:,None],np.full(len(test),np.nan),0
    positive=y>0
    reg.fit(predictors[positive],y[positive],sample_weight=w[positive])
    reg.save_model(str(folder/("positive_count"+file_suffix)))
    return ((1-p)*reg.predict(assessment).clip(1,28))[:,None],p,0
