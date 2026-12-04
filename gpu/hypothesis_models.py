"""Development-only data hypotheses and a permutation-invariant food-group encoder."""
import numpy as np
import torch
from scipy.special import expit, logit
from torch import nn
from torch.nn import functional as F

from data_pipeline.food_profile import FOOD
from model.features import FEATURES
from model.residual import FieldEncoder, neural_scores
from model.residual_study import folds, measures
from model.tabm_candidates import CORE, EXTRA, train_trees, tree_prediction

ARMS = {"intake":{"catboost","attention"}, "smoking":{"catboost","attention"},
        "composition":{"catboost","attention"}, "set":{"deepsets","context_mlp"}}


def prepare(frame, recipe):
    frame = frame.copy()
    columns = CORE + EXTRA
    if recipe == "intake":
        columns = FEATURES["survey"] + EXTRA
    elif recipe == "smoking":
        # Never smoked 100 lifetime cigarettes is the NHANES screen, not lifetime abstinence.
        # This is an explicit sensitivity analysis for skipped quantity among those screened out.
        for field in EXTRA[1:]:
            missing = frame[field].isna() & frame.ever_smoked.eq(0)
            frame[field+"_screened_out"] = missing.astype(int)
            frame.loc[missing,field] = 0
            columns = columns+[field+"_screened_out"]
    elif recipe == "composition":
        total=frame[FOOD].sum(axis=1,min_count=len(FOOD))
        for field in FOOD:
            frame[field+"_share"]=frame[field]/total.where(total.gt(0))
        columns=columns+[c+"_share" for c in FOOD]
    return frame,columns


class FoodGroupModel(nn.Module):
    def __init__(self, context_width, use_food):
        super().__init__()
        self.use_food=use_food
        self.context=nn.Sequential(nn.Linear(context_width,24),nn.GELU())
        self.group=nn.Embedding(9,8)
        self.message=nn.Sequential(nn.Linear(9,16),nn.GELU(),nn.Linear(16,16))
        self.out=nn.Sequential(nn.Linear(41 if use_food else 24,24),nn.GELU(),nn.Dropout(.1),nn.Linear(24,1))

    def forward(self,x,grams,ids,available):
        context=self.context(x)
        if self.use_food:
            identity=self.group(ids).expand(len(x),-1,-1)
            amount=torch.log1p(grams).unsqueeze(-1)
            each=self.message(torch.cat([identity,amount],dim=-1))
            # Which group an amount belongs to matters. The arbitrary ordering of the nine pairs does not.
            summary=each.mean(dim=1)*available
            context=torch.cat([context,summary,available],dim=1)
        return self.out(context).squeeze(1)


def food_predict(train,target,cols,use_food,device,seed):
    torch.manual_seed(seed)
    encoder=FieldEncoder(train,cols)
    def tensors(frame):
        x=torch.tensor(encoder.transform(frame),device=device)
        grams=torch.tensor(frame[FOOD].fillna(0).to_numpy(),dtype=torch.float32,device=device)
        available=torch.tensor(frame[FOOD].notna().all(axis=1).to_numpy(),device=device).float()[:,None]
        return x,grams,available
    x,grams,available=tensors(train)
    ids=torch.arange(9,device=device)
    model=FoodGroupModel(x.shape[1],use_food).to(device)
    weights=torch.tensor((train.weight/train.weight.mean()).to_numpy(),dtype=torch.float32,device=device)
    y=torch.tensor(train.severe.to_numpy(),dtype=torch.float32,device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    shuffle=torch.Generator().manual_seed(seed)
    for _ in range(16):
        for batch in torch.randperm(len(train),generator=shuffle).split(128):
            batch=batch.to(device)
            z=model(x[batch],grams[batch],ids,available[batch])
            loss=(F.binary_cross_entropy_with_logits(z,y[batch],reduction="none")*weights[batch]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        x,grams,available=tensors(target)
        p=model(x,grams,ids,available).sigmoid()
        if use_food:
            reverse=ids.flip(0)
            torch.testing.assert_close(p,model(x,grams[:,reverse],reverse,available).sigmoid(),atol=2e-6,rtol=2e-5)
        return p.cpu().numpy()


def evaluate(people,recipe,arm,seed,device):
    if arm not in ARMS.get(recipe,set()):
        raise ValueError("Unknown data recipe / model pair")
    frame,cols=prepare(people,recipe)
    p=np.full(len(frame),np.nan)
    for i,(train,test) in enumerate(folds(frame)):
        a,b=frame.iloc[train],frame.iloc[test]
        if arm=="catboost":
            p[test]=tree_prediction(train_trees(a,cols,"severe",seed+i),b,cols)[:,0]
        elif arm=="attention":
            prior=logit(np.average(a.severe,weights=a.weight))
            p[test]=expit(neural_scores(a,b,cols,np.full(len(a),prior,dtype="float32"),
                 np.full(len(b),prior,dtype="float32"),True,device,seed+i))
        else:
            p[test]=food_predict(a,b,cols,arm=="deepsets",device,seed+i)
    assert np.isfinite(p).all()
    return dict(zip(["auroc","average_precision","brier"],measures(frame.severe.to_numpy(),p,frame.weight.to_numpy())))
