"""Comparable tabular predictors. Every forward pass returns [person, member, outcome]."""
import numpy as np
import pandas as pd
import torch
from rtdl_num_embeddings import PiecewiseLinearEmbeddings
from tabm import TabM
from torch import nn
from torch.nn import functional as F


def numeric_values(frame, name):
    x=pd.to_numeric(frame[name],errors="raise").to_numpy(dtype=float)
    if name=="food_exp_per_capita":
        x=np.log1p(x)
    return x


def bin_edges(values, weights):
    unique, index=np.unique(values,return_inverse=True)
    if len(unique)==1:
        center=float(unique[0])
        return [center-1,center+1]
    if len(unique)<=9:
        return unique.tolist()
    mass=np.bincount(index,weights=weights)
    cdf=np.cumsum(mass)/mass.sum()
    indices=np.searchsorted(cdf,np.linspace(0,1,9)).clip(0,len(unique)-1)
    return np.unique(np.r_[unique[0],unique[indices],unique[-1]]).tolist()


def fit_encoder(frame, numeric, categorical, weights):
    rules={"numeric":{},"categories":{},"bins":[]}
    weights=np.asarray(weights,dtype=float)
    for name in numeric:
        values=numeric_values(frame,name)
        valid=np.isfinite(values)
        if valid.any():
            ordered=np.argsort(values[valid],kind="stable")
            mass=weights[valid][ordered].cumsum()
            median=float(values[valid][ordered][np.searchsorted(mass,mass[-1]/2)])
        else:
            median=0.
        filled=np.where(valid,values,median)
        mean=float(np.average(filled,weights=weights))
        sd=float(np.sqrt(np.average((filled-mean)**2,weights=weights)))
        rules["numeric"][name]=[median,mean,sd if sd>1e-8 else 1.]
    for name in categorical:
        rules["categories"][name]=sorted(frame[name].dropna().astype(str).unique().tolist())
    x,_=encode(frame,rules)
    rules["bins"]=[bin_edges(c,weights) for c in x.T]
    return rules


def encode(frame,rules):
    values,masks,codes=[],[],[]
    for name,(median,mean,sd) in rules["numeric"].items():
        x=numeric_values(frame,name)
        valid=np.isfinite(x)
        values.append((np.where(valid,x,median)-mean)/sd)
        masks.append(~valid)
    for name,levels in rules["categories"].items():
        raw=frame[name].astype("string")
        code=raw.map({v:i+2 for i,v in enumerate(levels)}).fillna(1)
        codes.append(code.where(raw.notna(),0).to_numpy(dtype=np.int64))
    return np.column_stack(values+masks).astype("float32"),np.column_stack(codes)


class SingleNetwork(nn.Module):
    def __init__(self, rules, embeddings, out, attention):
        super().__init__()
        self.embeddings=embeddings
        self.attention=attention
        self.cardinalities=[len(levels)+2 for levels in rules["categories"].values()]
        number_width=8 if embeddings is not None else 1
        widths=[number_width]*len(rules["bins"])+self.cardinalities
        if attention:
            self.projections=nn.ModuleList(nn.Linear(n,24) for n in widths)
            self.patient=nn.Parameter(torch.zeros(1,1,24))
            self.body=nn.TransformerEncoderLayer(24,4,48,dropout=.25,batch_first=True,norm_first=True)
            hidden=24
        else:
            self.body=nn.Sequential(nn.Linear(sum(widths),96),nn.ReLU(),nn.Dropout(.25),
                                    nn.Linear(96,96),nn.ReLU(),nn.Dropout(.25))
            hidden=96
        self.output=nn.Linear(hidden,out)

    def forward(self,numbers,categories):
        numeric=self.embeddings(numbers) if self.embeddings is not None else numbers.unsqueeze(-1)
        fields=list(numeric.unbind(1))
        for i,n in enumerate(self.cardinalities):
            fields.append(F.one_hot(categories[:,i],n).float())
        if self.attention:
            tokens=torch.stack([layer(x) for layer,x in zip(self.projections,fields)],dim=1)
            patient=self.patient.expand(len(numbers),-1,-1)
            value=self.body(torch.cat([patient,tokens],dim=1))[:,0]
        else:
            value=self.body(torch.cat(fields,dim=1))
        return self.output(value).unsqueeze(1)


def build(rules,family,embed,out,device):
    embeddings=None
    if embed:
        boundaries=[torch.tensor(edge,dtype=torch.float32) for edge in rules["bins"]]
        embeddings=PiecewiseLinearEmbeddings(boundaries,8,activation=False,version="B")
    if family in ("mini","full"):
        cards=[len(levels)+2 for levels in rules["categories"].values()]
        net=TabM.make(n_num_features=len(rules["bins"]),cat_cardinalities=cards,num_embeddings=embeddings,
                      arch_type="tabm-mini" if family=="mini" else "tabm",k=8,n_blocks=2,d_block=96,
                      dropout=.25,d_out=out,activation="ReLU",start_scaling_init="normal")
    else:
        net=SingleNetwork(rules,embeddings,out,attention=family=="attention")
    return net.to(device)
