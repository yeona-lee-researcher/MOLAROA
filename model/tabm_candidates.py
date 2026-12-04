"""Fit a small TabM neural ensemble and a CatBoost comparator on the same inputs."""
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from rtdl_num_embeddings import PiecewiseLinearEmbeddings
from tabm import TabM
from torch.nn import functional as F

from .features import CATEGORIES, FEATURES

CORE = [name for fields in FEATURES.values() for name in fields]
EXTRA = ["oral_rating", "smoking_days", "cigarettes_per_smoking_day"]


def prepare(train, columns):
    """Fit medians and quantile breakpoints on observed training values only."""
    rules = {"numeric": {}, "categorical": {}}
    for col in columns:
        if col in CATEGORIES:
            rules["categorical"][col] = list(CATEGORIES[col])
            continue
        observed = train[col].notna()
        values = train.loc[observed, col].to_numpy()
        if not len(values):
            rules["numeric"][col] = {"median": 0.0, "bins": [-1.0, 1.0]}
            continue
        order = np.argsort(values, kind="stable")
        weights = train.loc[observed, "weight"].to_numpy()[order]
        percentile = (weights.cumsum() - 0.5 * weights) / weights.sum()
        quantiles = np.interp(np.linspace(0, 1, 9), percentile, values[order])
        median = float(quantiles[4])
        bins = np.unique(quantiles.astype("float32"))
        if len(bins) < 2:
            bins = np.array([median - 1, median + 1])
        rules["numeric"][col] = {"median": median, "bins": bins.tolist()}
    return rules


def transform(frame, rules):
    numeric, discrete = [], []
    for name, rule in rules["numeric"].items():
        values = frame[name]
        numeric.append(values.fillna(rule["median"]).to_numpy())
        discrete.append(values.isna().to_numpy(dtype=int))
    for name, vocabulary in rules["categorical"].items():
        mapping = {value: i + 1 for i, value in enumerate(vocabulary)}
        discrete.append(frame[name].map(mapping).fillna(0).to_numpy(dtype=int))
    return np.column_stack(numeric).astype("float32"), np.column_stack(discrete).astype("int64")


def build_network(rules, task, device):
    bins = [torch.tensor(rule["bins"], dtype=torch.float32) for rule in rules["numeric"].values()]
    categories = [2] * len(bins) + [len(v) + 1 for v in rules["categorical"].values()]
    embeddings = PiecewiseLinearEmbeddings(bins, d_embedding=8, activation=False, version="B")
    model = TabM.make(n_num_features=len(bins), cat_cardinalities=categories,
                      num_embeddings=embeddings, d_out=1 if task == "severe" else 2,
                      arch_type="tabm-mini", k=8, n_blocks=2, d_block=96, dropout=0.25)
    return model.to(device)


def loss_by_person(logits, y, task):
    """Average member losses. For teeth, model P(zero) and the positive conditional mean."""
    targets = y[:, None].expand_as(logits[:, :, 0])
    if task == "severe":
        return F.binary_cross_entropy_with_logits(logits[:, :, 0], targets, reduction="none").mean(1)
    zero = (targets == 0).float()
    zero_loss = F.binary_cross_entropy_with_logits(logits[:, :, 0], zero, reduction="none")
    fraction = ((targets - 1) / 27).clamp(0, 1)
    count_loss = F.binary_cross_entropy_with_logits(logits[:, :, 1], fraction, reduction="none")
    return (zero_loss + (1 - zero) * count_loss).mean(1)


def train_network(train, rules, task, device, seed, log):
    torch.manual_seed(seed)
    model = build_network(rules, task, device)
    numeric, discrete = [torch.as_tensor(x, device=device) for x in transform(train, rules)]
    y = torch.as_tensor(train[task].to_numpy(), dtype=torch.float32, device=device)
    w = torch.as_tensor(train.weight.to_numpy(), dtype=torch.float32, device=device)
    w = w / w.mean()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.003)
    shuffle = torch.Generator().manual_seed(seed)
    for epoch in range(1, 11):
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(train), generator=shuffle).split(256):
            idx = batch.to(device)
            output = model(numeric[idx], discrete[idx])
            losses = loss_by_person(output, y[idx], task) * w[idx]
            optimizer.zero_grad()
            losses.mean().backward()
            optimizer.step()
            total += losses.detach().sum()
        log(epoch, float(total.cpu()) / len(train))
    return model.eval()


@torch.no_grad()
def network_prediction(net, frame, rules, task, device):
    arrays = transform(frame, rules)
    batches = []
    for offset in range(0, len(frame), 512):
        inputs = [torch.as_tensor(x[offset:offset+512], device=device) for x in arrays]
        p = net(*inputs).sigmoid()
        if task == "severe":
            pred = p[:, :, 0].mean(1)[:, None]
        else:
            p_zero = p[:, :, 0]
            conditional = 1 + 27 * p[:, :, 1]
            pred = torch.stack([(conditional * (1 - p_zero)).mean(1), p_zero.mean(1)], dim=1)
        batches.append(pred.cpu().numpy())
    return np.concatenate(batches)


def tree_frame(frame, columns):
    result = frame[columns].copy()
    for name in set(columns).intersection(CATEGORIES):
        result[name] = result[name].astype("Int64").astype("string").fillna("Missing").astype(str)
    return result


def train_trees(frame, columns, task, seed):
    x = tree_frame(frame, columns)
    w = frame.weight / frame.weight.mean()
    params = dict(iterations=400, depth=4, learning_rate=0.04, l2_leaf_reg=10,
                  random_seed=seed, verbose=False, thread_count=2, allow_writing_files=False,
                  cat_features=[c for c in columns if c in CATEGORIES])
    classifier = CatBoostClassifier(**params)
    if task == "severe":
        classifier.fit(x, frame.severe, sample_weight=w)
        return [classifier]
    classifier.fit(x, frame.retained.eq(0).astype(int), sample_weight=w)
    positive = frame.retained.gt(0)
    regressor = CatBoostRegressor(**params)
    regressor.fit(x[positive], frame.loc[positive, "retained"], sample_weight=w[positive])
    return [classifier, regressor]


def tree_prediction(trees, frame, columns):
    x = tree_frame(frame, columns)
    probability = trees[0].predict_proba(x)[:, 1]
    if len(trees) == 1:
        return probability[:, None]
    positive_count = trees[1].predict(x).clip(1, 28)
    return np.column_stack([(1 - probability) * positive_count, probability])
