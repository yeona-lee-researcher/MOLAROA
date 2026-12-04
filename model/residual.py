"""Fit a compact neural correction on frozen, cross-fitted XGBoost log odds."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from xgboost import XGBClassifier

from .features import CATEGORIES


class FieldEncoder:
    """Fit numeric centers and scales only on the respondents used to train this fold."""

    def __init__(self, train, columns):
        self.rules = {}
        self.widths = []
        for name in columns:
            if name in CATEGORIES:
                self.rules[name] = None
                self.widths.append(len(CATEGORIES[name]) + 1)
            else:
                observed = train[name].dropna()
                median = float(observed.median()) if len(observed) else 0.0
                scale = float(observed.std(ddof=0)) if len(observed) else 1.0
                self.rules[name] = (median, max(scale, 1e-6))
                self.widths.append(2)

    def transform(self, frame):
        features = []
        for name, rule in self.rules.items():
            values = frame[name]
            if rule is None:
                features.extend(values.eq(level) for level in CATEGORIES[name])
                features.append(~values.isin(CATEGORIES[name]))
            else:
                center, scale = rule
                features.append(((values.fillna(center) - center) / scale).clip(-8, 8))
                features.append(values.isna())
        return np.column_stack(features).astype("float32")


def tree_scores(train, target, columns, seed):
    encoder = FieldEncoder(train, columns)
    tree = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.04,
                         min_child_weight=5, reg_lambda=5, subsample=1, colsample_bytree=1,
                         tree_method="hist", device="cpu", random_state=seed, n_jobs=2)
    tree.fit(encoder.transform(train), train.severe, sample_weight=train.weight / train.weight.mean())
    scores = tree.predict(encoder.transform(target), output_margin=True)
    return scores.astype("float32")


class LogOddsCorrection(nn.Module):
    """Output one correction per person. A zero-initialized readout preserves the offset."""

    def __init__(self, widths, attention):
        super().__init__()
        width = 24
        self.widths = widths
        self.attention = attention
        if attention:
            self.project = nn.ModuleList(nn.Linear(size, width) for size in widths)
            self.patient = nn.Parameter(torch.zeros(1, 1, width))
            self.encoder = nn.TransformerEncoderLayer(width, 4, 48, dropout=0.1,
                                                      batch_first=True, norm_first=True,
                                                      activation="gelu")
        else:
            self.encoder = nn.Sequential(nn.Linear(sum(widths), width), nn.GELU(),
                                         nn.Dropout(0.1), nn.Linear(width, width), nn.GELU())
        self.readout = nn.Linear(width, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x):
        if self.attention:
            fields = torch.split(x, self.widths, dim=1)
            tokens = torch.stack([layer(field) for layer, field in zip(self.project, fields)], dim=1)
            patient = self.patient.expand(len(x), -1, -1)
            representation = self.encoder(torch.cat([patient, tokens], dim=1))[:, 0]
        else:
            representation = self.encoder(x)
        return self.readout(representation).squeeze(1)


def neural_scores(train, target, columns, train_offset, target_offset, attention, device, seed):
    torch.manual_seed(seed)
    encoder = FieldEncoder(train, columns)
    net = LogOddsCorrection(encoder.widths, attention).to(device)
    x = torch.tensor(encoder.transform(train), device=device)
    offset = torch.tensor(train_offset, device=device)
    labels = torch.tensor(train.severe.to_numpy(), dtype=torch.float32, device=device)
    weights = torch.tensor((train.weight / train.weight.mean()).to_numpy(), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    shuffle = torch.Generator().manual_seed(seed)
    for _ in range(12):
        for indices in torch.randperm(len(x), generator=shuffle).split(128):
            batch = indices.to(device)
            delta = net(x[batch])
            likelihood = F.binary_cross_entropy_with_logits(offset[batch] + delta, labels[batch], reduction="none")
            loss = (weights[batch] * likelihood).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    net.eval()
    with torch.no_grad():
        inputs = torch.tensor(encoder.transform(target), device=device)
        change = torch.cat([net(batch) for batch in inputs.split(256)]).cpu().numpy()
    return target_offset + change
