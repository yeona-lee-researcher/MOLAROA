"""New comparators fitted only on the people assigned to a training fold."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import SplineTransformer
from torch import nn

from gpu.neural.networks import encode
from gpu.neural.train_fold import atomic_torch
from model.tabm_candidates import loss_by_person


def design_matrix(train, test, rules, model):
    """Share the existing encoder. A missingness flag never receives a spline."""
    x_train, c_train = encode(train, rules)
    x_test, c_test = encode(test, rules)
    train_parts = [x_train]
    test_parts = [x_test]
    for col, levels in enumerate(rules["categories"].values()):
        codes = np.arange(len(levels) + 2)
        train_parts.append(c_train[:, col, None] == codes)
        test_parts.append(c_test[:, col, None] == codes)
    if model in ("spline", "age_interaction"):
        for col in range(len(rules["numeric"])):
            values = x_train[:, col]
            # Quantile knots are learned in training. Deduplicate heaped values.
            knots = np.unique(np.quantile(values, [0, .25, .5, .75, 1]))
            if knots.size < 3:
                continue
            smoother = SplineTransformer(knots=knots[:, None], degree=2, include_bias=False)
            train_parts.append(smoother.fit_transform(values[:, None]))
            test_parts.append(smoother.transform(x_test[:, col, None]))
    a = np.column_stack(train_parts).astype("float32")
    b = np.column_stack(test_parts).astype("float32")
    if model == "age_interaction" and train.age.ge(65).nunique() == 2:
        # Smaller interaction columns give deviations a stronger ridge penalty.
        a = np.column_stack([a, .35 * a * train.age.ge(65).to_numpy()[:, None]])
        b = np.column_stack([b, .35 * b * test.age.ge(65).to_numpy()[:, None]])
    return a, b


def linear_model(train, test, weights, rules, model, task):
    x, v = design_matrix(train, test, rules, model)
    y = train.y.to_numpy()
    w = weights / weights.mean()
    fit = LogisticRegression(C=.25, solver="lbfgs", max_iter=500)
    event = y if task == "severe" else y == 0
    fit.fit(x, event, sample_weight=w)
    probability = fit.predict_proba(v)[:, 1]
    if task == "severe":
        return probability, np.full(len(test), np.nan)
    keep = y > 0
    positive = Ridge(alpha=4., solver="lsqr")
    positive.fit(x[keep], y[keep], sample_weight=w[keep])
    return (1 - probability) * positive.predict(v).clip(1, 28), probability


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.update = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                    nn.ReLU(), nn.Dropout(.25), nn.Linear(width, width))

    def forward(self, x):
        return x + self.update(x)


class ResidualMLP(nn.Module):
    def __init__(self, columns, outputs):
        super().__init__()
        width = 64
        self.encode = nn.Linear(columns, width)
        self.blocks = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.output = nn.Linear(width, outputs)

    def forward(self, x):
        return self.output(self.blocks(self.encode(x))).unsqueeze(1)


def residual_model(train, test, weights, rules, task, seed, device, folder, progress):
    torch.manual_seed(seed)
    a, b = design_matrix(train, test, rules, "linear")
    x = torch.as_tensor(a, device=device)
    v = torch.as_tensor(b, device=device)
    y = torch.as_tensor(train.y.to_numpy(), dtype=torch.float32, device=device)
    w = torch.as_tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    model = ResidualMLP(x.shape[1], 1 if task == "severe" else 2).to(device)
    event = y if task == "severe" else (y == 0).float()
    priors = [(w * event).sum() / w.sum()]
    if task == "retained":
        keep = y > 0
        priors.append((w[keep] * ((y[keep] - 1) / 27)).sum() / w[keep].sum())
    with torch.no_grad():
        model.output.bias.copy_(torch.stack(priors).clamp(1e-5, 1-1e-5).logit())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.003)
    checkpoint = folder / "training.pt"
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["gpu_rng"])
        start = saved["epoch"]
    for epoch in range(start + 1, 11):
        model.train()
        for idx in torch.randperm(len(x), device=device).split(256):
            loss = (w[idx] * loss_by_person(model(x[idx]), y[idx], task)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        atomic_torch(checkpoint, dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state() if device == "cuda" else None))
        progress(epoch)
    model.eval()
    with torch.no_grad():
        values = torch.cat([model(chunk)[:, 0].sigmoid() for chunk in v.split(512)]).cpu().numpy()
    if task == "severe":
        return values[:, 0], np.full(len(v), np.nan)
    p_zero = values[:, 0]
    return (1 - p_zero) * (1 + 27 * values[:, 1]), p_zero
