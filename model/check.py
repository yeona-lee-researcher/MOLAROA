"""Quick self-check for token construction, attention masking and both losses.

Run python -m model.check from the project root. Uses tiny constructed examples.
"""
import numpy as np
import pandas as pd
import torch

from .attention import OralHealthModel, multitask_loss
from .features import FEATURES, ModalityEncoder


def run_checks():
    frame = pd.DataFrame({col: [np.nan, np.nan, np.nan] for cols in FEATURES.values() for col in cols})
    frame["age"] = [65.0, 70, 80]
    frame["kcal"] = [1800.0, 1900, np.nan]
    frame["bmi"] = [22.0, np.nan, 26.0]
    encoder = ModalityEncoder().fit(frame.iloc[:2])
    vectors, available = encoder.transform(frame)
    assert encoder.center["age"] == 67.5
    assert available.tolist() == [[True, True, True], [True, True, False], [True, False, True]]
    shared = ModalityEncoder("shared").fit(frame.iloc[:2])
    assert not shared.transform(frame)[1][:, 1:].any()
    sizes = {name: block.shape[1] for name, block in vectors.items()}

    torch.manual_seed(12)
    net = OralHealthModel(sizes)
    x = {name: torch.tensor(value) for name, value in vectors.items()}
    valid = torch.tensor(available)
    pd_logits, tooth_log_prob, attention = net(x, valid)
    assert pd_logits.shape == (3, 3)
    assert attention.shape == (3, 4, 4, 4)
    assert torch.allclose(attention.sum(-1), torch.ones_like(attention[..., 0]), atol=1e-6)
    # Third person's diet is structurally missing. A spurious value there must have no effect.
    x["diet"][2] += 1000
    new_pd, new_teeth, _ = net(x, valid)
    assert torch.allclose(pd_logits[2], new_pd[2])
    assert torch.allclose(tooth_log_prob[2], new_teeth[2])
    assert torch.count_nonzero(attention[2, :, :, 2]) == 0
    distribution = tooth_log_prob.exp()
    assert torch.allclose(distribution.sum(1), torch.ones(3), atol=1e-6)
    assert torch.allclose(distribution[:, 1:].sum(1), 1 - distribution[:, 0], atol=1e-6)
    expected = distribution @ torch.arange(29, dtype=torch.float32)
    assert ((expected >= 0) & (expected <= 28)).all()

    # Two labelled rows in each task; missing targets differ by person.
    pd_labels = torch.tensor([2.0, 0.0, float("nan")])
    teeth = torch.tensor([float("nan"), 0.0, 28.0])
    weights = torch.tensor([1.0, 2.0, 4.0])
    denominators = torch.tensor([3.0, 6.0])
    loss = multitask_loss(pd_logits, tooth_log_prob, pd_labels, teeth, weights, denominators, 1.0)
    log_pd = pd_logits.log_softmax(1)
    hand_pd = -(log_pd[0, 2] + 2 * log_pd[1, 0]) / 3
    hand_teeth = -(2 * tooth_log_prob[1, 0] + 4 * tooth_log_prob[2, 28]) / 6
    assert torch.allclose(loss, hand_pd + hand_teeth, atol=1e-6)
    grads = torch.autograd.grad(loss, [pd_logits, tooth_log_prob])
    assert torch.count_nonzero(grads[0][2]) == 0
    assert torch.count_nonzero(grads[1][0]) == 0
    # If every modality is absent, the patient token alone is still valid.
    missing = torch.zeros_like(valid)
    pd_only_prior, count_prior, _ = net(x, missing)
    assert pd_only_prior.isfinite().all() and count_prior.isfinite().all()
    print("PASS · train-only scaling, source masks, four heads, clinical classes, hurdle, weighted gradients")


if __name__ == "__main__":
    run_checks()
