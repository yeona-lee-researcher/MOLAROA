"""Three modality tokens + a patient token; three periodontal classes and a hurdle distribution on retained teeth."""
import torch
from torch import nn
from torch.nn import functional as F


class AttentionBlock(nn.Module):
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.before_attention = nn.LayerNorm(width)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.0)
        self.before_feedforward = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                         nn.Linear(2 * width, width))

    def forward(self, tokens, available):
        # Q, K, V projections are learned inside MultiheadAttention. Each head gets 8 coordinates.
        normalized = self.before_attention(tokens)
        # PyTorch's key_padding_mask=True means “skip this key”.
        message, attention = self.attend(normalized, normalized, normalized,
                                          key_padding_mask=~available,
                                          need_weights=True, average_attn_weights=False)
        tokens = tokens + message
        tokens = tokens + self.feedforward(self.before_feedforward(tokens))
        return tokens, attention


class OralHealthModel(nn.Module):
    def __init__(self, sizes, width=32, heads=4, layers=2):
        super().__init__()
        self.project = nn.ModuleDict({name: nn.Linear(size, width) for name, size in sizes.items()})
        self.patient = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.patient, std=0.02)
        self.blocks = nn.ModuleList([AttentionBlock(width, heads) for _ in range(layers)])
        self.readout = nn.LayerNorm(width)
        self.periodontal_head = nn.Linear(width, 3)
        self.zero_head = nn.Linear(width, 1)
        self.positive_count_head = nn.Linear(width, 28)  # conditional categories 1, ..., 28

    def forward(self, vectors, available):
        # One source-specific projection turns each variable group into a common 32-vector.
        sources = [projection(vectors[name]) for name, projection in self.project.items()]
        modality_tokens = torch.stack(sources, dim=1)
        patient = self.patient.expand(available.shape[0], -1, -1)
        tokens = torch.cat([patient, modality_tokens], dim=1)
        always_present = torch.ones_like(available[:, :1])
        valid_tokens = torch.cat([always_present, available], dim=1)
        for block in self.blocks:
            tokens, attention = block(tokens, valid_tokens)
        summary = self.readout(tokens[:, 0])
        pd_logits = self.periodontal_head(summary)
        zero_logit = self.zero_head(summary)
        positive_scores = self.positive_count_head(summary)
        # Work in log space so even very small probabilities are representable.
        log_zero = F.logsigmoid(zero_logit)
        log_positive = F.logsigmoid(-zero_logit) + F.log_softmax(positive_scores, dim=1)
        count_log_prob = torch.cat([log_zero, log_positive], dim=1)
        return pd_logits, count_log_prob, attention


def multitask_loss(pd_logits, count_log_prob, pd_class, retained, weights,
                   total_weight, batch_fraction):
    """Estimate each task's full weighted mean loss using a uniformly sampled minibatch.

    total_weight contains separate full-training-set sums over persons with each label.
    A structurally unavailable periodontal or dentition label contributes zero loss.
    """
    observed_pd = torch.isfinite(pd_class)
    observed_teeth = torch.isfinite(retained)
    pd_losses = F.cross_entropy(pd_logits[observed_pd], pd_class[observed_pd].long(),
                                reduction="none")
    tooth_losses = F.nll_loss(count_log_prob[observed_teeth], retained[observed_teeth].long(),
                              reduction="none")
    pd_term = (pd_losses * weights[observed_pd]).sum() / total_weight[0]
    tooth_term = (tooth_losses * weights[observed_teeth]).sum() / total_weight[1]
    return (pd_term + tooth_term) / batch_fraction
