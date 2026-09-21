"""Paper objectives: maximize GSH + lambda * HEP.

GSH aligns adversarial scores with inverse clean ranks. HEP is the negative
half-cosine drift of tokens displaced across admissible retention boundaries.
No question, label, language model, or compressor is used here.
"""

import torch
import torch.nn.functional as F


def hard_ranks_desc(scores):
    """One-based ranks, matching the research implementation's tie handling."""
    order = torch.argsort(scores.detach(), dim=-1, descending=True)
    ranks = torch.empty_like(order, dtype=torch.float32)
    values = torch.arange(1, scores.shape[-1] + 1, device=scores.device)
    return ranks.scatter(1, order, values.float().unsqueeze(0).expand_as(ranks))


def standardize_scores(scores, eps=1e-6):
    values = torch.nan_to_num(scores.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    return (values - values.mean(-1, keepdim=True)) / values.std(
        -1, keepdim=True, unbiased=False
    ).clamp_min(eps)


def reverse_rank_target(clean_scores):
    return (hard_ranks_desc(clean_scores) - 1) / max(1, clean_scores.shape[-1] - 1)


def gsh_loss(clean_scores, adv_scores, eps=1e-6):
    """Per-image standardized alignment; positive values favor rank inversion."""
    target = standardize_scores(reverse_rank_target(clean_scores), eps).detach()
    return (standardize_scores(adv_scores, eps) * target).mean(-1)


def hidden_evidence_weights(clean_scores, adv_scores, k_min, k_max):
    """Exact fraction of integer budgets where r_clean <= K < r_adv."""
    count = clean_scores.shape[-1]
    if not 1 <= k_min <= k_max <= count:
        raise ValueError(f"Require 1 <= k_min <= k_max <= token count ({count})")
    clean_rank, adv_rank = hard_ranks_desc(clean_scores), hard_ranks_desc(adv_scores)
    left = torch.maximum(clean_rank, torch.full_like(clean_rank, float(k_min)))
    right = torch.minimum(adv_rank - 1, torch.full_like(adv_rank, float(k_max)))
    return ((right - left + 1).clamp_min(0) / (k_max - k_min + 1)).detach()


def hep_loss(clean_features, adv_features, clean_scores, adv_scores, k_min, k_max, eps=1e-6):
    """Per-image negative weighted drift; zero when no evidence is displaced."""
    clean = F.normalize(clean_features.detach().float(), dim=-1, eps=eps)
    adv = F.normalize(adv_features.float(), dim=-1, eps=eps)
    drift = 0.5 * (1 - torch.einsum("bnc,bnc->bn", adv, clean).clamp(-1, 1))
    weights = hidden_evidence_weights(clean_scores, adv_scores, k_min, k_max).to(drift)
    return -(weights * drift).sum(-1) / weights.sum(-1).clamp_min(eps)


def cira_loss(
    clean_features,
    adv_features,
    clean_scores,
    adv_scores,
    k_min=32,
    k_max=192,
    lambda_gsh=1.0,
    lambda_hep=0.8,
    eps=1e-6,
):
    gsh = gsh_loss(clean_scores, adv_scores, eps)
    hep = hep_loss(clean_features, adv_features, clean_scores, adv_scores, k_min, k_max, eps)
    total = (lambda_gsh * gsh + lambda_hep * hep).mean()
    return total, {"gsh": gsh.detach(), "hep": hep.detach()}
