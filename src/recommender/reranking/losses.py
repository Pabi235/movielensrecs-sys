"""Hybrid Listwise Plackett-Luce Cross-Entropy + Pairwise Margin loss for Stage-2 reranking."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridListwiseRankingLoss(nn.Module):
    """
    Combines Listwise Plackett-Luce Cross-Entropy (positive at col 0 vs M-1 negatives)
    with a Pairwise Softplus Margin penalty focusing on hard top-of-slate violations.
    """

    def __init__(self, pairwise_weight: float = 0.25, margin: float = 0.50) -> None:
        super().__init__()
        self.pairwise_weight = float(pairwise_weight)
        self.margin = float(margin)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        # logits: [B, M] where column 0 is ALWAYS the ground-truth positive c+
        targets = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        listwise_loss = F.cross_entropy(logits, targets)

        if self.pairwise_weight > 0.0 and logits.shape[1] > 1:
            pos_logit = logits[:, :1]  # [B, 1]
            neg_logits = logits[:, 1:]  # [B, M - 1]
            pairwise_loss = F.softplus(self.margin + neg_logits - pos_logit).mean()
            return listwise_loss + self.pairwise_weight * pairwise_loss
        return listwise_loss
