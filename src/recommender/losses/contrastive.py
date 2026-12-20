"""In-batch contrastive loss with false-negative and duplicate-item masking."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def mask_duplicate_items(
    logits: torch.Tensor,
    item_ids: torch.Tensor,
) -> torch.Tensor:
    """
    Masks off-diagonal entries where candidate item_ids[c] == item_ids[r]
    so a movie never acts as an in-batch negative of itself (Review Section A1).
    """
    batch_size = item_ids.size(0)
    same_item = item_ids[:, None] == item_ids[None, :]
    diagonal = torch.eye(batch_size, device=item_ids.device, dtype=torch.bool)
    false_negative_mask = same_item & ~diagonal
    return logits.masked_fill(false_negative_mask, torch.finfo(logits.dtype).min)


class InBatchRetrievalLoss(nn.Module):
    """
    In-batch softmax loss supporting:
      - Off-diagonal duplicate movie masking (Fixes A1)
      - Off-diagonal known user-positive masking (Fixes A1, C2)
      - Optional Log-Q correction (Fixes A2)
      - Simultaneous calculation of corrected and raw losses so training and
        validation objectives can be compared directly (Fixes B1).
    """
    def __init__(
        self,
        temperature: float = 0.1,
        use_logq: bool = True,
        mask_duplicates: bool = True,
        mask_known_positives: bool = True,
        normalize_embeddings: bool = True,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.use_logq = use_logq
        self.mask_duplicates = mask_duplicates
        self.mask_known_positives = mask_known_positives
        self.normalize_embeddings = normalize_embeddings

    def forward(
        self,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
        item_ids: torch.Tensor,
        item_probs: Optional[torch.Tensor] = None,
        known_positive_mask: Optional[torch.Tensor] = None,
        item_biases: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        hard_neg_embeddings: Optional[torch.Tensor] = None,
        hard_neg_mask: Optional[torch.Tensor] = None,
        hard_neg_biases: Optional[torch.Tensor] = None,
        hard_neg_weight: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        batch_size = user_embeddings.shape[0]
        if item_embeddings.shape[0] != batch_size:
            raise ValueError("User and item batch sizes must match")

        if self.normalize_embeddings:
            user_embeddings = F.normalize(user_embeddings, dim=-1)
            item_embeddings = F.normalize(item_embeddings, dim=-1)

        raw_logits = (user_embeddings @ item_embeddings.T) / self.temperature
        if item_biases is not None:
            raw_logits = raw_logits + item_biases.to(
                device=raw_logits.device, dtype=raw_logits.dtype
            ).unsqueeze(0)

        diagonal = torch.eye(batch_size, device=raw_logits.device, dtype=torch.bool)
        invalid_negatives = torch.zeros_like(diagonal)

        if self.mask_duplicates:
            same_item = item_ids[:, None] == item_ids[None, :]
            invalid_negatives = invalid_negatives | (same_item & ~diagonal)

        if self.mask_known_positives and known_positive_mask is not None:
            if known_positive_mask.shape != raw_logits.shape:
                raise ValueError("known_positive_mask must be [B, B]")
            invalid_negatives = invalid_negatives | (
                known_positive_mask.to(device=raw_logits.device, dtype=torch.bool)
                & ~diagonal
            )

        mask_fill_val = -1e4 if raw_logits.dtype == torch.float16 else -1e9
        masked_raw_logits = raw_logits.masked_fill(invalid_negatives, mask_fill_val)

        if self.use_logq:
            if item_probs is None:
                raise ValueError("item_probs required when use_logq=True")
            log_q = torch.log(
                item_probs.to(device=raw_logits.device, dtype=raw_logits.dtype).clamp_min(1e-12)
            )
            corrected_logits = raw_logits - log_q.unsqueeze(0)
            masked_corrected_logits = corrected_logits.masked_fill(
                invalid_negatives, mask_fill_val
            )
        else:
            masked_corrected_logits = masked_raw_logits

        # Optional per-user explicit hard negatives (e.g. watched-but-disliked <= 2.5)
        if hard_neg_embeddings is not None and hard_neg_weight > 0.0:
            if self.normalize_embeddings:
                hard_neg_embeddings = F.normalize(hard_neg_embeddings, dim=-1)
            hard_logits = torch.bmm(
                hard_neg_embeddings, user_embeddings.unsqueeze(-1)
            ).squeeze(-1) / self.temperature
            if hard_neg_biases is not None:
                hard_logits = hard_logits + hard_neg_biases.to(
                    device=hard_logits.device, dtype=hard_logits.dtype
                )
            if hard_neg_weight != 1.0:
                hard_logits = hard_logits + torch.log(
                    torch.tensor(hard_neg_weight, device=hard_logits.device, dtype=hard_logits.dtype)
                )
            if hard_neg_mask is not None:
                hard_logits = hard_logits.masked_fill(
                    hard_neg_mask.to(device=hard_logits.device, dtype=torch.bool),
                    mask_fill_val,
                )
            masked_raw_logits = torch.cat([masked_raw_logits, hard_logits], dim=1)
            masked_corrected_logits = torch.cat([masked_corrected_logits, hard_logits], dim=1)

        targets = torch.arange(batch_size, device=raw_logits.device)
        if sample_weights is not None:
            w = sample_weights.to(device=raw_logits.device, dtype=raw_logits.dtype)
            per_sample_loss = F.cross_entropy(masked_corrected_logits, targets, reduction="none")
            primary_loss = (per_sample_loss * w).sum() / w.sum().clamp_min(1e-8)
        else:
            primary_loss = F.cross_entropy(masked_corrected_logits, targets)

        with torch.no_grad():
            if sample_weights is not None:
                per_sample_raw = F.cross_entropy(masked_raw_logits, targets, reduction="none")
                raw_loss = (per_sample_raw * w).sum() / w.sum().clamp_min(1e-8)
            else:
                raw_loss = F.cross_entropy(masked_raw_logits, targets)
            off_diag_total = max(batch_size * (batch_size - 1), 1)
            masked_ratio = invalid_negatives.float().sum().item() / off_diag_total

        diagnostics = {
            "loss": primary_loss.item(),
            "corrected_loss": primary_loss.item(),
            "raw_loss": raw_loss.item(),
            "masked_negatives_ratio": masked_ratio,
        }
        return primary_loss, diagnostics


class MultiPositiveInBatchLoss(nn.Module):
    """
    Multi-positive contrastive objective (Review Section A1, Approach 2):
      L_i = -log( sum_{j: P_ij = 1} exp(s_ij / tau) / sum_j exp(s_ij / tau) )
    while deduplicating identical candidate item columns per row.
    """
    def __init__(
        self,
        temperature: float = 0.1,
        use_logq: bool = False,
        normalize_embeddings: bool = True,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.use_logq = use_logq
        self.normalize_embeddings = normalize_embeddings

    def forward(
        self,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
        item_ids: torch.Tensor,
        item_probs: Optional[torch.Tensor] = None,
        known_positive_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        batch_size = user_embeddings.shape[0]
        if self.normalize_embeddings:
            user_embeddings = F.normalize(user_embeddings, dim=-1)
            item_embeddings = F.normalize(item_embeddings, dim=-1)

        logits = (user_embeddings @ item_embeddings.T) / self.temperature
        if self.use_logq and item_probs is not None:
            log_q = torch.log(
                item_probs.to(device=logits.device, dtype=logits.dtype).clamp_min(1e-12)
            )
            logits = logits - log_q.unsqueeze(0)

        diagonal = torch.eye(batch_size, device=logits.device, dtype=torch.bool)
        if known_positive_mask is not None:
            pos_mask = diagonal | known_positive_mask.to(
                device=logits.device, dtype=torch.bool
            )
        else:
            pos_mask = diagonal | (item_ids[:, None] == item_ids[None, :])

        log_probs = F.log_softmax(logits, dim=-1)
        masked_pos_log_probs = log_probs.masked_fill(~pos_mask, float("-inf"))
        loss = -torch.logsumexp(masked_pos_log_probs, dim=-1).mean()

        return loss, {
            "loss": loss.item(),
            "corrected_loss": loss.item(),
            "raw_loss": loss.item(),
            "masked_negatives_ratio": 0.0,
        }
