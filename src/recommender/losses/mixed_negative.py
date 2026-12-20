"""Mixed Negative Sampling (MNS) retrieval loss combining in-batch, explicit, and hard negatives."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class MixedNegativeRetrievalLoss(nn.Module):
    """
    Mixed Negative Sampling (Yang et al., WWW 2020) retrieval loss:
      - Scores each user against B in-batch candidates + M batch-shared explicit
        negatives (drawn from a uniform or smoothed-popularity proposal Q_exp)
        + optional per-user explicit hard negatives (e.g. watched-but-disliked <= 2.5).
      - Applies exact mixture Log-Q correction:
            Q_mix(i) = (B / (B + M)) * Q_batch(i) + (M / (B + M)) * Q_exp(i)
        across both in-batch and explicit negative pools.
      - Supports learned item biases (cos/tau + b_i) and per-sample user weights.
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
        batch_item_embeddings: torch.Tensor,
        batch_item_ids: torch.Tensor,
        exp_neg_embeddings: torch.Tensor,
        exp_neg_ids: torch.Tensor,
        batch_item_emp_probs: Optional[torch.Tensor] = None,
        batch_item_exp_probs: Optional[torch.Tensor] = None,
        exp_neg_emp_probs: Optional[torch.Tensor] = None,
        exp_neg_exp_probs: Optional[torch.Tensor] = None,
        known_positive_mask: Optional[torch.Tensor] = None,
        exp_known_positive_mask: Optional[torch.Tensor] = None,
        batch_item_biases: Optional[torch.Tensor] = None,
        exp_neg_biases: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        hard_neg_embeddings: Optional[torch.Tensor] = None,
        hard_neg_mask: Optional[torch.Tensor] = None,
        hard_neg_biases: Optional[torch.Tensor] = None,
        hard_neg_weight: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        batch_size = user_embeddings.shape[0]
        num_exp = exp_neg_embeddings.shape[0]
        if batch_item_embeddings.shape[0] != batch_size:
            raise ValueError("User and batch item sizes must match")

        if self.normalize_embeddings:
            user_embeddings = F.normalize(user_embeddings, dim=-1)
            batch_item_embeddings = F.normalize(batch_item_embeddings, dim=-1)
            exp_neg_embeddings = F.normalize(exp_neg_embeddings, dim=-1)

        # 1. In-batch logits [B, B]
        raw_in_batch = (user_embeddings @ batch_item_embeddings.T) / self.temperature
        if batch_item_biases is not None:
            raw_in_batch = raw_in_batch + batch_item_biases.to(
                device=raw_in_batch.device, dtype=raw_in_batch.dtype
            ).unsqueeze(0)

        # 2. Shared explicit negative logits [B, M]
        raw_exp = (user_embeddings @ exp_neg_embeddings.T) / self.temperature
        if exp_neg_biases is not None:
            raw_exp = raw_exp + exp_neg_biases.to(
                device=raw_exp.device, dtype=raw_exp.dtype
            ).unsqueeze(0)

        # False-negative masks
        diagonal = torch.eye(batch_size, device=raw_in_batch.device, dtype=torch.bool)
        invalid_in_batch = torch.zeros_like(diagonal)
        if self.mask_duplicates:
            same_item = batch_item_ids[:, None] == batch_item_ids[None, :]
            invalid_in_batch = invalid_in_batch | (same_item & ~diagonal)
        if self.mask_known_positives and known_positive_mask is not None:
            invalid_in_batch = invalid_in_batch | (
                known_positive_mask.to(device=raw_in_batch.device, dtype=torch.bool)
                & ~diagonal
            )

        invalid_exp = exp_neg_ids.unsqueeze(0) == batch_item_ids.unsqueeze(1)
        if self.mask_known_positives and exp_known_positive_mask is not None:
            invalid_exp = invalid_exp | exp_known_positive_mask.to(
                device=raw_exp.device, dtype=torch.bool
            )

        mask_fill_val = -1e4 if raw_in_batch.dtype == torch.float16 else -1e9
        masked_raw_in_batch = raw_in_batch.masked_fill(invalid_in_batch, mask_fill_val)
        masked_raw_exp = raw_exp.masked_fill(invalid_exp, mask_fill_val)

        if self.use_logq:
            if (
                batch_item_emp_probs is None
                or batch_item_exp_probs is None
                or exp_neg_emp_probs is None
                or exp_neg_exp_probs is None
            ):
                raise ValueError(
                    "Empirical and explicit probabilities are required for MixedNegativeRetrievalLoss when use_logq=True"
                )
            total_pool = float(batch_size + num_exp)
            w_b = float(batch_size) / total_pool
            w_m = float(num_exp) / total_pool

            q_mix_batch = (
                w_b * batch_item_emp_probs.to(device=raw_in_batch.device, dtype=raw_in_batch.dtype)
                + w_m * batch_item_exp_probs.to(device=raw_in_batch.device, dtype=raw_in_batch.dtype)
            ).clamp_min(1e-12)
            q_mix_exp = (
                w_b * exp_neg_emp_probs.to(device=raw_exp.device, dtype=raw_exp.dtype)
                + w_m * exp_neg_exp_probs.to(device=raw_exp.device, dtype=raw_exp.dtype)
            ).clamp_min(1e-12)

            corr_in_batch = (raw_in_batch - torch.log(q_mix_batch).unsqueeze(0)).masked_fill(
                invalid_in_batch, mask_fill_val
            )
            corr_exp = (raw_exp - torch.log(q_mix_exp).unsqueeze(0)).masked_fill(
                invalid_exp, mask_fill_val
            )
        else:
            corr_in_batch = masked_raw_in_batch
            corr_exp = masked_raw_exp

        raw_parts = [masked_raw_in_batch, masked_raw_exp]
        corr_parts = [corr_in_batch, corr_exp]

        # 3. Optional per-user explicit hard negatives [B, K]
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
            raw_parts.append(hard_logits)
            corr_parts.append(hard_logits)

        all_raw_logits = torch.cat(raw_parts, dim=1)
        all_corr_logits = torch.cat(corr_parts, dim=1)

        targets = torch.arange(batch_size, device=all_corr_logits.device)
        if sample_weights is not None:
            w = sample_weights.to(device=all_corr_logits.device, dtype=all_corr_logits.dtype)
            per_sample = F.cross_entropy(all_corr_logits, targets, reduction="none")
            primary_loss = (per_sample * w).sum() / w.sum().clamp_min(1e-8)
        else:
            primary_loss = F.cross_entropy(all_corr_logits, targets)

        with torch.no_grad():
            if sample_weights is not None:
                per_sample_raw = F.cross_entropy(all_raw_logits, targets, reduction="none")
                raw_loss = (per_sample_raw * w).sum() / w.sum().clamp_min(1e-8)
            else:
                raw_loss = F.cross_entropy(all_raw_logits, targets)
            total_neg_slots = max(batch_size * (batch_size - 1 + num_exp), 1)
            masked_ratio = (
                invalid_in_batch.float().sum().item() + invalid_exp.float().sum().item()
            ) / total_neg_slots

        return primary_loss, {
            "loss": primary_loss.item(),
            "corrected_loss": primary_loss.item(),
            "raw_loss": raw_loss.item(),
            "masked_negatives_ratio": masked_ratio,
        }
