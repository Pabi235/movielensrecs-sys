"""Sampled Softmax loss over explicit negative candidates with sampling-aware Log-Q correction."""

from typing import Any, Dict, Optional, Set, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SampledSoftmaxLoss(nn.Module):
    """
    Explicit Sampled-Softmax objective (Review Section A2 Experiment E3 & Section D2):
      - Scores each user u_r against 1 positive item i_r^+ and M explicitly sampled
        negative items i_{r,1}^-, ..., i_{r,M}^-.
      - Masks any sampled negative that collides with the target positive item or
        other known positive items for user u_r.
      - Optionally applies -log Q(i) correction matched to the explicit negative sampler.
    """
    def __init__(
        self,
        temperature: float = 0.1,
        use_logq: bool = True,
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
        pos_item_embeddings: torch.Tensor,
        neg_item_embeddings: torch.Tensor,
        pos_item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor,
        pos_item_probs: Optional[torch.Tensor] = None,
        neg_item_probs: Optional[torch.Tensor] = None,
        user_ids: Optional[torch.Tensor] = None,
        user_positives: Optional[Dict[int, Set[int]]] = None,
        known_positive_lookup: Optional[Any] = None,
        pre_normalized: bool = False,
        pos_item_biases: Optional[torch.Tensor] = None,
        neg_item_biases: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            user_embeddings: [B, D]
            pos_item_embeddings: [B, D]
            neg_item_embeddings: [B, M, D]
            pos_item_ids: [B]
            neg_item_ids: [B, M]
            pos_item_probs: [B] optional Q(i^+)
            neg_item_probs: [B, M] optional Q(i^-)
        """
        batch_size = user_embeddings.size(0)
        if self.normalize_embeddings and not pre_normalized:
            user_embeddings = F.normalize(user_embeddings, dim=-1)
            pos_item_embeddings = F.normalize(pos_item_embeddings, dim=-1)
            neg_item_embeddings = F.normalize(neg_item_embeddings, dim=-1)

        pos_logits = (user_embeddings * pos_item_embeddings).sum(dim=-1, keepdim=True) / self.temperature
        neg_logits = torch.bmm(
            neg_item_embeddings, user_embeddings.unsqueeze(-1)
        ).squeeze(-1) / self.temperature
        if pos_item_biases is not None:
            pos_logits = pos_logits + pos_item_biases.to(
                device=pos_logits.device, dtype=pos_logits.dtype
            ).view(batch_size, 1)
        if neg_item_biases is not None:
            neg_logits = neg_logits + neg_item_biases.to(
                device=neg_logits.device, dtype=neg_logits.dtype
            )

        # Mask accidental false negatives among sampled candidates
        invalid_neg_mask = neg_item_ids == pos_item_ids.unsqueeze(1)
        if user_ids is not None and known_positive_lookup is not None:
            invalid_neg_mask = invalid_neg_mask | known_positive_lookup.build_sampled_mask(
                user_ids, neg_item_ids, device=neg_item_ids.device
            )
        elif user_ids is not None and user_positives is not None:
            u_list = user_ids.detach().cpu().tolist()
            n_list = neg_item_ids.detach().cpu().tolist()
            rows_m, cols_m = [], []
            for r, u in enumerate(u_list):
                pos_set = user_positives.get(int(u))
                if pos_set:
                    for c, nid in enumerate(n_list[r]):
                        if int(nid) in pos_set:
                            rows_m.append(r)
                            cols_m.append(c)
            if rows_m:
                invalid_neg_mask[
                    torch.tensor(rows_m, dtype=torch.long, device=invalid_neg_mask.device),
                    torch.tensor(cols_m, dtype=torch.long, device=invalid_neg_mask.device),
                ] = True

        mask_fill_val = -1e4 if neg_logits.dtype == torch.float16 else -1e9
        raw_neg_logits = neg_logits.masked_fill(invalid_neg_mask, mask_fill_val)
        raw_all_logits = torch.cat([pos_logits, raw_neg_logits], dim=1)

        if self.use_logq:
            if pos_item_probs is None or neg_item_probs is None:
                raise ValueError("pos_item_probs and neg_item_probs required when use_logq=True")
            pos_log_q = torch.log(
                pos_item_probs.to(device=pos_logits.device, dtype=pos_logits.dtype).clamp_min(1e-12)
            ).view(batch_size, 1)
            neg_log_q = torch.log(
                neg_item_probs.to(device=neg_logits.device, dtype=neg_logits.dtype).clamp_min(1e-12)
            )
            corr_pos = pos_logits - pos_log_q
            corr_neg = (neg_logits - neg_log_q).masked_fill(invalid_neg_mask, mask_fill_val)
            all_logits = torch.cat([corr_pos, corr_neg], dim=1)
        else:
            all_logits = raw_all_logits

        targets = torch.zeros(batch_size, dtype=torch.long, device=all_logits.device)
        if sample_weights is not None:
            w = sample_weights.to(device=all_logits.device, dtype=all_logits.dtype)
            per_sample = F.cross_entropy(all_logits, targets, reduction="none")
            primary_loss = (per_sample * w).sum() / w.sum().clamp_min(1e-8)
        else:
            primary_loss = F.cross_entropy(all_logits, targets)

        with torch.no_grad():
            if sample_weights is not None:
                per_sample_raw = F.cross_entropy(raw_all_logits, targets, reduction="none")
                raw_loss = (per_sample_raw * w).sum() / w.sum().clamp_min(1e-8)
            else:
                raw_loss = F.cross_entropy(raw_all_logits, targets)
            masked_ratio = invalid_neg_mask.float().mean().item()

        return primary_loss, {
            "loss": primary_loss.item(),
            "corrected_loss": primary_loss.item(),
            "raw_loss": raw_loss.item(),
            "masked_negatives_ratio": masked_ratio,
        }
