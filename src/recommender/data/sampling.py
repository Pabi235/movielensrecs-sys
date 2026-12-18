"""Sampling distributions Q(i), false-negative masking helpers, and explicit negative samplers."""

from typing import Dict, Optional, Set, Tuple
import numpy as np
import polars as pl
import torch


def compute_item_sampling_probabilities(
    train_df: pl.DataFrame,
    movie_map: Dict[int, int],
    smoothing_alpha: float = 1.0,
    min_prob: float = 1e-6,
) -> Tuple[Dict[int, float], torch.Tensor]:
    """
    Computes empirical or smoothed popularity sampling distribution Q(i) proportional
    to count(i)^alpha over training interactions (Fix A2, D2).
    """
    if smoothing_alpha < 0:
        raise ValueError("smoothing_alpha must be non-negative")

    popularity = (
        train_df.group_by("movieId")
        .len()
        .with_columns(
            (pl.col("len").cast(pl.Float64).pow(smoothing_alpha)).alias("smoothed_weight")
        )
    )
    total_weight = float(popularity["smoothed_weight"].sum())
    if total_weight <= 0:
        raise ValueError("Total interaction weight must be positive")

    popularity = popularity.with_columns(
        (pl.col("smoothed_weight") / total_weight).alias("probability")
    )

    movie_id_to_prob_map = dict(
        zip(popularity["movieId"].to_list(), popularity["probability"].to_list())
    )

    item_probs_tensor = torch.full((len(movie_map),), min_prob, dtype=torch.float32)
    for raw_mid, prob in movie_id_to_prob_map.items():
        if raw_mid in movie_map:
            item_probs_tensor[movie_map[raw_mid]] = max(float(prob), min_prob)

    # Re-normalize internal tensor so it sums to 1.0 over eligible catalog
    item_probs_tensor = item_probs_tensor / item_probs_tensor.sum()
    return movie_id_to_prob_map, item_probs_tensor


def build_known_positive_mask(
    batch_user_ids: torch.Tensor,
    batch_item_ids: torch.Tensor,
    user_positives: Dict[int, Set[int]],
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Constructs a [B, N] boolean mask where entry (r, c) is True when user u_r
    has a known positive training interaction with candidate item i_c (Fix A1, C2).
    Works for both square in-batch matrices [B, B] and rectangular candidate matrices [B, N].
    """
    u_list = batch_user_ids.detach().cpu().tolist()
    i_list = batch_item_ids.detach().cpu().tolist()
    b = len(u_list)
    n = len(i_list)
    mask = torch.zeros((b, n), dtype=torch.bool)
    for r, u in enumerate(u_list):
        pos_set = user_positives.get(int(u))
        if pos_set:
            for c, item in enumerate(i_list):
                if int(item) in pos_set:
                    mask[r, c] = True
    if device is not None:
        return mask.to(device)
    return mask.to(batch_user_ids.device)


class NegativeSampler:
    """
    Explicit candidate negative sampler supporting:
      - 'uniform': Q(i) = 1 / |I|
      - 'popularity': Q(i) proportional to empirical count(i)
      - 'smoothed_popularity': Q(i) proportional to count(i)^alpha
      - 'mixed': Q(i) = mix_ratio * Uniform(i) + (1 - mix_ratio) * Popularity(i)
    (Addresses Review Section D2 and Experiment E3).
    """
    def __init__(
        self,
        num_items: int,
        empirical_probs: Optional[torch.Tensor] = None,
        strategy: str = "popularity",
        smoothing_alpha: float = 0.75,
        uniform_mix_ratio: float = 0.25,
    ):
        if num_items <= 0:
            raise ValueError("num_items must be positive")
        self.num_items = num_items
        self.strategy = strategy

        uniform_dist = torch.full((num_items,), 1.0 / num_items, dtype=torch.float32)

        if strategy == "uniform" or empirical_probs is None:
            probs = uniform_dist
        else:
            base = empirical_probs.detach().clone().float().clamp_min(1e-12)
            if strategy == "smoothed_popularity":
                base = base.pow(smoothing_alpha)
                base = base / base.sum()
            elif strategy == "popularity":
                base = base / base.sum()
            elif strategy == "mixed":
                base = base / base.sum()
                probs = uniform_mix_ratio * uniform_dist + (1.0 - uniform_mix_ratio) * base
                probs = probs / probs.sum()
            else:
                raise ValueError(f"Unknown sampling strategy: {strategy}")

            if strategy != "mixed":
                probs = base

        self.sampling_probs = probs / probs.sum()

    def sample(
        self,
        batch_size: int,
        num_negatives: int,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Samples [batch_size, num_negatives] negative item IDs according to Q(i)
        and returns (sampled_item_ids, sampled_item_probs).
        """
        probs = self.sampling_probs
        if device is not None:
            probs = probs.to(device)

        sampled_flat = torch.multinomial(
            probs,
            num_samples=batch_size * num_negatives,
            replacement=True,
        )
        sampled_ids = sampled_flat.view(batch_size, num_negatives)
        sampled_probs = probs[sampled_ids]
        return sampled_ids, sampled_probs

    def get_item_probs(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Returns Q(i) under this sampler's distribution for arbitrary item_ids."""
        probs = self.sampling_probs.to(item_ids.device)
        return probs[item_ids]
