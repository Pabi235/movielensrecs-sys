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


class KnownPositiveLookup:
    """
    Fast vectorized lookup table for checking whether (user_id, item_id) pairs
    exist in `user_positives` without Python nested loops.

    Packs each (user_id, item_id) pair into a single int64 key `(u << 32) | i`,
    sorts once (~93 MB for MovieLens-20M), and performs batched binary search via
    `torch.searchsorted` (~5,000x faster than nested Python set lookups).
    """

    def __init__(
        self,
        user_positives: Dict[int, Set[int]],
        device: Optional[torch.device] = None,
    ):
        total_pairs = sum(len(items) for items in user_positives.values())
        if total_pairs == 0:
            keys_np = np.empty((0,), dtype=np.int64)
        else:
            keys_np = np.empty((total_pairs,), dtype=np.int64)
            offset = 0
            for u, items in user_positives.items():
                count = len(items)
                if count == 0:
                    continue
                u_shifted = np.int64(int(u)) << np.int64(32)
                item_arr = np.fromiter(items, dtype=np.int64, count=count)
                keys_np[offset : offset + count] = u_shifted | item_arr
                offset += count
            keys_np.sort()

        target_device = device if device is not None else torch.device("cpu")
        cpu_tensor = torch.from_numpy(keys_np)
        # Verify searchsorted works with int64 on target_device (falls back to CPU if unsupported)
        self.device = target_device
        if target_device.type != "cpu" and total_pairs > 0:
            try:
                gpu_tensor = cpu_tensor.to(target_device)
                _ = torch.searchsorted(gpu_tensor[:1], gpu_tensor[:1])
                self.sorted_keys = gpu_tensor
            except Exception:
                self.device = torch.device("cpu")
                self.sorted_keys = cpu_tensor
        else:
            self.sorted_keys = cpu_tensor.to(target_device)

    def _lookup_keys(
        self, query_keys: torch.Tensor, out_device: torch.device
    ) -> torch.Tensor:
        n_keys = self.sorted_keys.numel()
        if n_keys == 0:
            return torch.zeros(query_keys.shape, dtype=torch.bool, device=out_device)

        q = query_keys.to(device=self.device, dtype=torch.int64)
        idx = torch.searchsorted(self.sorted_keys, q)
        idx_clamped = idx.clamp(max=n_keys - 1)
        mask = (idx < n_keys) & (self.sorted_keys[idx_clamped] == q)
        if mask.device != out_device:
            mask = mask.to(out_device, non_blocking=True)
        return mask

    def build_matrix_mask(
        self,
        batch_user_ids: torch.Tensor,
        batch_item_ids: torch.Tensor,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Returns [B, N] boolean mask where (r, c) is True iff item_c in positives[user_r]."""
        out_device = device if device is not None else batch_user_ids.device
        u = batch_user_ids.detach().to(device=self.device, dtype=torch.int64)
        i = batch_item_ids.detach().to(device=self.device, dtype=torch.int64)
        query_keys = (u[:, None] << 32) | i[None, :]
        return self._lookup_keys(query_keys, out_device)

    def build_sampled_mask(
        self,
        batch_user_ids: torch.Tensor,
        sampled_item_ids: torch.Tensor,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Returns [B, M] boolean mask where (r, c) is True iff sampled_item[r, c] in positives[user_r]."""
        out_device = device if device is not None else sampled_item_ids.device
        u = batch_user_ids.detach().to(device=self.device, dtype=torch.int64)
        s = sampled_item_ids.detach().to(device=self.device, dtype=torch.int64)
        query_keys = (u[:, None] << 32) | s
        return self._lookup_keys(query_keys, out_device)


def build_known_positive_mask(
    batch_user_ids: torch.Tensor,
    batch_item_ids: torch.Tensor,
    user_positives: Dict[int, Set[int]],
    device: Optional[torch.device] = None,
    lookup: Optional[KnownPositiveLookup] = None,
) -> torch.Tensor:
    """
    Constructs a [B, N] boolean mask where entry (r, c) is True when user u_r
    has a known positive training interaction with candidate item i_c (Fix A1, C2).
    Works for both square in-batch matrices [B, B] and rectangular candidate matrices [B, N].
    Pass a precomputed `KnownPositiveLookup` in training loops for O(B*N log E) GPU speed.
    """
    if lookup is not None:
        return lookup.build_matrix_mask(batch_user_ids, batch_item_ids, device=device)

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
        self._device_probs_cache: Dict[torch.device, torch.Tensor] = {}

    def _get_probs_on(self, device: Optional[torch.device]) -> torch.Tensor:
        if device is None:
            return self.sampling_probs
        cached = self._device_probs_cache.get(device)
        if cached is None:
            cached = self.sampling_probs.to(device)
            self._device_probs_cache[device] = cached
        return cached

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
        probs = self._get_probs_on(device)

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
        probs = self._get_probs_on(item_ids.device)
        return probs[item_ids]
