"""PyTorch Dataset definitions for in-batch and explicit-negative retrieval training."""

from typing import Dict
import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset


class MovieLensDataset(Dataset):
    """
    Pre-indexed PyTorch Dataset that maps raw userId/movieId to contiguous internal
    indices once at initialization for fast DataLoader throughput.
    """
    def __init__(
        self,
        df: pl.DataFrame,
        user_map: Dict[int, int],
        movie_map: Dict[int, int],
        movie_id_to_prob_map: Dict[int, float],
        default_prob: float = 1e-6,
    ):
        raw_users = df["userId"].to_numpy()
        raw_movies = df["movieId"].to_numpy()

        self.user_indices = torch.tensor(
            [user_map[int(u)] for u in raw_users], dtype=torch.long
        )
        self.movie_indices = torch.tensor(
            [movie_map[int(m)] for m in raw_movies], dtype=torch.long
        )
        self.movie_probs = torch.tensor(
            [movie_id_to_prob_map.get(int(m), default_prob) for m in raw_movies],
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return self.user_indices.size(0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "userId": self.user_indices[idx],
            "movieId": self.movie_indices[idx],
            "movie_prob": self.movie_probs[idx],
        }

    def get_batch(self, indices: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Vectorized batch fetch avoiding per-sample Python DataLoader overhead."""
        return {
            "userId": self.user_indices[indices],
            "movieId": self.movie_indices[indices],
            "movie_prob": self.movie_probs[indices],
        }


class ExplicitNegativeDataset(MovieLensDataset):
    """
    Dataset wrapper that can be paired with NegativeSampler in the training loop
    or collate_fn for sampled-softmax experiments.
    """
    pass
