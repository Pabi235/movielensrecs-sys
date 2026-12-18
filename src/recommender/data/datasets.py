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

        self.user_indices = np.array([user_map[int(u)] for u in raw_users], dtype=np.int64)
        self.movie_indices = np.array([movie_map[int(m)] for m in raw_movies], dtype=np.int64)
        self.movie_probs = np.array(
            [movie_id_to_prob_map.get(int(m), default_prob) for m in raw_movies],
            dtype=np.float32,
        )

    def __len__(self) -> int:
        return len(self.user_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "userId": torch.tensor(self.user_indices[idx], dtype=torch.long),
            "movieId": torch.tensor(self.movie_indices[idx], dtype=torch.long),
            "movie_prob": torch.tensor(self.movie_probs[idx], dtype=torch.float32),
        }


class ExplicitNegativeDataset(MovieLensDataset):
    """
    Dataset wrapper that can be paired with NegativeSampler in the training loop
    or collate_fn for sampled-softmax experiments.
    """
    pass
