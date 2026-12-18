"""Popularity baseline and Matrix Factorization / Simple ID-only Two-Tower models."""

import math
from typing import Dict, List, Set, Tuple
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F


class PopularityBaseline:
    """
    Comparable Popularity Baseline (Fixes B2):
      - Ranks all eligible catalog items by training interaction count (using .len()).
      - Filters out items each user has already consumed (seen_items) before taking Top-K.
      - Computes the exact same Recall@K, Precision@K, NDCG@K, and Coverage@K metrics
        over the same evaluation users and ground_truth sets as evaluate_full_catalog.
    """
    def __init__(self, train_df: pl.DataFrame, movie_map: Dict[int, int]):
        self.train_df = train_df
        self.movie_map = movie_map
        self.ranked_internal_items: List[int] = []

    def fit(self) -> "PopularityBaseline":
        popularity_counts = (
            self.train_df.group_by("movieId")
            .len()
            .sort("len", descending=True)
        )
        self.ranked_internal_items = [
            self.movie_map[int(mid)]
            for mid in popularity_counts["movieId"].to_list()
            if int(mid) in self.movie_map
        ]
        return self

    def recommend_for_user(
        self,
        seen_item_ids: Set[int],
        k: int,
    ) -> List[int]:
        if not self.ranked_internal_items:
            raise RuntimeError("Call .fit() before recommending.")
        recs: List[int] = []
        for item_id in self.ranked_internal_items:
            if item_id not in seen_item_ids:
                recs.append(item_id)
                if len(recs) == k:
                    break
        return recs

    def evaluate(
        self,
        ground_truth: Dict[int, Set[int]],
        seen_items: Dict[int, Set[int]],
        ks: List[int] = [1, 5, 10, 20, 50, 100],
    ) -> Dict[str, float]:
        if not self.ranked_internal_items:
            raise RuntimeError("Call .fit() before .evaluate().")

        valid_ks = [k for k in sorted(ks) if 0 < k <= len(self.ranked_internal_items)]
        if not valid_ks:
            raise ValueError("No valid ks for catalog size.")
        max_k = max(valid_ks)
        discounts = [1.0 / math.log2(rank + 2.0) for rank in range(max_k)]

        recall_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
        precision_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
        ndcg_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
        recommended_sets: Dict[int, Set[int]] = {k: set() for k in valid_ks}

        for user_id, relevant in ground_truth.items():
            if not relevant:
                continue
            user_seen = seen_items.get(user_id, set())
            recommendations = self.recommend_for_user(user_seen, max_k)

            hits = [1 if item_id in relevant else 0 for item_id in recommendations]
            num_rel = len(relevant)

            for k in valid_ks:
                hits_k = hits[:k]
                num_hits = sum(hits_k)
                recall_lists[k].append(num_hits / num_rel)
                precision_lists[k].append(num_hits / k)
                recommended_sets[k].update(recommendations[:k])

                dcg = sum(h * d for h, d in zip(hits_k, discounts[:k]))
                ideal_hits = min(num_rel, k)
                idcg = sum(discounts[:ideal_hits])
                ndcg_lists[k].append(dcg / idcg if idcg > 0 else 0.0)

        metrics: Dict[str, float] = {}
        catalog_size = len(self.ranked_internal_items)
        for k in valid_ks:
            n_users = len(recall_lists[k])
            metrics[f"Recall@{k}"] = sum(recall_lists[k]) / n_users if n_users else 0.0
            metrics[f"Precision@{k}"] = sum(precision_lists[k]) / n_users if n_users else 0.0
            metrics[f"NDCG@{k}"] = sum(ndcg_lists[k]) / n_users if n_users else 0.0
            metrics[f"Coverage@{k}"] = (
                len(recommended_sets[k]) / catalog_size if catalog_size else 0.0
            )
        metrics["evaluated_users"] = float(len(recall_lists[valid_ks[0]]))
        return metrics


class SimpleTwoTower(nn.Module):
    """
    Simple ID-embedding collaborative filtering model (Review Section B4 / C4: Models B1 & B2).
      - When normalize=False: pure dot-product Matrix Factorization model.
      - When normalize=True: cosine-similarity ID-only Two-Tower model.
    """
    def __init__(
        self,
        num_users: int,
        num_movies: int,
        embedding_dim: int = 64,
        normalize: bool = True,
    ):
        super().__init__()
        self.normalize = normalize
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.movie_embedding.weight, std=0.01)

    def get_user_embeddings(self, user_indices: torch.Tensor) -> torch.Tensor:
        emb = self.user_embedding(user_indices)
        return F.normalize(emb, dim=-1) if self.normalize else emb

    def get_movie_embeddings(self, movie_indices: torch.Tensor) -> torch.Tensor:
        emb = self.movie_embedding(movie_indices)
        return F.normalize(emb, dim=-1) if self.normalize else emb

    def forward(
        self, user_indices: torch.Tensor, movie_indices: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.user_embedding(user_indices), self.movie_embedding(movie_indices)


class MatrixFactorizationModel(SimpleTwoTower):
    """Dot-product Matrix Factorization baseline (normalize=False by default)."""
    def __init__(
        self,
        num_users: int,
        num_movies: int,
        embedding_dim: int = 64,
        normalize: bool = False,
    ):
        super().__init__(
            num_users=num_users,
            num_movies=num_movies,
            embedding_dim=embedding_dim,
            normalize=normalize,
        )
