"""Data loading, temporal splitting, warm-start vocabulary mapping, and feature extraction."""

import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import numpy as np
import polars as pl
import torch

from recommender.data.sampling import compute_item_sampling_probabilities


def load_and_prepare_data(
    ratings_path: Path,
    movies_path: Path,
    threshold: float = 3.5,
    min_interactions_for_eval: int = 6,
    k_val: int = 2,
    k_test: int = 2,
    split_strategy: str = "leave_k_out",
    global_val_quantile: float = 0.90,
    global_test_quantile: float = 0.95,
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Loads raw CSVs, filters for positive implicit feedback (rating >= threshold),
    and performs either:
      - 'leave_k_out': Per-user chronological leave-last-K-out split
      - 'global_temporal': Global timestamp boundary split (T1, T2) across all users (Fix A5)
    """
    print("\n--- Starting Data Preparation ---")
    ratings_df = pl.read_csv(ratings_path)
    movies_df = pl.read_csv(movies_path)

    positive_df = ratings_df.filter(pl.col("rating") >= threshold)
    print(f"Found {len(positive_df):,} positive interactions (rating >= {threshold}).")

    if split_strategy == "global_temporal":
        t1 = positive_df["timestamp"].quantile(global_val_quantile)
        t2 = positive_df["timestamp"].quantile(global_test_quantile)
        train_df = positive_df.filter(pl.col("timestamp") < t1)
        val_df = positive_df.filter((pl.col("timestamp") >= t1) & (pl.col("timestamp") < t2))
        test_df = positive_df.filter(pl.col("timestamp") >= t2)
        print(f"Applied global temporal split with cutoffs T1={t1}, T2={t2}.")
    else:
        ranked_df = positive_df.sort(["userId", "timestamp"])
        split_df = ranked_df.with_columns(
            pl.col("userId").len().over("userId").alias("positive_interaction_count"),
            pl.col("timestamp").rank("ordinal", descending=True).over("userId").alias("time_rank"),
        )
        final_df = split_df.with_columns(
            pl.when(pl.col("positive_interaction_count") >= min_interactions_for_eval)
            .then(
                pl.when(pl.col("time_rank") <= k_test)
                .then(pl.lit("test"))
                .when(pl.col("time_rank") <= k_test + k_val)
                .then(pl.lit("val"))
                .otherwise(pl.lit("train"))
            )
            .otherwise(pl.lit("train"))
            .alias("split")
        )
        drop_cols = ["positive_interaction_count", "time_rank", "split"]
        train_df = final_df.filter(pl.col("split") == "train").drop(drop_cols)
        val_df = final_df.filter(pl.col("split") == "val").drop(drop_cols)
        test_df = final_df.filter(pl.col("split") == "test").drop(drop_cols)

    print(f"Raw Split Counts -> Train: {len(train_df):,}, Val: {len(val_df):,}, Test: {len(test_df):,}")
    return train_df, val_df, test_df, movies_df


def build_warm_start_vocab_and_filter(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    smoothing_alpha: float = 1.0,
) -> Tuple[
    pl.DataFrame,
    pl.DataFrame,
    pl.DataFrame,
    Dict[int, int],
    Dict[int, int],
    Dict[int, float],
    torch.Tensor,
]:
    """
    Builds user_map and movie_map strictly from train_df to prevent look-ahead
    entity leakage and ensure all candidate items have trained embeddings (Fix B8).
    Filters val_df and test_df to warm-start users and items while logging cold-start counts.
    """
    train_users = train_df["userId"].unique().sort().to_list()
    train_movies = train_df["movieId"].unique().sort().to_list()

    user_map = {int(uid): idx for idx, uid in enumerate(train_users)}
    movie_map = {int(mid): idx for idx, mid in enumerate(train_movies)}

    val_warm = val_df.filter(
        pl.col("userId").is_in(train_users) & pl.col("movieId").is_in(train_movies)
    )
    test_warm = test_df.filter(
        pl.col("userId").is_in(train_users) & pl.col("movieId").is_in(train_movies)
    )

    print(
        f"Warm-Start Vocab -> {len(user_map):,} users, {len(movie_map):,} eligible catalog movies."
    )
    print(
        f"Cold-Start Interactions Excluded -> Val: {len(val_df) - len(val_warm):,}, "
        f"Test: {len(test_df) - len(test_warm):,}"
    )

    movie_id_to_prob_map, item_probs_tensor = compute_item_sampling_probabilities(
        train_df=train_df,
        movie_map=movie_map,
        smoothing_alpha=smoothing_alpha,
    )

    return (
        train_df,
        val_warm,
        test_warm,
        user_map,
        movie_map,
        movie_id_to_prob_map,
        item_probs_tensor,
    )


def build_interaction_indices(
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    user_map: Dict[int, int],
    movie_map: Dict[int, int],
) -> Tuple[
    Dict[int, Set[int]],
    Dict[int, Set[int]],
    Dict[int, Set[int]],
    Dict[int, Set[int]],
]:
    """
    Builds internal-index lookup dictionaries for:
      1. train_user_positives: Known training positives per user (for training false-negative
         masking and validation seen-item exclusion).
      2. train_val_user_positives: Known train + val positives per user (for test seen-item exclusion).
      3. val_ground_truth: Validation target items per user.
      4. test_ground_truth: Test target items per user.
    """
    def _df_to_user_item_sets(df: pl.DataFrame) -> Dict[int, Set[int]]:
        grouped = df.group_by("userId").agg(pl.col("movieId"))
        result: Dict[int, Set[int]] = {}
        for uid, mids in zip(grouped["userId"].to_list(), grouped["movieId"].to_list()):
            if uid in user_map:
                u_idx = user_map[uid]
                result[u_idx] = {movie_map[m] for m in mids if m in movie_map}
        return result

    train_user_positives = _df_to_user_item_sets(train_df)
    val_ground_truth = _df_to_user_item_sets(val_df)
    test_ground_truth = _df_to_user_item_sets(test_df)

    train_val_user_positives: Dict[int, Set[int]] = {
        u: set(items) for u, items in train_user_positives.items()
    }
    for u, val_items in val_ground_truth.items():
        train_val_user_positives.setdefault(u, set()).update(val_items)

    print(
        f"Indexed interactions for {len(train_user_positives):,} train users, "
        f"{len(val_ground_truth):,} val users, {len(test_ground_truth):,} test users."
    )
    return (
        train_user_positives,
        train_val_user_positives,
        val_ground_truth,
        test_ground_truth,
    )


def extract_movie_metadata_and_user_history(
    train_df: pl.DataFrame,
    movies_df: pl.DataFrame,
    user_map: Dict[int, int],
    movie_map: Dict[int, int],
    max_history_len: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """
    Extracts:
      - movie_genre_features: [num_movies, num_genres] multi-hot tensor
      - movie_year_features: [num_movies] standardized release year tensor
      - user_history_padded: [num_users, max_history_len] recent training movie indices per user
        (padded with num_movies)
    """
    num_users = len(user_map)
    num_movies = len(movie_map)
    padding_idx = num_movies

    all_genres_set: Set[str] = set()
    raw_movie_genres: Dict[int, List[str]] = {}
    raw_movie_years: Dict[int, float] = {}

    year_pattern = re.compile(r"\((\d{4})\)\s*$")

    for row in movies_df.iter_rows(named=True):
        mid = int(row["movieId"])
        if mid not in movie_map:
            continue
        title = str(row.get("title", "") or "")
        genres_str = str(row.get("genres", "") or "")
        g_list = [g for g in genres_str.split("|") if g and g != "(no genres listed)"]
        raw_movie_genres[mid] = g_list
        all_genres_set.update(g_list)

        match = year_pattern.search(title)
        if match:
            raw_movie_years[mid] = float(match.group(1))

    genre_vocab = sorted(all_genres_set) or ["Unknown"]
    genre_to_idx = {g: i for i, g in enumerate(genre_vocab)}

    movie_genre_features = torch.zeros((num_movies, len(genre_vocab)), dtype=torch.float32)
    years_array = np.full(num_movies, np.nan, dtype=np.float32)

    for raw_mid, m_idx in movie_map.items():
        for g in raw_movie_genres.get(raw_mid, []):
            movie_genre_features[m_idx, genre_to_idx[g]] = 1.0
        if raw_mid in raw_movie_years:
            years_array[m_idx] = raw_movie_years[raw_mid]

    median_year = float(np.nanmedian(years_array)) if not np.all(np.isnan(years_array)) else 2000.0
    years_array = np.where(np.isnan(years_array), median_year, years_array)
    year_mean = float(years_array.mean())
    year_std = float(max(years_array.std(), 1.0))
    movie_year_features = torch.tensor((years_array - year_mean) / year_std, dtype=torch.float32)

    # Build chronological per-user training interaction history strictly from train_df
    user_history_padded = torch.full(
        (num_users, max_history_len), padding_idx, dtype=torch.long
    )
    sorted_train = train_df.sort(["userId", "timestamp"])
    grouped_hist = sorted_train.group_by("userId", maintain_order=True).agg(pl.col("movieId"))

    for uid, mids in zip(grouped_hist["userId"].to_list(), grouped_hist["movieId"].to_list()):
        if uid not in user_map:
            continue
        u_idx = user_map[uid]
        mapped_mids = [movie_map[m] for m in mids if m in movie_map][-max_history_len:]
        if mapped_mids:
            user_history_padded[u_idx, : len(mapped_mids)] = torch.tensor(
                mapped_mids, dtype=torch.long
            )

    print(
        f"Extracted {len(genre_vocab)} movie genres, standardized release years, "
        f"and user histories (max_len={max_history_len})."
    )
    return movie_genre_features, movie_year_features, user_history_padded, genre_vocab


def build_causal_history_index(
    train_df: pl.DataFrame,
    user_map: Dict[int, int],
    movie_map: Dict[int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Builds a compact flat chronological history index strictly from `train_df` so
    that during training, interaction k for user u only pools items watched BEFORE
    interaction k (eliminating future-item leakage inside user histories).

    Returns:
        causal_history_items: int32[N_valid] flat mapped movie indices grouped by user
            in chronological order.
        causal_user_offsets: int64[num_users] start offset of each user's sequence in
            `causal_history_items`.
        train_history_positions: int32[len(train_df)] 0-based chronological position of
            each row of `train_df` within its user's sequence (aligned 1-to-1 with
            `train_df` row order).
    """
    num_users = len(user_map)
    n_rows = len(train_df)

    # Map raw IDs to contiguous internal indices via fast Polars join/replace
    user_df = pl.DataFrame(
        {"userId": list(user_map.keys()), "_u_idx": list(user_map.values())}
    )
    movie_df = pl.DataFrame(
        {"movieId": list(movie_map.keys()), "_m_idx": list(movie_map.values())}
    )

    indexed = (
        train_df.select(["userId", "movieId", "timestamp"])
        .with_row_index("_orig_row")
        .join(user_df, on="userId", how="left")
        .join(movie_df, on="movieId", how="left")
    )

    # Sort deterministically by internal user index, timestamp, movie index
    sorted_df = indexed.sort(["_u_idx", "timestamp", "_m_idx", "_orig_row"]).with_columns(
        pl.int_range(0, pl.len()).over("_u_idx").alias("_hist_pos")
    )

    causal_history_items = torch.tensor(
        sorted_df["_m_idx"].to_numpy(), dtype=torch.int32
    )

    # Compute start offset per internal user index
    user_counts = (
        sorted_df.group_by("_u_idx")
        .len()
        .sort("_u_idx")
    )
    counts_np = np.zeros(num_users, dtype=np.int64)
    u_ids_np = user_counts["_u_idx"].to_numpy()
    u_cnt_np = user_counts["len"].to_numpy()
    counts_np[u_ids_np] = u_cnt_np

    offsets_np = np.zeros(num_users, dtype=np.int64)
    if num_users > 1:
        offsets_np[1:] = np.cumsum(counts_np[:-1])
    causal_user_offsets = torch.from_numpy(offsets_np)

    # Re-align history positions back to train_df's original row order
    pos_np = np.zeros(n_rows, dtype=np.int32)
    orig_rows = sorted_df["_orig_row"].to_numpy()
    hist_pos = sorted_df["_hist_pos"].to_numpy()
    pos_np[orig_rows] = hist_pos
    train_history_positions = torch.from_numpy(pos_np)

    print(
        f"Built causal history index: {len(causal_history_items):,} interactions "
        f"across {num_users:,} users."
    )
    return causal_history_items, causal_user_offsets, train_history_positions


def refresh_user_history(
    interactions_df: pl.DataFrame,
    user_map: Dict[int, int],
    movie_map: Dict[int, int],
    max_history_len: int = 50,
) -> torch.Tensor:
    """
    Builds an updated `[num_users, max_history_len]` padded history tensor from
    `interactions_df` (e.g. `pl.concat([train_df, val_df])`) so test-time user
    representations incorporate recent validation interactions.
    """
    num_users = len(user_map)
    padding_idx = len(movie_map)
    user_history_padded = torch.full(
        (num_users, max_history_len), padding_idx, dtype=torch.long
    )

    sorted_df = interactions_df.sort(["userId", "timestamp"])
    grouped_hist = sorted_df.group_by("userId", maintain_order=True).agg(pl.col("movieId"))

    for uid, mids in zip(grouped_hist["userId"].to_list(), grouped_hist["movieId"].to_list()):
        if uid not in user_map:
            continue
        u_idx = user_map[uid]
        mapped_mids = [movie_map[m] for m in mids if m in movie_map][-max_history_len:]
        if mapped_mids:
            user_history_padded[u_idx, : len(mapped_mids)] = torch.tensor(
                mapped_mids, dtype=torch.long
            )

    return user_history_padded


def extract_all_rated_and_disliked_items(
    ratings_path: Union[str, Path],
    train_df: pl.DataFrame,
    user_map: Dict[int, int],
    movie_map: Dict[int, int],
    val_ground_truth: Dict[int, Set[int]],
    test_ground_truth: Dict[int, Set[int]],
    positive_threshold: float = 3.5,
    dislike_threshold: float = 2.5,
    max_disliked_per_user: int = 32,
) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]], torch.Tensor, torch.Tensor]:
    """
    Extracts low-rated / watched-but-disliked interactions from raw ratings so that:
      1. Evaluation seen-item masks (`all_rated_seen_val`, `all_rated_seen_test`)
         exclude ALL movies a user already watched (including ratings < 3.5),
         preventing disliked co-watched movies from occupying Top-K slots.
      2. Training hard-negative tables (`user_disliked_padded`, `user_disliked_counts`)
         provide strictly leak-free disliked movies (`rating <= dislike_threshold`
         rated at or before each user's max training timestamp) for vectorized
         GPU hard-negative sampling.
    """
    ratings_df = pl.read_csv(ratings_path)
    num_users = len(user_map)

    user_df = pl.DataFrame(
        {"userId": list(user_map.keys()), "_u_idx": list(user_map.values())}
    )
    movie_df = pl.DataFrame(
        {"movieId": list(movie_map.keys()), "_m_idx": list(movie_map.values())}
    )

    # Filter to warm-start users & eligible catalog items
    warm_ratings = (
        ratings_df.select(["userId", "movieId", "rating", "timestamp"])
        .join(user_df, on="userId", how="inner")
        .join(movie_df, on="movieId", how="inner")
    )

    # 1. All watched-but-non-positive movies (rating < positive_threshold)
    below_pos = warm_ratings.filter(pl.col("rating") < positive_threshold)
    grouped_below = below_pos.group_by("_u_idx").agg(pl.col("_m_idx"))
    disliked_all_by_user: Dict[int, Set[int]] = {
        int(u): set(int(m) for m in mids)
        for u, mids in zip(
            grouped_below["_u_idx"].to_list(), grouped_below["_m_idx"].to_list()
        )
    }

    # Build positive train sets for fast union
    train_indexed = (
        train_df.select(["userId", "movieId", "timestamp"])
        .join(user_df, on="userId", how="inner")
        .join(movie_df, on="movieId", how="inner")
    )
    grouped_train_pos = train_indexed.group_by("_u_idx").agg(pl.col("_m_idx"))
    train_pos_sets: Dict[int, Set[int]] = {
        int(u): set(int(m) for m in mids)
        for u, mids in zip(
            grouped_train_pos["_u_idx"].to_list(), grouped_train_pos["_m_idx"].to_list()
        )
    }

    all_rated_seen_val: Dict[int, Set[int]] = {}
    all_rated_seen_test: Dict[int, Set[int]] = {}
    for u_idx in range(num_users):
        pos_train = train_pos_sets.get(u_idx, set())
        neg_all = disliked_all_by_user.get(u_idx, set())
        val_gt = val_ground_truth.get(u_idx, set())
        test_gt = test_ground_truth.get(u_idx, set())

        seen_v = (pos_train | neg_all) - val_gt - test_gt
        seen_t = (pos_train | val_gt | neg_all) - test_gt
        if seen_v:
            all_rated_seen_val[u_idx] = seen_v
        if seen_t:
            all_rated_seen_test[u_idx] = seen_t

    # 2. Strictly causal training hard negatives (rating <= dislike_threshold & ts <= user max train ts)
    max_train_ts = train_indexed.group_by("_u_idx").agg(
        pl.col("timestamp").max().alias("_max_train_ts")
    )
    train_hard_negs = (
        warm_ratings.filter(pl.col("rating") <= dislike_threshold)
        .join(max_train_ts, on="_u_idx", how="inner")
        .filter(pl.col("timestamp") <= pl.col("_max_train_ts"))
        .sort(["_u_idx", "timestamp"], descending=[False, True])
        .group_by("_u_idx", maintain_order=True)
        .agg(pl.col("_m_idx"))
    )

    user_disliked_padded = torch.full(
        (num_users, max_disliked_per_user), -1, dtype=torch.long
    )
    user_disliked_counts = torch.zeros(num_users, dtype=torch.long)

    for u_idx, mids in zip(
        train_hard_negs["_u_idx"].to_list(), train_hard_negs["_m_idx"].to_list()
    ):
        u_int = int(u_idx)
        forbidden = (
            train_pos_sets.get(u_int, set())
            | val_ground_truth.get(u_int, set())
            | test_ground_truth.get(u_int, set())
        )
        # Deduplicate while keeping most recent disliked movies first
        cleaned: List[int] = []
        seen_local: Set[int] = set()
        for m in mids:
            m_int = int(m)
            if m_int not in forbidden and m_int not in seen_local:
                seen_local.add(m_int)
                cleaned.append(m_int)
                if len(cleaned) >= max_disliked_per_user:
                    break
        if cleaned:
            user_disliked_padded[u_int, : len(cleaned)] = torch.tensor(
                cleaned, dtype=torch.long
            )
            user_disliked_counts[u_int] = len(cleaned)

    users_with_hard = int((user_disliked_counts > 0).sum().item())
    avg_below = (
        sum(len(s) for s in disliked_all_by_user.values()) / max(num_users, 1)
    )
    print(
        f"Extracted all-rated exclusion masks (avg {avg_below:.1f} ratings < {positive_threshold}/user) "
        f"and hard negatives <= {dislike_threshold} for {users_with_hard:,}/{num_users:,} users."
    )
    return all_rated_seen_val, all_rated_seen_test, user_disliked_padded, user_disliked_counts
