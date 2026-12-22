"""Compact CSR full-rating (0.5★ to 5.0★) causal behavioral timeline store for Stage-2 reranking."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import polars as pl
import torch


@dataclass
class PrecomputedSequenceBank:
    """
    Compact in-memory bank of pre-extracted [N, max_len] sequences (e.g. for fast
    repeated Validation epochs or multi-epoch Stage-2 training without re-slicing CSR).
    Memory footprint for 137K users x L=100: ~1.5 MB + ~110 MB = ~112 MB total.
    """

    hist_items: np.ndarray       # int32[N, L]
    hist_ratings: np.ndarray     # int8[N, L]
    hist_lags: np.ndarray        # int16[N, L]
    hist_log_dt: np.ndarray      # float16[N, L]
    hist_valid_mask: np.ndarray  # bool[N, L]

    def get_batch_tensors(
        self, row_indices: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slices `row_indices` into PyTorch CPU tensors ready for `.to(device)`."""
        return (
            torch.from_numpy(self.hist_items[row_indices].astype(np.int64, copy=False)),
            torch.from_numpy(self.hist_ratings[row_indices].astype(np.int64, copy=False)),
            torch.from_numpy(self.hist_lags[row_indices].astype(np.int64, copy=False)),
            torch.from_numpy(self.hist_log_dt[row_indices].astype(np.float32, copy=False)),
            torch.from_numpy(self.hist_valid_mask[row_indices]),
        )


@dataclass
class CSRBehavioralTimeline:
    """
    Compact flat CSR store of warm-start rated interactions (0.5★ to 5.0★)
    sorted chronologically per internal user index `u_idx in [0, num_users)`.

    Arrays:
      - user_offsets: int64[num_users + 1] where user u owns slice [offsets[u], offsets[u+1])
      - items:        int32[N_total] mapped movie indices in [0, num_movies)
      - rating_bins:  int8[N_total] discrete half-star bucket round(2 * rating) in [1..10] (0 = PAD)
      - timestamps:   int64[N_total] Unix epoch seconds, non-decreasing within each user slice
    """

    user_offsets: np.ndarray
    items: np.ndarray
    rating_bins: np.ndarray
    timestamps: np.ndarray
    num_users: int
    num_movies: int
    padding_item_idx: int

    @classmethod
    def from_dataframe(
        cls,
        ratings_df: pl.DataFrame,
        user_map: Dict[int, int],
        movie_map: Dict[int, int],
        max_timestamp_per_user: Optional[Dict[int, int]] = None,
        min_rating: Optional[float] = None,
    ) -> "CSRBehavioralTimeline":
        """
        Builds a chronologically sorted CSR timeline from a Polars DataFrame containing
        `["userId", "movieId", "rating", "timestamp"]` (or `"rating"` synthesized as 4.0 if absent).
        """
        num_users = len(user_map)
        num_movies = len(movie_map)

        if "rating" not in ratings_df.columns:
            ratings_df = ratings_df.with_columns(pl.lit(4.0).alias("rating"))

        df = ratings_df.select(["userId", "movieId", "rating", "timestamp"])
        if min_rating is not None:
            df = df.filter(pl.col("rating") >= float(min_rating))

        user_df = pl.DataFrame(
            {"userId": list(user_map.keys()), "_u": list(user_map.values())},
            schema={"userId": df.schema["userId"], "_u": pl.Int64},
        )
        movie_df = pl.DataFrame(
            {"movieId": list(movie_map.keys()), "_m": list(movie_map.values())},
            schema={"movieId": df.schema["movieId"], "_m": pl.Int32},
        )

        df = df.join(user_df, on="userId", how="inner").join(movie_df, on="movieId", how="inner")

        if max_timestamp_per_user is not None:
            if len(max_timestamp_per_user) > 0:
                cap_df = pl.DataFrame(
                    {
                        "_u": list(max_timestamp_per_user.keys()),
                        "_max_ts": list(max_timestamp_per_user.values()),
                    },
                    schema={"_u": pl.Int64, "_max_ts": pl.Int64},
                )
                df = df.join(cap_df, on="_u", how="inner").filter(
                    pl.col("timestamp").cast(pl.Int64) <= pl.col("_max_ts")
                )
            else:
                df = df.head(0)

        if len(df) == 0:
            return cls(
                user_offsets=np.zeros(num_users + 1, dtype=np.int64),
                items=np.empty(0, dtype=np.int32),
                rating_bins=np.empty(0, dtype=np.int8),
                timestamps=np.empty(0, dtype=np.int64),
                num_users=num_users,
                num_movies=num_movies,
                padding_item_idx=num_movies,
            )

        df = df.with_columns(
            (pl.col("rating").cast(pl.Float32) * 2.0)
            .round()
            .cast(pl.Int8)
            .clip(1, 10)
            .alias("_rbin"),
            pl.col("timestamp").cast(pl.Int64).alias("_ts"),
            pl.col("_m").cast(pl.Int32),
        ).sort(["_u", "_ts", "_m"])

        items = df["_m"].to_numpy()
        rating_bins = df["_rbin"].to_numpy()
        timestamps = df["_ts"].to_numpy()

        counts = np.zeros(num_users, dtype=np.int64)
        grouped = df.group_by("_u").len()
        counts[grouped["_u"].to_numpy()] = grouped["len"].to_numpy()

        user_offsets = np.zeros(num_users + 1, dtype=np.int64)
        np.cumsum(counts, out=user_offsets[1:])

        return cls(
            user_offsets=user_offsets,
            items=items,
            rating_bins=rating_bins,
            timestamps=timestamps,
            num_users=num_users,
            num_movies=num_movies,
            padding_item_idx=num_movies,
        )

    @classmethod
    def from_raw_ratings(
        cls,
        ratings_path: Union[str, Path],
        user_map: Dict[int, int],
        movie_map: Dict[int, int],
        max_timestamp_per_user: Optional[Dict[int, int]] = None,
        min_rating: Optional[float] = None,
    ) -> "CSRBehavioralTimeline":
        """Reads raw ratings.csv via Polars and packs contiguous chronological CSR arrays."""
        raw_df = pl.read_csv(
            ratings_path, columns=["userId", "movieId", "rating", "timestamp"]
        )
        return cls.from_dataframe(
            ratings_df=raw_df,
            user_map=user_map,
            movie_map=movie_map,
            max_timestamp_per_user=max_timestamp_per_user,
            min_rating=min_rating,
        )

    def _extract_numpy_arrays(
        self,
        user_ids: np.ndarray,
        query_timestamps: np.ndarray,
        exclude_targets: Optional[np.ndarray] = None,
        max_len: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Core NumPy causal window extractor shared by live batching and bank precomputation."""
        bsz = len(user_ids)
        hist_items = np.full((bsz, max_len), self.padding_item_idx, dtype=np.int32)
        hist_ratings = np.zeros((bsz, max_len), dtype=np.int8)
        hist_lags = np.full((bsz, max_len), max_len, dtype=np.int16)
        hist_log_dt = np.zeros((bsz, max_len), dtype=np.float32)
        hist_valid = np.zeros((bsz, max_len), dtype=bool)

        offsets = self.user_offsets
        all_items = self.items
        all_rbins = self.rating_bins
        all_ts = self.timestamps
        has_excl = exclude_targets is not None

        for b in range(bsz):
            u = int(user_ids[b])
            if u < 0 or u >= self.num_users:
                continue
            start = int(offsets[u])
            end = int(offsets[u + 1])
            if start >= end:
                continue

            t_q = int(query_timestamps[b])
            u_ts = all_ts[start:end]
            cutoff = int(np.searchsorted(u_ts, t_q, side="right"))
            if cutoff <= 0:
                continue

            win_end = start + cutoff
            extra_margin = 8 if has_excl else 0
            raw_start = max(start, win_end - (max_len + extra_margin))
            sl_items = all_items[raw_start:win_end]
            sl_rbins = all_rbins[raw_start:win_end]
            sl_ts = all_ts[raw_start:win_end]

            if has_excl:
                tgt = int(exclude_targets[b])
                keep = sl_items != tgt
                if not np.all(keep):
                    sl_items = sl_items[keep]
                    sl_rbins = sl_rbins[keep]
                    sl_ts = sl_ts[keep]

            if len(sl_items) > max_len:
                sl_items = sl_items[-max_len:]
                sl_rbins = sl_rbins[-max_len:]
                sl_ts = sl_ts[-max_len:]

            L_u = len(sl_items)
            if L_u == 0:
                continue

            hist_items[b, :L_u] = sl_items
            hist_ratings[b, :L_u] = sl_rbins
            # Reverse-recency lag: index L_u - 1 gets lag = 0 (most recent watched movie!)
            hist_lags[b, :L_u] = np.arange(L_u - 1, -1, -1, dtype=np.int16)
            dt_hours = np.maximum(0.0, (t_q - sl_ts).astype(np.float32) / 3600.0)
            hist_log_dt[b, :L_u] = np.log1p(dt_hours)
            hist_valid[b, :L_u] = True

        return hist_items, hist_ratings, hist_lags, hist_log_dt, hist_valid

    def extract_batch_sequences(
        self,
        user_ids: np.ndarray,
        query_timestamps: np.ndarray,
        exclude_targets: Optional[np.ndarray] = None,
        max_len: int = 100,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extracts strictly causal behavioral windows as PyTorch CPU tensors."""
        h_items, h_ratings, h_lags, h_dt, h_valid = self._extract_numpy_arrays(
            user_ids=user_ids,
            query_timestamps=query_timestamps,
            exclude_targets=exclude_targets,
            max_len=max_len,
        )
        return (
            torch.from_numpy(h_items.astype(np.int64)),
            torch.from_numpy(h_ratings.astype(np.int64)),
            torch.from_numpy(h_lags.astype(np.int64)),
            torch.from_numpy(h_dt),
            torch.from_numpy(h_valid),
        )

    def precompute_sequence_bank(
        self,
        user_ids: np.ndarray,
        query_timestamps: np.ndarray,
        exclude_targets: Optional[np.ndarray] = None,
        max_len: int = 100,
        chunk_size: int = 32768,
    ) -> PrecomputedSequenceBank:
        """
        Pre-extracts causal windows across `N` queries into a compact (~200 B/query at L=100)
        `PrecomputedSequenceBank` so multi-epoch training and validation spend ~0ms on CPU slicing.
        """
        n = len(user_ids)
        items_all = np.empty((n, max_len), dtype=np.int32)
        ratings_all = np.empty((n, max_len), dtype=np.int8)
        lags_all = np.empty((n, max_len), dtype=np.int16)
        dt_all = np.empty((n, max_len), dtype=np.float16)
        valid_all = np.empty((n, max_len), dtype=bool)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            excl = exclude_targets[start:end] if exclude_targets is not None else None
            hi, hr, hl, hd, hv = self._extract_numpy_arrays(
                user_ids=user_ids[start:end],
                query_timestamps=query_timestamps[start:end],
                exclude_targets=excl,
                max_len=max_len,
            )
            items_all[start:end] = hi
            ratings_all[start:end] = hr
            lags_all[start:end] = hl
            dt_all[start:end] = hd.astype(np.float16)
            valid_all[start:end] = hv

        return PrecomputedSequenceBank(
            hist_items=items_all,
            hist_ratings=ratings_all,
            hist_lags=lags_all,
            hist_log_dt=dt_all,
            hist_valid_mask=valid_all,
        )


def compute_user_max_timestamps(
    interactions_df: pl.DataFrame,
    user_map: Dict[int, int],
) -> Tuple[Dict[int, int], np.ndarray]:
    """
    Computes each warm-start user's maximum interaction timestamp inside `interactions_df`.
    Returns:
      - ts_dict: Dict[u_idx, max_ts] for capping `CSRBehavioralTimeline`
      - ts_arr:  int64[num_users] array of per-user cutoff timestamps
    """
    num_users = len(user_map)
    user_df = pl.DataFrame(
        {"userId": list(user_map.keys()), "_u": list(user_map.values())},
        schema={"userId": interactions_df.schema["userId"], "_u": pl.Int64},
    )
    agg = (
        interactions_df.select(["userId", "timestamp"])
        .join(user_df, on="userId", how="inner")
        .group_by("_u")
        .agg(pl.col("timestamp").cast(pl.Int64).max().alias("_max_ts"))
    )
    u_np = agg["_u"].to_numpy()
    ts_np = agg["_max_ts"].to_numpy()
    ts_arr = np.zeros(num_users, dtype=np.int64)
    ts_arr[u_np] = ts_np
    ts_dict = {int(u): int(t) for u, t in zip(u_np.tolist(), ts_np.tolist())}
    return ts_dict, ts_arr
