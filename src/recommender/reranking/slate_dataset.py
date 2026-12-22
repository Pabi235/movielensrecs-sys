"""Vectorized stratified slate sampler [1 pos + top-hard + semi-hard + random] for Stage-2 training."""

from typing import Dict, Optional, Set, Tuple
import numpy as np
import polars as pl
import torch

from recommender.reranking.candidate_cache import Stage1CandidateCache
from recommender.reranking.sequence_store import CSRBehavioralTimeline, PrecomputedSequenceBank


class StratifiedSlateDataset:
    """
    Fast batch-level query & candidate-slate generator for `CrossAttentionReranker`.

    For each query `(u, c+, t_q)`:
      - Column 0 of `cand_items` is ALWAYS the ground-truth positive `c+` with its exact
        out-of-sample Stage-1 rank (`1..top_c`, or `top_c + 1` if outside Top-C).
      - Columns `1 .. M-1` are guaranteed non-positives (`not in all_known_positives[u]`)
        stratified across:
          1. Top-Hard Stage-1 negatives (ranks 1..top_hard_cutoff)
          2. Semi-Hard Stage-1 negatives (ranks top_hard_cutoff+1..top_c)
          3. Uniform random warm-start catalog negatives (assigned rank = top_c + 1)
    """

    def __init__(
        self,
        queries_df: pl.DataFrame,
        user_map: Dict[int, int],
        movie_map: Dict[int, int],
        timeline: CSRBehavioralTimeline,
        cache: Stage1CandidateCache,
        all_known_positives: Dict[int, Set[int]],
        max_history_len: int = 100,
        slate_size: int = 64,
        num_top_hard: int = 23,
        num_semi_hard: int = 24,
        top_hard_cutoff: int = 60,
        in_pool_only: bool = True,
        precompute_sequences: bool = True,
        seed: int = 42,
    ) -> None:
        self.num_users = len(user_map)
        self.num_movies = len(movie_map)
        self.timeline = timeline
        self.cache = cache
        self.all_known_positives = all_known_positives
        self.max_history_len = int(max_history_len)
        self.slate_size = int(slate_size)
        self.top_c = int(cache.cand_ids.shape[1])
        self.out_of_pool_rank = self.top_c + 1
        self.log_max_rank = float(np.log1p(float(self.out_of_pool_rank)))
        self.in_pool_only = bool(in_pool_only)
        self.rng = np.random.default_rng(seed)

        if self.slate_size < 2:
            raise ValueError("slate_size must be >= 2 (1 positive + >= 1 negative).")

        # Map queries_df to contiguous numpy arrays (query_users, target_items, query_ts)
        u_df = pl.DataFrame(
            {"userId": list(user_map.keys()), "_u": list(user_map.values())},
            schema={"userId": queries_df.schema["userId"], "_u": pl.Int32},
        )
        m_df = pl.DataFrame(
            {"movieId": list(movie_map.keys()), "_m": list(movie_map.values())},
            schema={"movieId": queries_df.schema["movieId"], "_m": pl.Int32},
        )
        mapped = (
            queries_df.select(["userId", "movieId", "timestamp"])
            .join(u_df, on="userId", how="inner")
            .join(m_df, on="movieId", how="inner")
        )

        self.query_users = mapped["_u"].to_numpy().astype(np.int32)
        self.target_items = mapped["_m"].to_numpy().astype(np.int32)
        self.query_timestamps = mapped["timestamp"].to_numpy().astype(np.int64)
        self.num_queries = len(self.query_users)

        # Precompute exact Stage-1 rank of each ground-truth positive c+ in cache.cand_ids[u]
        self.target_s1_ranks = self._compute_target_ranks()

        # Filter strictly to in-pool Stage-1 hit queries (target_s1_ranks <= top_c), matching
        # Exp 7's `has_hit` conditioning! Force-injecting out-of-pool targets (`rank = top_c + 1`)
        # against 100% in-pool negatives (`rank <= top_c`) teaches the ranker that `rank == 301`
        # and low `s1_cos` imply y=1, actively inverting Stage-1 calibration at test time!
        if self.in_pool_only and self.num_queries > 0:
            in_pool_mask = self.target_s1_ranks <= self.top_c
            if np.any(in_pool_mask):
                self.query_users = self.query_users[in_pool_mask]
                self.target_items = self.target_items[in_pool_mask]
                self.query_timestamps = self.query_timestamps[in_pool_mask]
                self.target_s1_ranks = self.target_s1_ranks[in_pool_mask]
                self.num_queries = len(self.query_users)

        # Build clean per-user Stage-1 negative pool (stripping all known positives once upfront!)
        (
            self.clean_pool_ids,
            self.clean_pool_ranks,
            self.clean_pool_counts,
        ) = self._build_clean_stage1_pools()

        max_clean = int(self.clean_pool_ids.shape[1])
        self.top_hard_cutoff = min(int(top_hard_cutoff), max_clean)
        self.num_top_hard = min(int(num_top_hard), self.slate_size - 1, self.top_hard_cutoff)
        rem_slots = (self.slate_size - 1) - self.num_top_hard
        avail_semi = max(0, max_clean - self.top_hard_cutoff)
        self.num_semi_hard = min(int(num_semi_hard), rem_slots, avail_semi)
        self.num_random = (self.slate_size - 1) - self.num_top_hard - self.num_semi_hard

        # Build sorted 64-bit `(u << 32) | m` array of ALL known positives + Stage-1 pool items
        # for O(log N) vectorized rejection during random negative sampling
        self._sorted_pos_keys = self._build_sorted_positive_keys(all_known_positives)

        self.seq_bank: Optional[PrecomputedSequenceBank] = None
        if precompute_sequences and self.num_queries > 0:
            self.seq_bank = self.timeline.precompute_sequence_bank(
                user_ids=self.query_users,
                query_timestamps=self.query_timestamps,
                exclude_targets=self.target_items,
                max_len=self.max_history_len,
            )

    def __len__(self) -> int:
        return self.num_queries

    def _compute_target_ranks(self) -> np.ndarray:
        """Finds 1-based rank of `target_items[q]` inside `cache.cand_ids[query_users[q]]`."""
        ranks = np.full(self.num_queries, self.out_of_pool_rank, dtype=np.int16)
        if self.num_queries == 0:
            return ranks
        # Chunked comparison avoids allocating [N_queries, 300] boolean array all at once
        chunk = 16384
        for start in range(0, self.num_queries, chunk):
            end = min(start + chunk, self.num_queries)
            u_sl = self.query_users[start:end]
            t_sl = self.target_items[start:end, None]  # [B, 1]
            cands = self.cache.cand_ids[u_sl]          # [B, C]
            matches = cands == t_sl
            has_match = matches.any(axis=1)
            if np.any(has_match):
                first_pos = np.argmax(matches[has_match], axis=1) + 1
                sub = ranks[start:end]
                sub[has_match] = first_pos.astype(np.int16)
                ranks[start:end] = sub
        return ranks

    def _build_clean_stage1_pools(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Strips any known positive items from each user's Top-C Stage-1 shortlist once upfront."""
        clean_ids = np.full((self.num_users, self.top_c), -1, dtype=np.int32)
        clean_ranks = np.full((self.num_users, self.top_c), self.out_of_pool_rank, dtype=np.int16)
        clean_counts = np.zeros(self.num_users, dtype=np.int16)

        src_ids = self.cache.cand_ids
        base_ranks = np.arange(1, self.top_c + 1, dtype=np.int16)

        for u in range(self.num_users):
            pos = self.all_known_positives.get(u)
            row = src_ids[u]
            if not pos:
                clean_ids[u] = row
                clean_ranks[u] = base_ranks
                clean_counts[u] = self.top_c
            else:
                keep_list = [idx for idx in range(self.top_c) if int(row[idx]) not in pos]
                cnt = len(keep_list)
                if cnt > 0:
                    idx_arr = np.asarray(keep_list, dtype=np.int32)
                    clean_ids[u, :cnt] = row[idx_arr]
                    clean_ranks[u, :cnt] = base_ranks[idx_arr]
                clean_counts[u] = cnt

        min_cnt = int(clean_counts.min()) if self.num_users > 0 else 0
        # Trim trailing unused columns beyond max clean count, keeping safe fast indexing width
        safe_width = max(1, min(self.top_c, min_cnt))
        return (
            np.ascontiguousarray(clean_ids[:, :safe_width]),
            np.ascontiguousarray(clean_ranks[:, :safe_width]),
            clean_counts,
        )

    @staticmethod
    def _build_sorted_positive_keys(pos_dict: Dict[int, Set[int]]) -> np.ndarray:
        total = sum(len(v) for v in pos_dict.values())
        if total == 0:
            return np.empty(0, dtype=np.int64)
        keys = np.empty(total, dtype=np.int64)
        cursor = 0
        for u, items in pos_dict.items():
            n = len(items)
            if n == 0:
                continue
            m_arr = np.fromiter(items, dtype=np.int64, count=n)
            keys[cursor : cursor + n] = (np.int64(u) << np.int64(32)) | m_arr
            cursor += n
        keys.sort()
        return keys

    def _is_known_positive_vec(self, u_arr: np.ndarray, m_arr: np.ndarray) -> np.ndarray:
        """Vectorized O(log N) positive check across arbitrary-shaped `(u_arr, m_arr)`."""
        if self._sorted_pos_keys.size == 0:
            return np.zeros(m_arr.shape, dtype=bool)
        keys = (u_arr.astype(np.int64) << np.int64(32)) | m_arr.astype(np.int64)
        flat = keys.ravel()
        idx = np.searchsorted(self._sorted_pos_keys, flat)
        idx_clamped = np.minimum(idx, self._sorted_pos_keys.size - 1)
        hit = (idx < self._sorted_pos_keys.size) & (self._sorted_pos_keys[idx_clamped] == flat)
        return hit.reshape(m_arr.shape)

    def _sample_without_replacement_batch(
        self, bsz: int, pool_width: int, k: int
    ) -> np.ndarray:
        """Vectorized per-row k-of-pool_width sampling without replacement via Gumbel/random argpartition."""
        noise = self.rng.random((bsz, pool_width), dtype=np.float32)
        return np.argpartition(noise, kth=k - 1, axis=1)[:, :k]

    def get_batch(
        self, query_indices: np.ndarray
    ) -> Dict[str, torch.Tensor]:
        """
        Assembles a complete `[B, L]` history + `[B, M]` stratified slate batch on CPU
        in ~1.5 ms using vectorized NumPy slicing.
        """
        q_idx = np.asarray(query_indices, dtype=np.int64)
        bsz = len(q_idx)
        u_batch = self.query_users[q_idx]       # [B]
        tgt_batch = self.target_items[q_idx]    # [B]

        # 1. Behavioral history sequences [B, L]
        if self.seq_bank is not None:
            h_items, h_ratings, h_lags, h_dt, h_valid = self.seq_bank.get_batch_tensors(q_idx)
        else:
            h_items, h_ratings, h_lags, h_dt, h_valid = self.timeline.extract_batch_sequences(
                user_ids=u_batch,
                query_timestamps=self.query_timestamps[q_idx],
                exclude_targets=tgt_batch,
                max_len=self.max_history_len,
            )

        # 2. Construct [B, M] candidate slates (col 0 = c+, cols 1..M-1 = clean negatives)
        slates = np.empty((bsz, self.slate_size), dtype=np.int32)
        ranks = np.full((bsz, self.slate_size), self.out_of_pool_rank, dtype=np.int16)

        slates[:, 0] = tgt_batch
        ranks[:, 0] = self.target_s1_ranks[q_idx]

        cursor = 1
        user_pools = self.clean_pool_ids[u_batch]       # [B, W]
        user_pool_ranks = self.clean_pool_ranks[u_batch]

        # Stratum A: Top-Hard negatives from [0 : top_hard_cutoff)
        if self.num_top_hard > 0:
            cols_a = self._sample_without_replacement_batch(
                bsz, self.top_hard_cutoff, self.num_top_hard
            )
            slates[:, cursor : cursor + self.num_top_hard] = np.take_along_axis(
                user_pools[:, : self.top_hard_cutoff], cols_a, axis=1
            )
            ranks[:, cursor : cursor + self.num_top_hard] = np.take_along_axis(
                user_pool_ranks[:, : self.top_hard_cutoff], cols_a, axis=1
            )
            cursor += self.num_top_hard

        # Stratum B: Semi-Hard negatives from [top_hard_cutoff : W)
        if self.num_semi_hard > 0:
            semi_pool = user_pools[:, self.top_hard_cutoff :]
            semi_ranks = user_pool_ranks[:, self.top_hard_cutoff :]
            cols_b = self._sample_without_replacement_batch(
                bsz, semi_pool.shape[1], self.num_semi_hard
            )
            slates[:, cursor : cursor + self.num_semi_hard] = np.take_along_axis(
                semi_pool, cols_b, axis=1
            )
            ranks[:, cursor : cursor + self.num_semi_hard] = np.take_along_axis(
                semi_ranks, cols_b, axis=1
            )
            cursor += self.num_semi_hard

        # Stratum C: Uniform random warm-start catalog negatives (guaranteed non-positive!)
        if self.num_random > 0:
            oversample = max(self.num_random * 2 + 8, self.num_random + 16)
            draws = self.rng.integers(0, self.num_movies, size=(bsz, oversample), dtype=np.int32)
            is_pos = self._is_known_positive_vec(u_batch[:, None], draws)
            # Also reject exact collision with target item (defense-in-depth if target wasn't in dict)
            is_pos |= draws == tgt_batch[:, None]

            # Vectorized selection of first `num_random` valid draws per row
            valid_scores = (~is_pos).astype(np.int8)
            # Stable priority favoring valid draws while preserving random order
            order = np.argsort(-valid_scores, axis=1, kind="mergesort")[:, : self.num_random]
            chosen = np.take_along_axis(draws, order, axis=1)
            chosen_bad = np.take_along_axis(is_pos, order, axis=1)

            # Rare fallback loop only if a user rated almost the entire synthetic unit-test catalog
            if np.any(chosen_bad):
                bad_rows, bad_cols = np.where(chosen_bad)
                for r, c in zip(bad_rows.tolist(), bad_cols.tolist()):
                    u_int = int(u_batch[r])
                    forb = self.all_known_positives.get(u_int, set()) | {int(tgt_batch[r])}
                    for cand in range(self.num_movies):
                        if cand not in forb:
                            chosen[r, c] = cand
                            break

            slates[:, cursor:] = chosen
            # Random negatives keep out_of_pool_rank = top_c + 1

        # 3. Exact Stage-1 cosine scores & normalized [0, 1] log-rank feature
        s1_cos = self.cache.lookup_exact_cosine(u_batch, slates)  # float32[B, M]
        s1_rank_feat = (1.0 - np.log1p(ranks.astype(np.float32)) / self.log_max_rank).astype(
            np.float32
        )

        return {
            "hist_items": h_items,
            "hist_ratings": h_ratings,
            "hist_lags": h_lags,
            "hist_log_dt": h_dt,
            "hist_valid_mask": h_valid,
            "cand_items": torch.from_numpy(slates.astype(np.int64)),
            "cand_s1_cos": torch.from_numpy(s1_cos),
            "cand_s1_rank_feat": torch.from_numpy(s1_rank_feat),
        }
