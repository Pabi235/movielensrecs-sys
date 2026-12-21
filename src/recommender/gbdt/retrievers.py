"""Pure classical (non-neural) multi-signal Stage-1 candidate retrievers for Exp 7."""

from typing import Dict, List, Optional, Set, Tuple
import time
import numpy as np
import polars as pl
from scipy import linalg, sparse
from sklearn.utils.extmath import randomized_svd
import torch


def _prune_csr_top_k(mat: sparse.csr_matrix, top_k: int, by_abs: bool = False) -> sparse.csr_matrix:
    """Keeps at most `top_k` largest entries per row of a CSR matrix."""
    mat = mat.tocsr()
    n_rows, n_cols = mat.shape
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data

    new_indptr = np.zeros(n_rows + 1, dtype=np.int32)
    out_indices: List[np.ndarray] = []
    out_data: List[np.ndarray] = []

    for r in range(n_rows):
        start, end = indptr[r], indptr[r + 1]
        length = end - start
        if length == 0:
            new_indptr[r + 1] = new_indptr[r]
            continue
        row_idx = indices[start:end]
        row_dat = data[start:end]
        if length > top_k:
            key = np.abs(row_dat) if by_abs else row_dat
            keep = np.argpartition(key, -top_k)[-top_k:]
            row_idx = row_idx[keep]
            row_dat = row_dat[keep]
        out_indices.append(row_idx)
        out_data.append(row_dat)
        new_indptr[r + 1] = new_indptr[r] + len(row_idx)

    if out_indices:
        cat_idx = np.concatenate(out_indices).astype(np.int32, copy=False)
        cat_dat = np.concatenate(out_data).astype(np.float32, copy=False)
    else:
        cat_idx = np.empty(0, dtype=np.int32)
        cat_dat = np.empty(0, dtype=np.float32)

    pruned = sparse.csr_matrix((cat_dat, cat_idx, new_indptr), shape=(n_rows, n_cols))
    pruned.sort_indices()
    return pruned


class ClassicalRetrieverSuite:
    """
    100% non-neural multi-signal classical Stage-1 retrieval suite combining:
      1. EASE^R (closed-form ridge-regularized item-item linear regression, Steck WWW 2019)
      2. Directional Sequential Co-Visitation (session-time-decayed lag 1..5 transitions)
      3. Asymmetric Cosine Item-Item Collaborative Filtering (inverse-user-degree weighted)
      4. BM25-weighted TruncatedSVD (128-dim classical matrix factorization)
      5. Global item popularity fallback
    """

    def __init__(
        self,
        num_users: int,
        num_movies: int,
        ease_max_items: int = 12000,
        ease_reg: float = 500.0,
        ease_top_k: int = 250,
        seq_top_k: int = 150,
        cf_top_k: int = 200,
        svd_dim: int = 128,
        seed: int = 42,
    ):
        self.num_users = num_users
        self.num_movies = num_movies
        self.ease_max_items = min(ease_max_items, num_movies)
        self.ease_reg = float(ease_reg)
        self.ease_top_k = int(ease_top_k)
        self.seq_top_k = int(seq_top_k)
        self.cf_top_k = int(cf_top_k)
        self.svd_dim = min(int(svd_dim), max(min(num_users, num_movies) - 1, 2))
        self.seed = int(seed)

        # Fitted artifacts
        self.B_ease: Optional[sparse.csr_matrix] = None
        self.T_seq: Optional[sparse.csr_matrix] = None
        self.S_cf: Optional[sparse.csr_matrix] = None
        self.U_svd: Optional[np.ndarray] = None
        self.V_svd: Optional[np.ndarray] = None
        self.U_svd_norm: Optional[np.ndarray] = None
        self.V_svd_norm: Optional[np.ndarray] = None
        self.U_recent_svd_norm: Optional[np.ndarray] = None

        # User profile sparse matrices
        self.U_all: Optional[sparse.csr_matrix] = None
        self.U_recency: Optional[sparse.csr_matrix] = None
        self.U_last5: Optional[sparse.csr_matrix] = None
        self.U_last1: Optional[sparse.csr_matrix] = None
        self.U_5star: Optional[sparse.csr_matrix] = None
        self.U_disliked: Optional[sparse.csr_matrix] = None

        # Item popularity array
        self.item_counts: Optional[np.ndarray] = None
        self.item_pop_score: Optional[np.ndarray] = None

    def fit(
        self,
        fit_df: pl.DataFrame,
        user_map: Dict[int, int],
        movie_map: Dict[int, int],
        raw_ratings_df: Optional[pl.DataFrame] = None,
        dislike_threshold: float = 2.5,
    ) -> "ClassicalRetrieverSuite":
        """Fits all classical retrievers and user history matrices strictly on `fit_df`."""
        t_all = time.perf_counter()
        user_df = pl.DataFrame({"userId": list(user_map.keys()), "_u": list(user_map.values())})
        movie_df = pl.DataFrame({"movieId": list(movie_map.keys()), "_m": list(movie_map.values())})

        cols = ["userId", "movieId", "timestamp"] + (["rating"] if "rating" in fit_df.columns else [])
        indexed = (
            fit_df.select(cols)
            .join(user_df, on="userId", how="inner")
            .join(movie_df, on="movieId", how="inner")
            .sort(["_u", "timestamp", "_m"])
        )

        u_arr = indexed["_u"].to_numpy().astype(np.int32, copy=False)
        m_arr = indexed["_m"].to_numpy().astype(np.int32, copy=False)
        ts_arr = indexed["timestamp"].to_numpy().astype(np.int64, copy=False)
        r_arr = (
            indexed["rating"].to_numpy().astype(np.float32, copy=False)
            if "rating" in indexed.columns
            else np.full(len(u_arr), 4.0, dtype=np.float32)
        )

        self.item_counts = np.bincount(m_arr, minlength=self.num_movies).astype(np.float32)
        self.item_pop_score = np.log1p(self.item_counts) / max(float(np.log1p(self.item_counts.max())), 1.0)

        # 1. Build multi-window user history matrices
        self._build_user_matrices(
            u_arr, m_arr, ts_arr, r_arr, user_df, movie_df, raw_ratings_df, dislike_threshold
        )

        # 2. Fit EASE^R closed-form linear CF
        t0 = time.perf_counter()
        self.B_ease = self._fit_ease()
        print(f"  [Retriever 1/4] EASE^R ({self.ease_max_items:,} items, reg={self.ease_reg}) fit in {time.perf_counter() - t0:.2f}s | nnz={self.B_ease.nnz:,}")

        # 3. Fit directional sequential co-visitation (lags 1..5, time-decayed)
        t0 = time.perf_counter()
        self.T_seq = self._fit_sequential_covisit(u_arr, m_arr, ts_arr)
        print(f"  [Retriever 2/4] Sequential Co-Visitation fit in {time.perf_counter() - t0:.2f}s | nnz={self.T_seq.nnz:,}")

        # 4. Fit asymmetric cosine Item-Item CF
        t0 = time.perf_counter()
        self.S_cf = self._fit_item_cf()
        print(f"  [Retriever 3/4] Asymmetric Cosine Item-CF fit in {time.perf_counter() - t0:.2f}s | nnz={self.S_cf.nnz:,}")

        # 5. Fit BM25-weighted TruncatedSVD
        t0 = time.perf_counter()
        self._fit_svd()
        print(f"  [Retriever 4/4] BM25 TruncatedSVD (d={self.svd_dim}) fit in {time.perf_counter() - t0:.2f}s")

        print(f"ClassicalRetrieverSuite fit complete in {time.perf_counter() - t_all:.2f}s.")
        return self

    def _build_user_matrices(
        self,
        u_arr: np.ndarray,
        m_arr: np.ndarray,
        ts_arr: np.ndarray,
        r_arr: np.ndarray,
        user_df: pl.DataFrame,
        movie_df: pl.DataFrame,
        raw_ratings_df: Optional[pl.DataFrame],
        dislike_threshold: float,
    ) -> None:
        n = len(u_arr)
        shape = (self.num_users, self.num_movies)

        # Full binary positive history
        ones = np.ones(n, dtype=np.float32)
        self.U_all = sparse.csr_matrix((ones, (u_arr, m_arr)), shape=shape)
        self.U_all.data[:] = 1.0

        # Compute reverse chronological rank within each user (0 = most recent)
        # Since u_arr is sorted ascending, find user boundaries in O(N)
        if n > 0:
            change = np.empty(n, dtype=bool)
            change[:-1] = u_arr[:-1] != u_arr[1:]
            change[-1] = True
            ends = np.flatnonzero(change)  # last index of each user's block
            starts = np.empty_like(ends)
            starts[0] = 0
            starts[1:] = ends[:-1] + 1
            lengths = ends - starts + 1
            block_end_per_row = np.repeat(ends, lengths)
            rev_rank = block_end_per_row - np.arange(n, dtype=np.int64)
        else:
            rev_rank = np.empty(0, dtype=np.int64)

        # Exponentially recency-decayed last 30 movies (gamma = 0.88)
        m30 = rev_rank < 30
        w30 = (0.88 ** rev_rank[m30]).astype(np.float32)
        u_rec = sparse.csr_matrix((w30, (u_arr[m30], m_arr[m30])), shape=shape)
        # Normalize each user's recency weights to sum to 1 (scale-invariant across history lengths)
        row_sums = np.asarray(u_rec.sum(axis=1)).ravel()
        inv_sums = np.where(row_sums > 0, 1.0 / np.maximum(row_sums, 1e-8), 0.0).astype(np.float32)
        self.U_recency = sparse.diags(inv_sums) @ u_rec

        # Last 5 movies (gamma = 0.75)
        m5 = rev_rank < 5
        w5 = (0.75 ** rev_rank[m5]).astype(np.float32)
        u_l5 = sparse.csr_matrix((w5, (u_arr[m5], m_arr[m5])), shape=shape)
        rs5 = np.asarray(u_l5.sum(axis=1)).ravel()
        inv5 = np.where(rs5 > 0, 1.0 / np.maximum(rs5, 1e-8), 0.0).astype(np.float32)
        self.U_last5 = sparse.diags(inv5) @ u_l5

        # Very last movie (rev_rank == 0)
        m1 = rev_rank == 0
        self.U_last1 = sparse.csr_matrix(
            (np.ones(int(m1.sum()), dtype=np.float32), (u_arr[m1], m_arr[m1])),
            shape=shape,
        )

        # High-rated favorites (rating >= 4.5)
        m_fav = r_arr >= 4.5
        self.U_5star = sparse.csr_matrix(
            (np.ones(int(m_fav.sum()), dtype=np.float32), (u_arr[m_fav], m_arr[m_fav])),
            shape=shape,
        )
        self.U_5star.data[:] = 1.0

        # Strictly causal disliked items (rating <= dislike_threshold & ts <= user's max fit timestamp)
        if raw_ratings_df is not None and n > 0:
            max_ts_per_user = np.full(self.num_users, -1, dtype=np.int64)
            np.maximum.at(max_ts_per_user, u_arr, ts_arr)
            max_ts_df = pl.DataFrame({
                "_u": np.arange(self.num_users, dtype=np.int64),
                "_max_ts": max_ts_per_user,
            })
            dis_df = (
                raw_ratings_df.filter(pl.col("rating") <= dislike_threshold)
                .select(["userId", "movieId", "timestamp"])
                .join(user_df, on="userId", how="inner")
                .join(movie_df, on="movieId", how="inner")
                .join(max_ts_df, on="_u", how="inner")
                .filter((pl.col("_max_ts") >= 0) & (pl.col("timestamp") <= pl.col("_max_ts")))
            )
            du = dis_df["_u"].to_numpy().astype(np.int32, copy=False)
            dm = dis_df["_m"].to_numpy().astype(np.int32, copy=False)
            u_dis = sparse.csr_matrix((np.ones(len(du), dtype=np.float32), (du, dm)), shape=shape)
            u_dis.data[:] = 1.0
            # Normalize by sqrt(count) so prolific haters don't blow up penalty scale
            d_cnt = np.asarray(u_dis.sum(axis=1)).ravel()
            inv_d = np.where(d_cnt > 0, 1.0 / np.sqrt(np.maximum(d_cnt, 1.0)), 0.0).astype(np.float32)
            self.U_disliked = sparse.diags(inv_d) @ u_dis
        else:
            self.U_disliked = sparse.csr_matrix(shape, dtype=np.float32)

    def _fit_ease(self) -> sparse.csr_matrix:
        """
        Closed-form EASE^R (Steck WWW 2019):
          G = X^T X + lambda * I
          P = G^{-1}
          B = -P / diag(P),  diag(B) = 0
        Solved on the top `ease_max_items` most active items (covers >99.6% of ML-20M interactions)
        and embedded back into the full `[num_movies, num_movies]` CSR matrix.
        """
        assert self.U_all is not None and self.item_counts is not None
        top_items = np.argsort(-self.item_counts)[: self.ease_max_items]
        top_items.sort()
        k = len(top_items)

        # Sublinearly damp ultra-heavy users slightly before Gram matrix (helps macro NDCG!)
        user_deg = np.asarray(self.U_all.sum(axis=1)).ravel()
        u_scale = np.where(user_deg > 0, np.power(np.maximum(user_deg, 1.0), -0.15), 0.0).astype(np.float32)
        X_sub = (sparse.diags(u_scale) @ self.U_all)[:, top_items].tocsc()

        # Compute Gram matrix G = X^T X in float32
        G = (X_sub.T @ X_sub).toarray().astype(np.float32, copy=False)
        diag_idx = np.arange(k)
        G[diag_idx, diag_idx] += self.ease_reg

        if torch.cuda.is_available():
            G_t = torch.from_numpy(G).cuda()
            L_t = torch.linalg.cholesky(G_t)
            P_t = torch.cholesky_inverse(L_t)
            diag_P = torch.diagonal(P_t).clamp_min(1e-12)
            B_t = -P_t / diag_P.unsqueeze(0)
            B_t.fill_diagonal_(0.0)
            B_dense = B_t.cpu().numpy()
            del G_t, L_t, P_t, B_t
            torch.cuda.empty_cache()
        else:
            c, lower = linalg.cho_factor(G, overwrite_a=True, check_finite=False)
            P = linalg.cho_solve((c, lower), np.eye(k, dtype=np.float32), check_finite=False)
            diag_P = np.maximum(np.diag(P), 1e-12)
            B_dense = -P / diag_P[None, :]
            B_dense[diag_idx, diag_idx] = 0.0
            del P

        # Keep top `ease_top_k` entries by absolute magnitude per row (preserves both boosts & inhibitions)
        keep_k = min(self.ease_top_k, max(k - 1, 1))
        rows_list: List[np.ndarray] = []
        cols_list: List[np.ndarray] = []
        vals_list: List[np.ndarray] = []

        chunk = 512
        for start in range(0, k, chunk):
            end = min(start + chunk, k)
            blk = B_dense[start:end]  # [c, k]
            top_local = np.argpartition(np.abs(blk), -keep_k, axis=1)[:, -keep_k:]
            row_ids = np.repeat(top_items[start:end], keep_k)
            col_ids = top_items[top_local.ravel()]
            vals = np.take_along_axis(blk, top_local, axis=1).ravel()
            nz = vals != 0.0
            rows_list.append(row_ids[nz])
            cols_list.append(col_ids[nz])
            vals_list.append(vals[nz])

        del B_dense
        B_csr = sparse.csr_matrix(
            (
                np.concatenate(vals_list).astype(np.float32, copy=False),
                (
                    np.concatenate(rows_list).astype(np.int32, copy=False),
                    np.concatenate(cols_list).astype(np.int32, copy=False),
                ),
            ),
            shape=(self.num_movies, self.num_movies),
        )
        B_csr.sort_indices()
        return B_csr

    def _fit_sequential_covisit(
        self, u_arr: np.ndarray, m_arr: np.ndarray, ts_arr: np.ndarray
    ) -> sparse.csr_matrix:
        """
        Builds directional transition matrix T[a, b] from chronologically adjacent pairs
        (a = i_{u, t}, b = i_{u, t+d}) for lags d in 1..5, decayed by lag and time gap.
        """
        assert self.item_counts is not None
        shape = (self.num_movies, self.num_movies)
        acc = sparse.csr_matrix(shape, dtype=np.float32)

        for lag in (1, 2, 3, 4, 5):
            if len(u_arr) <= lag:
                break
            same_user = u_arr[:-lag] == u_arr[lag:]
            src = m_arr[:-lag][same_user]
            dst = m_arr[lag:][same_user]
            dt_days = np.maximum(ts_arr[lag:][same_user] - ts_arr[:-lag][same_user], 0) / 86400.0
            weights = ((1.0 / lag) / (1.0 + np.log1p(dt_days))).astype(np.float32)
            acc = acc + sparse.coo_matrix((weights, (src, dst)), shape=shape).tocsr()

        acc.setdiag(0.0)
        acc.eliminate_zeros()

        # Asymmetric normalization: favors informative transitions without crushing popular targets
        row_norm = np.power(self.item_counts + 5.0, -0.50).astype(np.float32)
        col_norm = np.power(self.item_counts + 5.0, -0.35).astype(np.float32)
        T_norm = sparse.diags(row_norm) @ acc @ sparse.diags(col_norm)
        return _prune_csr_top_k(T_norm, top_k=self.seq_top_k, by_abs=False)

    def _fit_item_cf(self) -> sparse.csr_matrix:
        """Chunked asymmetric cosine item-item collaborative filtering matrix."""
        assert self.U_all is not None
        user_deg = np.asarray(self.U_all.sum(axis=1)).ravel()
        u_w = np.where(user_deg > 0, 1.0 / np.sqrt(np.maximum(user_deg, 1.0)), 0.0).astype(np.float32)
        R = (sparse.diags(u_w) @ self.U_all).tocsc()

        item_norms = np.sqrt(np.asarray(R.multiply(R).sum(axis=0)).ravel()).astype(np.float32)
        inv_norm_row = np.where(item_norms > 0, 1.0 / np.maximum(item_norms, 1e-8), 0.0).astype(np.float32)
        inv_norm_col = np.where(item_norms > 0, np.power(np.maximum(item_norms, 1e-8), -0.75), 0.0).astype(np.float32)

        R_left = (R @ sparse.diags(inv_norm_row)).T.tocsr()   # [M, U]
        R_right = (R @ sparse.diags(inv_norm_col)).tocsc()    # [U, M]

        keep_k = min(self.cf_top_k, max(self.num_movies - 1, 1))
        chunk = 1024
        rows_list: List[np.ndarray] = []
        cols_list: List[np.ndarray] = []
        vals_list: List[np.ndarray] = []

        for start in range(0, self.num_movies, chunk):
            end = min(start + chunk, self.num_movies)
            blk = (R_left[start:end] @ R_right).toarray().astype(np.float32, copy=False)
            # Zero out self-similarity diagonal
            local_diag = np.arange(end - start)
            blk[local_diag, start + local_diag] = 0.0

            top_idx = np.argpartition(blk, -keep_k, axis=1)[:, -keep_k:]
            top_val = np.take_along_axis(blk, top_idx, axis=1)
            row_ids = np.repeat(np.arange(start, end, dtype=np.int32), keep_k)
            col_ids = top_idx.ravel().astype(np.int32, copy=False)
            vals = top_val.ravel()
            nz = vals > 0.0
            rows_list.append(row_ids[nz])
            cols_list.append(col_ids[nz])
            vals_list.append(vals[nz])

        S_csr = sparse.csr_matrix(
            (
                np.concatenate(vals_list).astype(np.float32, copy=False),
                (
                    np.concatenate(rows_list).astype(np.int32, copy=False),
                    np.concatenate(cols_list).astype(np.int32, copy=False),
                ),
            ),
            shape=(self.num_movies, self.num_movies),
        )
        S_csr.sort_indices()
        return S_csr

    def _fit_svd(self) -> None:
        """BM25 / TF-IDF weighted randomized TruncatedSVD."""
        assert self.U_all is not None and self.item_counts is not None
        idf = np.log((self.num_users + 1.0) / (self.item_counts + 1.0) + 1.0).astype(np.float32)
        user_deg = np.asarray(self.U_all.sum(axis=1)).ravel()
        avg_deg = float(max(user_deg.mean(), 1.0))
        # Okapi-BM25 row scaling (k1=1.2, b=0.75)
        bm25_row = (2.2 / (1.0 + 1.2 * (0.25 + 0.75 * user_deg / avg_deg))).astype(np.float32)
        X_bm25 = sparse.diags(bm25_row) @ self.U_all @ sparse.diags(idf)

        U, S, Vt = randomized_svd(
            X_bm25,
            n_components=self.svd_dim,
            n_iter=5,
            random_state=self.seed,
        )
        self.U_svd = (U * S[None, :]).astype(np.float32, copy=False)
        self.V_svd = Vt.T.astype(np.float32, copy=False)

        u_norms = np.maximum(np.linalg.norm(self.U_svd, axis=1, keepdims=True), 1e-8)
        v_norms = np.maximum(np.linalg.norm(self.V_svd, axis=1, keepdims=True), 1e-8)
        self.U_svd_norm = (self.U_svd / u_norms).astype(np.float32, copy=False)
        self.V_svd_norm = (self.V_svd / v_norms).astype(np.float32, copy=False)

        # Recent-history projected SVD profile (weighted average of recent movie V_svd vectors)
        assert self.U_recency is not None
        u_rec_svd = (self.U_recency @ self.V_svd).astype(np.float32, copy=False)
        ur_norms = np.maximum(np.linalg.norm(u_rec_svd, axis=1, keepdims=True), 1e-8)
        self.U_recent_svd_norm = (u_rec_svd / ur_norms).astype(np.float32, copy=False)

    def generate_candidates(
        self,
        user_ids: np.ndarray,
        seen_items: Dict[int, Set[int]],
        top_k: int = 150,
        batch_size: int = 1024,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates Top-`top_k` unseen candidate movie IDs per user by blending all 4 classical
        retrievers (EASE^R all & recency + Sequential Co-Visitation + Asymmetric Item-CF + SVD
        + popularity tie-breaker).

        Returns:
            cand_items: int32[len(user_ids), top_k] sorted descending by blended Stage-1 score
            cand_scores: float32[len(user_ids), top_k]
        """
        assert (
            self.B_ease is not None
            and self.T_seq is not None
            and self.S_cf is not None
            and self.U_svd is not None
            and self.V_svd is not None
            and self.U_all is not None
            and self.U_recency is not None
            and self.U_last5 is not None
            and self.item_pop_score is not None
        )
        user_ids = np.asarray(user_ids, dtype=np.int32)
        n_users = len(user_ids)
        k = min(int(top_k), self.num_movies)

        cand_items = np.empty((n_users, k), dtype=np.int32)
        cand_scores = np.empty((n_users, k), dtype=np.float32)

        def _row_z(mat: np.ndarray) -> np.ndarray:
            mean = mat.mean(axis=1, keepdims=True)
            std = mat.std(axis=1, keepdims=True)
            return (mat - mean) / np.maximum(std, 1e-6)

        for start in range(0, n_users, batch_size):
            end = min(start + batch_size, n_users)
            bu = user_ids[start:end]

            s_ease_all = (self.U_all[bu] @ self.B_ease).toarray()
            s_ease_rec = (self.U_recency[bu] @ self.B_ease).toarray()
            s_seq = (self.U_last5[bu] @ self.T_seq).toarray()
            s_cf = (self.U_recency[bu] @ self.S_cf).toarray()
            s_svd = self.U_svd[bu] @ self.V_svd.T

            # Scale-matched Stage-1 blend favoring recency-aware EASE + Sequential + CF + SVD
            blend = (
                0.32 * _row_z(s_ease_all)
                + 0.30 * _row_z(s_ease_rec)
                + 0.20 * _row_z(s_seq)
                + 0.12 * _row_z(s_cf)
                + 0.06 * _row_z(s_svd)
                + 0.02 * self.item_pop_score[None, :]
            ).astype(np.float32, copy=False)

            # Mask previously seen items so Top-K candidates are strictly unseen
            for r_local, uid in enumerate(bu):
                seen = seen_items.get(int(uid))
                if seen:
                    seen_arr = np.fromiter(seen, dtype=np.int32, count=len(seen))
                    blend[r_local, seen_arr] = -np.inf

            # Exact Top-K extraction sorted descending
            top_idx = np.argpartition(blend, -k, axis=1)[:, -k:]
            top_val = np.take_along_axis(blend, top_idx, axis=1)
            order = np.argsort(-top_val, axis=1)
            cand_items[start:end] = np.take_along_axis(top_idx, order, axis=1).astype(np.int32, copy=False)
            cand_scores[start:end] = np.take_along_axis(top_val, order, axis=1)

        return cand_items, cand_scores
