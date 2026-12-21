"""Vectorized pure-classical tabular feature engineering for Exp 7 GBDT rankers."""

from typing import Dict, List, Optional, Tuple
import re
import numpy as np
import polars as pl
from scipy import sparse

from recommender.gbdt.retrievers import ClassicalRetrieverSuite

FEATURE_NAMES: List[str] = [
    # 1. Multi-window EASE^R (6)
    "ease_all",
    "ease_recency",
    "ease_last5",
    "ease_last1",
    "ease_5star",
    "ease_disliked",
    # 2. Directional Sequential Co-Visitation (4)
    "seq_last1",
    "seq_last5",
    "seq_recency",
    "seq_last1_over_last5",
    # 3. Multi-window Asymmetric Cosine Item-CF (6)
    "cf_all",
    "cf_recency",
    "cf_last5",
    "cf_last1",
    "cf_5star",
    "cf_disliked",
    # 4. BM25 TruncatedSVD Latent Factors (3)
    "svd_dot",
    "svd_cos",
    "svd_recent_cos",
    # 5. Stage-1 Blend (1)
    "stage1_blend",
    # 6. Item Popularity & Rating Quality Stats (7)
    "item_log_count",
    "item_pop_rank_pct",
    "item_mean_rating",
    "item_rating_std",
    "item_bayesian_rating",
    "item_pos_ratio",
    "item_5star_ratio",
    # 7. User Activity & Rating Profile Stats (5)
    "user_log_count",
    "user_mean_rating",
    "user_rating_std",
    "user_pos_ratio",
    "user_log_disliked",
    # 8. Content Era & Genre Cross-Features (14)
    "item_year",
    "item_num_genres",
    "user_mean_year",
    "user_std_year",
    "user_last5_mean_year",
    "year_diff_mean",
    "abs_year_diff_mean",
    "year_diff_last5",
    "abs_year_diff_last5",
    "genre_dot_all",
    "genre_cos_all",
    "genre_dot_last5",
    "genre_cos_last5",
    "genre_dot_disliked",
    # 9. Within-User Query-Normalized Relative Features & Ranks (18)
    "ease_all_z",
    "ease_recency_z",
    "ease_last1_z",
    "seq_last1_z",
    "seq_last5_z",
    "cf_recency_z",
    "svd_dot_z",
    "svd_cos_z",
    "ease_all_ratio_max",
    "ease_recency_ratio_max",
    "seq_last5_ratio_max",
    "cf_recency_ratio_max",
    "rank_ease_all",
    "rank_ease_recency",
    "rank_seq_last1",
    "rank_seq_last5",
    "rank_cf_recency",
    "rank_svd",
    "rrf_stage1",
]


def _parse_movie_metadata(
    movies_df: pl.DataFrame, movie_map: Dict[int, int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns `(genre_matrix [M, G], item_years [M], item_num_genres [M])`."""
    num_movies = len(movie_map)
    year_pattern = re.compile(r"\((\d{4})\)\s*$")
    all_genres = set()
    raw_genres: Dict[int, List[str]] = {}
    raw_years: Dict[int, float] = {}

    for row in movies_df.iter_rows(named=True):
        mid = int(row["movieId"])
        if mid not in movie_map:
            continue
        title = str(row.get("title", "") or "")
        genres_str = str(row.get("genres", "") or "")
        g_list = [g for g in genres_str.split("|") if g and g != "(no genres listed)"]
        raw_genres[mid] = g_list
        all_genres.update(g_list)
        m = year_pattern.search(title)
        if m:
            raw_years[mid] = float(m.group(1))

    genre_vocab = sorted(all_genres) or ["Unknown"]
    g_to_idx = {g: i for i, g in enumerate(genre_vocab)}

    genre_mat = np.zeros((num_movies, len(genre_vocab)), dtype=np.float32)
    years = np.full(num_movies, np.nan, dtype=np.float32)
    for raw_mid, m_idx in movie_map.items():
        for g in raw_genres.get(raw_mid, []):
            genre_mat[m_idx, g_to_idx[g]] = 1.0
        if raw_mid in raw_years:
            years[m_idx] = raw_years[raw_mid]

    med_year = float(np.nanmedian(years)) if not np.all(np.isnan(years)) else 2000.0
    years = np.where(np.isnan(years), med_year, years).astype(np.float32)
    num_genres = genre_mat.sum(axis=1).astype(np.float32)
    return genre_mat, years, num_genres


def _row_zscore(mat: np.ndarray) -> np.ndarray:
    mean = mat.mean(axis=1, keepdims=True)
    std = mat.std(axis=1, keepdims=True)
    return ((mat - mean) / np.maximum(std, 1e-6)).astype(np.float32, copy=False)


def _row_ratio_max(mat: np.ndarray) -> np.ndarray:
    mx = mat.max(axis=1, keepdims=True)
    return (mat / np.maximum(mx, 1e-6)).astype(np.float32, copy=False)


def _row_descending_ranks(mat: np.ndarray) -> np.ndarray:
    """Returns 1-based descending rank per row (1.0 = highest score in candidate set)."""
    n_rows, n_cols = mat.shape
    order = np.argsort(-mat, axis=1)
    ranks = np.empty((n_rows, n_cols), dtype=np.float32)
    row_idx = np.arange(n_rows)[:, None]
    ranks[row_idx, order] = np.arange(1, n_cols + 1, dtype=np.float32)[None, :]
    return ranks


class TabularFeatureBuilder:
    """
    Computes all 58 leak-free classical interaction features for candidate sets
    `cand_items: int32[N_users, C]` using strictly historical `fit_df` statistics
    and `ClassicalRetrieverSuite` sparse matrices.
    """

    def __init__(
        self,
        retriever: ClassicalRetrieverSuite,
        fit_df: pl.DataFrame,
        movies_df: pl.DataFrame,
        user_map: Dict[int, int],
        movie_map: Dict[int, int],
        raw_ratings_df: Optional[pl.DataFrame] = None,
        positive_threshold: float = 3.5,
        dislike_threshold: float = 2.5,
    ):
        self.retriever = retriever
        self.num_users = len(user_map)
        self.num_movies = len(movie_map)

        # 1. Movie content metadata
        self.genre_mat, self.item_years, self.item_num_genres = _parse_movie_metadata(
            movies_df, movie_map
        )
        g_norms = np.maximum(np.linalg.norm(self.genre_mat, axis=1, keepdims=True), 1e-6)
        self.genre_mat_norm = (self.genre_mat / g_norms).astype(np.float32, copy=False)

        # 2. User historical genre profiles (full, last5, disliked) via single sparse matmuls!
        assert (
            retriever.U_all is not None
            and retriever.U_last5 is not None
            and retriever.U_disliked is not None
        )
        u_all_cnt = np.maximum(np.asarray(retriever.U_all.sum(axis=1)).ravel(), 1.0).astype(np.float32)
        self.user_genre_all = (retriever.U_all @ self.genre_mat) / u_all_cnt[:, None]
        ug_norms = np.maximum(np.linalg.norm(self.user_genre_all, axis=1, keepdims=True), 1e-6)
        self.user_genre_all_norm = (self.user_genre_all / ug_norms).astype(np.float32, copy=False)

        self.user_genre_last5 = (retriever.U_last5 @ self.genre_mat).astype(np.float32, copy=False)
        ug5_norms = np.maximum(np.linalg.norm(self.user_genre_last5, axis=1, keepdims=True), 1e-6)
        self.user_genre_last5_norm = (self.user_genre_last5 / ug5_norms).astype(np.float32, copy=False)

        self.user_genre_disliked = (retriever.U_disliked @ self.genre_mat).astype(np.float32, copy=False)

        # 3. User era (release year) statistics: mean, std, last-5 mean
        sum_yr = (retriever.U_all @ self.item_years).astype(np.float32)
        sum_yr2 = (retriever.U_all @ (self.item_years ** 2)).astype(np.float32)
        has_hist = np.asarray(retriever.U_all.sum(axis=1)).ravel() > 0
        global_med_yr = float(np.median(self.item_years))
        self.user_mean_year = np.where(has_hist, sum_yr / u_all_cnt, global_med_yr).astype(np.float32)
        var_yr = np.maximum((sum_yr2 / u_all_cnt) - (self.user_mean_year ** 2), 0.0)
        self.user_std_year = np.where(has_hist, np.sqrt(var_yr), 10.0).astype(np.float32)

        l5_has = np.asarray(retriever.U_last5.sum(axis=1)).ravel() > 0
        l5_yr = (retriever.U_last5 @ self.item_years).astype(np.float32)
        self.user_last5_mean_year = np.where(l5_has, l5_yr, self.user_mean_year).astype(np.float32)

        # 4. Strictly causal user & item rating quality statistics
        self._build_rating_stats(
            fit_df, user_map, movie_map, raw_ratings_df, positive_threshold, dislike_threshold
        )

    def _build_rating_stats(
        self,
        fit_df: pl.DataFrame,
        user_map: Dict[int, int],
        movie_map: Dict[int, int],
        raw_ratings_df: Optional[pl.DataFrame],
        positive_threshold: float,
        dislike_threshold: float,
    ) -> None:
        user_df = pl.DataFrame({"userId": list(user_map.keys()), "_u": list(user_map.values())})
        movie_df = pl.DataFrame({"movieId": list(movie_map.keys()), "_m": list(movie_map.values())})

        fit_idx = (
            fit_df.select(["userId", "movieId", "timestamp"] + (["rating"] if "rating" in fit_df.columns else []))
            .join(user_df, on="userId", how="inner")
            .join(movie_df, on="movieId", how="inner")
        )

        # Use strictly causal raw ratings (ts <= user's max fit timestamp) when available
        if raw_ratings_df is not None and len(fit_idx) > 0:
            max_ts = fit_idx.group_by("_u").agg(pl.col("timestamp").max().alias("_max_ts"))
            causal_all = (
                raw_ratings_df.select(["userId", "movieId", "rating", "timestamp"])
                .join(user_df, on="userId", how="inner")
                .join(movie_df, on="movieId", how="inner")
                .join(max_ts, on="_u", how="inner")
                .filter(pl.col("timestamp") <= pl.col("_max_ts"))
            )
        else:
            causal_all = fit_idx.with_columns(
                pl.col("rating").cast(pl.Float32) if "rating" in fit_idx.columns else pl.lit(4.0).alias("rating")
            )

        # Item stats
        assert self.retriever.item_counts is not None
        self.item_log_count = np.log1p(self.retriever.item_counts).astype(np.float32)
        pop_order = np.argsort(-self.retriever.item_counts)
        self.item_pop_rank_pct = np.empty(self.num_movies, dtype=np.float32)
        self.item_pop_rank_pct[pop_order] = np.linspace(0.0, 1.0, self.num_movies, dtype=np.float32)

        global_mean = float(causal_all["rating"].mean()) if len(causal_all) > 0 else 3.5
        item_agg = causal_all.group_by("_m").agg([
            pl.len().alias("cnt"),
            pl.col("rating").mean().alias("mean_r"),
            pl.col("rating").std().fill_null(0.0).alias("std_r"),
            (pl.col("rating") >= positive_threshold).mean().alias("pos_ratio"),
            (pl.col("rating") >= 4.5).mean().alias("five_ratio"),
        ])

        self.item_mean_rating = np.full(self.num_movies, global_mean, dtype=np.float32)
        self.item_rating_std = np.zeros(self.num_movies, dtype=np.float32)
        self.item_bayesian_rating = np.full(self.num_movies, global_mean, dtype=np.float32)
        self.item_pos_ratio = np.full(self.num_movies, 0.5, dtype=np.float32)
        self.item_5star_ratio = np.full(self.num_movies, 0.2, dtype=np.float32)

        if len(item_agg) > 0:
            m_ids = item_agg["_m"].to_numpy()
            cnts = item_agg["cnt"].to_numpy().astype(np.float32)
            means = item_agg["mean_r"].to_numpy().astype(np.float32)
            self.item_mean_rating[m_ids] = means
            self.item_rating_std[m_ids] = item_agg["std_r"].to_numpy().astype(np.float32)
            # Bayesian smoothed rating with prior strength m = 25
            self.item_bayesian_rating[m_ids] = (cnts * means + 25.0 * global_mean) / (cnts + 25.0)
            self.item_pos_ratio[m_ids] = item_agg["pos_ratio"].to_numpy().astype(np.float32)
            self.item_5star_ratio[m_ids] = item_agg["five_ratio"].to_numpy().astype(np.float32)

        # User stats
        assert self.retriever.U_all is not None
        u_pos_cnt = np.asarray(self.retriever.U_all.sum(axis=1)).ravel().astype(np.float32)
        self.user_log_count = np.log1p(u_pos_cnt).astype(np.float32)

        user_agg = causal_all.group_by("_u").agg([
            pl.col("rating").mean().alias("mean_r"),
            pl.col("rating").std().fill_null(0.0).alias("std_r"),
            (pl.col("rating") >= positive_threshold).mean().alias("pos_ratio"),
            (pl.col("rating") <= dislike_threshold).sum().alias("dis_cnt"),
        ])

        self.user_mean_rating = np.full(self.num_users, global_mean, dtype=np.float32)
        self.user_rating_std = np.zeros(self.num_users, dtype=np.float32)
        self.user_pos_ratio = np.full(self.num_users, 0.6, dtype=np.float32)
        self.user_log_disliked = np.zeros(self.num_users, dtype=np.float32)

        if len(user_agg) > 0:
            u_ids = user_agg["_u"].to_numpy()
            self.user_mean_rating[u_ids] = user_agg["mean_r"].to_numpy().astype(np.float32)
            self.user_rating_std[u_ids] = user_agg["std_r"].to_numpy().astype(np.float32)
            self.user_pos_ratio[u_ids] = user_agg["pos_ratio"].to_numpy().astype(np.float32)
            self.user_log_disliked[u_ids] = np.log1p(
                user_agg["dis_cnt"].to_numpy().astype(np.float32)
            )

    def build_features(
        self,
        user_ids: np.ndarray,
        cand_items: np.ndarray,
        stage1_scores: np.ndarray,
        batch_size: int = 2048,
    ) -> np.ndarray:
        """
        Builds dense `[len(user_ids) * C, len(FEATURE_NAMES)]` float32 feature matrix
        for the provided `(user_ids, cand_items)` pairs.
        """
        r = self.retriever
        assert (
            r.B_ease is not None
            and r.T_seq is not None
            and r.S_cf is not None
            and r.U_all is not None
            and r.U_recency is not None
            and r.U_last5 is not None
            and r.U_last1 is not None
            and r.U_5star is not None
            and r.U_disliked is not None
            and r.U_svd is not None
            and r.V_svd is not None
            and r.U_svd_norm is not None
            and r.V_svd_norm is not None
            and r.U_recent_svd_norm is not None
        )

        user_ids = np.asarray(user_ids, dtype=np.int32)
        n_users, c = cand_items.shape
        n_feat = len(FEATURE_NAMES)
        out = np.empty((n_users * c, n_feat), dtype=np.float32)

        def _gather_sparse_prod(u_mat: sparse.csr_matrix, item_mat: sparse.csr_matrix, bu: np.ndarray, bc: np.ndarray) -> np.ndarray:
            dense_scores = (u_mat[bu] @ item_mat).toarray()
            return np.take_along_axis(dense_scores, bc, axis=1).astype(np.float32, copy=False)

        for start in range(0, n_users, batch_size):
            end = min(start + batch_size, n_users)
            bu = user_ids[start:end]
            bc = cand_items[start:end]       # [B, C]
            bs1 = stage1_scores[start:end]   # [B, C]
            b = end - start

            # 1. Multi-window EASE^R (6)
            ease_all = _gather_sparse_prod(r.U_all, r.B_ease, bu, bc)
            ease_rec = _gather_sparse_prod(r.U_recency, r.B_ease, bu, bc)
            ease_l5 = _gather_sparse_prod(r.U_last5, r.B_ease, bu, bc)
            ease_l1 = _gather_sparse_prod(r.U_last1, r.B_ease, bu, bc)
            ease_5s = _gather_sparse_prod(r.U_5star, r.B_ease, bu, bc)
            ease_dis = _gather_sparse_prod(r.U_disliked, r.B_ease, bu, bc)

            # 2. Directional Sequential Co-Visitation (4)
            seq_l1 = _gather_sparse_prod(r.U_last1, r.T_seq, bu, bc)
            seq_l5 = _gather_sparse_prod(r.U_last5, r.T_seq, bu, bc)
            seq_rec = _gather_sparse_prod(r.U_recency, r.T_seq, bu, bc)
            seq_ratio = seq_l1 / np.maximum(seq_l5, 1e-6)

            # 3. Multi-window Asymmetric Cosine Item-CF (6)
            cf_all = _gather_sparse_prod(r.U_all, r.S_cf, bu, bc)
            cf_rec = _gather_sparse_prod(r.U_recency, r.S_cf, bu, bc)
            cf_l5 = _gather_sparse_prod(r.U_last5, r.S_cf, bu, bc)
            cf_l1 = _gather_sparse_prod(r.U_last1, r.S_cf, bu, bc)
            cf_5s = _gather_sparse_prod(r.U_5star, r.S_cf, bu, bc)
            cf_dis = _gather_sparse_prod(r.U_disliked, r.S_cf, bu, bc)

            # 4. BM25 TruncatedSVD Latent Factors (3) — einsum directly on [B, C, D] without full catalog!
            v_cand = r.V_svd[bc]                    # [B, C, D]
            vn_cand = r.V_svd_norm[bc]              # [B, C, D]
            svd_dot = np.einsum("bd,bcd->bc", r.U_svd[bu], v_cand, optimize=True).astype(np.float32)
            svd_cos = np.einsum("bd,bcd->bc", r.U_svd_norm[bu], vn_cand, optimize=True).astype(np.float32)
            svd_rec_cos = np.einsum("bd,bcd->bc", r.U_recent_svd_norm[bu], vn_cand, optimize=True).astype(np.float32)

            # 6. Item Popularity & Quality (7)
            i_log_cnt = self.item_log_count[bc]
            i_pop_pct = self.item_pop_rank_pct[bc]
            i_mean_r = self.item_mean_rating[bc]
            i_std_r = self.item_rating_std[bc]
            i_bayes_r = self.item_bayesian_rating[bc]
            i_pos_r = self.item_pos_ratio[bc]
            i_5s_r = self.item_5star_ratio[bc]

            # 7. User Activity & Rating Profile (5)
            u_log_cnt = np.broadcast_to(self.user_log_count[bu, None], (b, c))
            u_mean_r = np.broadcast_to(self.user_mean_rating[bu, None], (b, c))
            u_std_r = np.broadcast_to(self.user_rating_std[bu, None], (b, c))
            u_pos_r = np.broadcast_to(self.user_pos_ratio[bu, None], (b, c))
            u_log_dis = np.broadcast_to(self.user_log_disliked[bu, None], (b, c))

            # 8. Content Era & Genre Cross-Features (14)
            i_yr = self.item_years[bc]
            i_ng = self.item_num_genres[bc]
            u_myr = np.broadcast_to(self.user_mean_year[bu, None], (b, c))
            u_syr = np.broadcast_to(self.user_std_year[bu, None], (b, c))
            u_l5yr = np.broadcast_to(self.user_last5_mean_year[bu, None], (b, c))
            yd_mean = i_yr - u_myr
            ayd_mean = np.abs(yd_mean)
            yd_l5 = i_yr - u_l5yr
            ayd_l5 = np.abs(yd_l5)

            g_cand = self.genre_mat[bc]             # [B, C, G]
            gn_cand = self.genre_mat_norm[bc]       # [B, C, G]
            g_dot_all = np.einsum("bg,bcg->bc", self.user_genre_all[bu], g_cand, optimize=True).astype(np.float32)
            g_cos_all = np.einsum("bg,bcg->bc", self.user_genre_all_norm[bu], gn_cand, optimize=True).astype(np.float32)
            g_dot_l5 = np.einsum("bg,bcg->bc", self.user_genre_last5[bu], g_cand, optimize=True).astype(np.float32)
            g_cos_l5 = np.einsum("bg,bcg->bc", self.user_genre_last5_norm[bu], gn_cand, optimize=True).astype(np.float32)
            g_dot_dis = np.einsum("bg,bcg->bc", self.user_genre_disliked[bu], g_cand, optimize=True).astype(np.float32)

            # 9. Within-User Query-Normalized Relative Features & Ranks (19)
            ease_all_z = _row_zscore(ease_all)
            ease_rec_z = _row_zscore(ease_rec)
            ease_l1_z = _row_zscore(ease_l1)
            seq_l1_z = _row_zscore(seq_l1)
            seq_l5_z = _row_zscore(seq_l5)
            cf_rec_z = _row_zscore(cf_rec)
            svd_dot_z = _row_zscore(svd_dot)
            svd_cos_z = _row_zscore(svd_cos)

            ease_all_rmax = _row_ratio_max(ease_all)
            ease_rec_rmax = _row_ratio_max(ease_rec)
            seq_l5_rmax = _row_ratio_max(seq_l5)
            cf_rec_rmax = _row_ratio_max(cf_rec)

            rk_ease_all = _row_descending_ranks(ease_all)
            rk_ease = _row_descending_ranks(ease_rec)
            rk_seq_l1 = _row_descending_ranks(seq_l1)
            rk_seq = _row_descending_ranks(seq_l5)
            rk_cf = _row_descending_ranks(cf_rec)
            rk_svd = _row_descending_ranks(svd_dot)
            rrf = (
                1.0 / (20.0 + rk_ease_all)
                + 1.0 / (20.0 + rk_ease)
                + 1.0 / (20.0 + rk_seq_l1)
                + 1.0 / (20.0 + rk_seq)
                + 1.0 / (20.0 + rk_cf)
                + 1.0 / (20.0 + rk_svd)
            ).astype(np.float32)

            feats = [
                ease_all, ease_rec, ease_l5, ease_l1, ease_5s, ease_dis,
                seq_l1, seq_l5, seq_rec, seq_ratio,
                cf_all, cf_rec, cf_l5, cf_l1, cf_5s, cf_dis,
                svd_dot, svd_cos, svd_rec_cos,
                bs1,
                i_log_cnt, i_pop_pct, i_mean_r, i_std_r, i_bayes_r, i_pos_r, i_5s_r,
                u_log_cnt, u_mean_r, u_std_r, u_pos_r, u_log_dis,
                i_yr, i_ng, u_myr, u_syr, u_l5yr, yd_mean, ayd_mean, yd_l5, ayd_l5,
                g_dot_all, g_cos_all, g_dot_l5, g_cos_l5, g_dot_dis,
                ease_all_z, ease_rec_z, ease_l1_z, seq_l1_z, seq_l5_z, cf_rec_z, svd_dot_z, svd_cos_z,
                ease_all_rmax, ease_rec_rmax, seq_l5_rmax, cf_rec_rmax,
                rk_ease_all, rk_ease, rk_seq_l1, rk_seq, rk_cf, rk_svd, rrf,
            ]
            assert len(feats) == n_feat
            block = np.stack([f.ravel() for f in feats], axis=1)
            out[start * c : end * c] = block

        return out
