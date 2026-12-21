"""Unit tests for Exp 7 classical retrievers, tabular feature engineering, and GBDT ensemble."""

import numpy as np
import polars as pl
import pytest

from recommender.gbdt import (
    FEATURE_NAMES,
    ClassicalRetrieverSuite,
    GBDTRankerEnsemble,
    TabularFeatureBuilder,
    build_ranking_labels,
    evaluate_topk_arrays,
    segmented_error_analysis_from_topk,
    split_train_for_gbdt,
)


def _make_synthetic_movielens(n_users: int = 40, n_movies: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)
    rows = []
    raw_rows = []
    ts = 1_000_000
    for u in range(1, n_users + 1):
        # Cluster users into 3 taste groups so CF/EASE/SVD have real signal
        cluster = u % 3
        preferred = np.arange(cluster * 10 + 1, cluster * 10 + 11)
        chosen = rng.choice(preferred, size=8, replace=False)
        for step, m in enumerate(chosen):
            rows.append((u, int(m), 4.5 if step % 2 == 0 else 4.0, ts + step * 3600))
            raw_rows.append((u, int(m), 4.5 if step % 2 == 0 else 4.0, ts + step * 3600))
        # Add 2 disliked movies from another cluster
        other_cluster = (cluster + 1) % 3
        disliked = rng.choice(np.arange(other_cluster * 10 + 1, other_cluster * 10 + 11), size=2, replace=False)
        for step, m in enumerate(disliked):
            raw_rows.append((u, int(m), 1.5, ts + step * 1800))
        ts += 100_000

    pos_df = pl.DataFrame(rows, schema=["userId", "movieId", "rating", "timestamp"], orient="row")
    raw_df = pl.DataFrame(raw_rows, schema=["userId", "movieId", "rating", "timestamp"], orient="row")

    genre_pool = ["Action|Sci-Fi", "Drama|Romance", "Comedy|Family"]
    movie_rows = [
        (m, f"Movie {m} ({1990 + (m % 25)})", genre_pool[(m - 1) // 10])
        for m in range(1, n_movies + 1)
    ]
    movies_df = pl.DataFrame(movie_rows, schema=["movieId", "title", "genres"], orient="row")
    user_map = {u: u - 1 for u in range(1, n_users + 1)}
    movie_map = {m: m - 1 for m in range(1, n_movies + 1)}
    return pos_df, raw_df, movies_df, user_map, movie_map


def test_split_train_for_gbdt_is_chronological_and_leak_free():
    pos_df, _, _, _, _ = _make_synthetic_movielens(n_users=10, n_movies=30)
    base_df, target_df = split_train_for_gbdt(pos_df, min_interactions=6, k_target=2)

    assert len(base_df) + len(target_df) == len(pos_df)
    assert len(target_df) == 10 * 2

    # Every target timestamp must be strictly >= max base timestamp for the same user
    max_base = base_df.group_by("userId").agg(pl.col("timestamp").max().alias("max_b"))
    min_tgt = target_df.group_by("userId").agg(pl.col("timestamp").min().alias("min_t"))
    joined = max_base.join(min_tgt, on="userId")
    assert (joined["min_t"] >= joined["max_b"]).all()


def test_classical_retriever_features_and_gbdt_ensemble_end_to_end():
    pos_df, raw_df, movies_df, user_map, movie_map = _make_synthetic_movielens(
        n_users=45, n_movies=30
    )
    train_base_df, gbdt_target_df = split_train_for_gbdt(pos_df, min_interactions=6, k_target=2)

    retriever = ClassicalRetrieverSuite(
        num_users=len(user_map),
        num_movies=len(movie_map),
        ease_max_items=30,
        ease_reg=5.0,
        ease_top_k=15,
        seq_top_k=15,
        cf_top_k=15,
        svd_dim=8,
        seed=42,
    ).fit(train_base_df, user_map, movie_map, raw_ratings_df=raw_df)

    # Build seen & ground truth dicts
    seen = {}
    for u, m in zip(train_base_df["userId"].to_list(), train_base_df["movieId"].to_list()):
        seen.setdefault(user_map[u], set()).add(movie_map[m])
    gt = {}
    for u, m in zip(gbdt_target_df["userId"].to_list(), gbdt_target_df["movieId"].to_list()):
        gt.setdefault(user_map[u], set()).add(movie_map[m])

    all_u = np.arange(len(user_map), dtype=np.int32)
    cands, s1_scores = retriever.generate_candidates(all_u, seen_items=seen, top_k=15)
    assert cands.shape == (len(user_map), 15)
    # Invariant: no seen item may ever appear in generated candidates
    for row_idx, uid in enumerate(all_u):
        assert set(cands[row_idx].tolist()).isdisjoint(seen[int(uid)])

    fb = TabularFeatureBuilder(
        retriever=retriever,
        fit_df=train_base_df,
        movies_df=movies_df,
        user_map=user_map,
        movie_map=movie_map,
        raw_ratings_df=raw_df,
    )
    X_all = fb.build_features(all_u, cands, s1_scores, batch_size=16)
    assert X_all.shape == (len(user_map) * 15, len(FEATURE_NAMES))
    assert np.isfinite(X_all).all()

    y_2d, has_hit = build_ranking_labels(all_u, cands, gt)
    assert has_hit.sum() > 20  # Clustered synthetic data must achieve strong Stage-1 recall

    # Split synthetic users into train/val groups for ensemble fit
    tr_u = all_u[:30]
    va_u = all_u[30:]
    X_tr = X_all[: 30 * 15]
    y_tr = y_2d[:30].ravel()
    X_va = X_all[30 * 15 :]
    y_va = y_2d[30:].ravel()

    ensemble = GBDTRankerEnsemble(
        n_estimators=20,
        learning_rate=0.1,
        early_stopping_rounds=10,
        seed=42,
        use_gpu=False,
    )
    summary = ensemble.fit(
        X_train=X_tr,
        y_train=y_tr,
        train_group_size=15,
        X_val=X_va,
        y_val=y_va,
        val_group_size=15,
        val_user_ids=va_u,
        val_cand_items=cands[30:],
        val_ground_truth={int(u): gt[int(u)] for u in va_u},
        catalog_size=len(movie_map),
    )
    assert set(ensemble.models.keys()) == {"lgb_lambdarank", "lgb_xendcg", "catboost", "xgboost"}
    assert sum(ensemble.weights.values()) == pytest.approx(1.0, abs=1e-5)
    assert summary["val_full_NDCG@20" if "val_full_NDCG@20" in summary else "ensemble_val_cand_ndcg20"] > 0.0

    # Chunked end-to-end rerank + segmented error analysis
    ens_topk, per_m_topk, _ = ensemble.rerank_users_chunked(
        retriever=retriever,
        feature_builder=fb,
        user_ids=va_u,
        seen_items=seen,
        cand_top_k=15,
        out_top_k=10,
        user_chunk_size=8,
    )
    assert ens_topk.shape == (len(va_u), 10)
    assert set(per_m_topk.keys()) == {"stage1", "lgb_lambdarank", "lgb_xendcg", "catboost", "xgboost"}

    metrics = evaluate_topk_arrays(va_u, ens_topk, gt, catalog_size=len(movie_map), ks=[5, 10])
    assert 0.0 <= metrics["NDCG@10"] <= 1.0
    u_seg, i_seg = segmented_error_analysis_from_topk(
        va_u, ens_topk, gt, seen, train_base_df, movie_map, k=10
    )
    assert len(u_seg) >= 1 and len(i_seg) >= 1

    imp_df = ensemble.get_feature_importance_df()
    assert len(imp_df) == len(FEATURE_NAMES)
