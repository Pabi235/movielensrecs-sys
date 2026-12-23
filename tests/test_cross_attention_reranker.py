"""Unit and synthetic convergence tests for Stage-2 CrossAttentionReranker (Experiment 8)."""

from pathlib import Path
import numpy as np
import polars as pl
import torch

from recommender.config import load_config
from recommender.models.two_tower import FeatureEnrichedRetrievalModel
from recommender.reranking import (
    CSRBehavioralTimeline,
    CrossAttentionReranker,
    CrossAttentionTrainer,
    Stage1CandidateCache,
    StratifiedSlateDataset,
    build_stage1_candidate_cache,
    compute_zscored_logq_features,
    evaluate_stage1_pool_ceiling,
    evaluate_two_stage_reranker,
    split_train_for_reranker,
)


def _make_dummy_reranker(
    num_movies: int = 40, max_history_len: int = 20, use_stage1_skip: bool = True
) -> CrossAttentionReranker:
    torch.manual_seed(7)
    genres = torch.randint(0, 2, (num_movies, 6)).float()
    years = torch.randn(num_movies, 1)
    probs = torch.rand(num_movies) + 0.01
    probs = probs / probs.sum()
    logq = compute_zscored_logq_features(probs)
    return CrossAttentionReranker(
        num_movies=num_movies,
        movie_genre_features=genres,
        movie_year_features=years,
        movie_logq_features=logq,
        max_history_len=max_history_len,
        emb_dim=32,
        d_model=64,
        n_heads=4,
        n_enc_layers=2,
        n_dec_layers=2,
        dropout=0.0,
        stage1_dropout=0.25,
        use_stage1_skip=use_stage1_skip,
    )


def test_config_loads_cleanly() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_config(repo_root / "configs" / "cross_attention_reranker.yaml")
    assert cfg["rerank_top_c"] == 300
    assert cfg["rerank_slate_size"] == 64
    assert cfg["rerank_d_model"] == 128
    assert cfg["batch_size"] == 4096  # Stage-1 batch size not overwritten by Stage-2


def test_candidate_iia_invariance() -> None:
    """
    Theorem 2 check: mutating candidates 1..M-1 in a user's slate must leave
    candidate 0's logit unchanged to floating-point precision (< 1e-5).
    """
    model = _make_dummy_reranker(num_movies=50, max_history_len=16, use_stage1_skip=False)
    model.eval()

    bsz, seq_len, m = 3, 16, 12
    hist_items = torch.randint(0, 50, (bsz, seq_len))
    hist_ratings = torch.randint(1, 11, (bsz, seq_len))
    hist_lags = torch.arange(seq_len - 1, -1, -1).unsqueeze(0).expand(bsz, -1).clone()
    hist_dt = torch.rand(bsz, seq_len) * 4.0
    hist_valid = torch.ones((bsz, seq_len), dtype=torch.bool)

    cands_a = torch.randint(0, 50, (bsz, m))
    cos_a = torch.randn(bsz, m) * 0.3
    rank_a = torch.rand(bsz, m)

    cands_b = torch.randint(0, 50, (bsz, m))
    cos_b = torch.randn(bsz, m) * 0.8
    rank_b = torch.rand(bsz, m)

    # Keep candidate 0 identical between Slate A and Slate B (even vary slate width!)
    cands_b[:, 0] = cands_a[:, 0]
    cos_b[:, 0] = cos_a[:, 0]
    rank_b[:, 0] = rank_a[:, 0]

    logits_a = model(hist_items, hist_ratings, hist_lags, hist_dt, hist_valid, cands_a, cos_a, rank_a)
    logits_b = model(
        hist_items,
        hist_ratings,
        hist_lags,
        hist_dt,
        hist_valid,
        cands_b[:, :5],
        cos_b[:, :5],
        rank_b[:, :5],
    )
    assert torch.allclose(logits_a[:, 0], logits_b[:, 0], atol=1e-5)


def test_strict_temporal_causality_and_tie_exclusion() -> None:
    """
    Verifies CSRBehavioralTimeline excludes future events (`ts > t_q`), excludes the
    target movie on identical-second bulk imports (`ts == t_q`), and indexes `lag = 0`
    on the most recent surviving interaction.
    """
    df = pl.DataFrame(
        {
            "userId": [100, 100, 100, 100, 100],
            "movieId": [10, 20, 30, 40, 50],
            "rating": [2.0, 4.5, 5.0, 1.0, 4.0],
            "timestamp": [50, 100, 100, 100, 200],
        }
    )
    user_map = {100: 0}
    movie_map = {10: 0, 20: 1, 30: 2, 40: 3, 50: 4}

    tl = CSRBehavioralTimeline.from_dataframe(df, user_map=user_map, movie_map=movie_map)
    h_items, h_ratings, h_lags, h_dt, h_valid = tl.extract_batch_sequences(
        user_ids=np.array([0], dtype=np.int64),
        query_timestamps=np.array([100], dtype=np.int64),
        exclude_targets=np.array([2], dtype=np.int32),  # target = movieId 30 (idx 2)
        max_len=8,
    )

    valid_len = int(h_valid[0].sum().item())
    assert valid_len == 3
    # Surviving items strictly <= 100 excluding idx 2 -> [0 (t=50), 1 (t=100), 3 (t=100)]; idx 4 (t=200) excluded!
    assert h_items[0, :valid_len].tolist() == [0, 1, 3]
    # Rating bins round(2 * r): [2.0->4, 4.5->9, 1.0->2]
    assert h_ratings[0, :valid_len].tolist() == [4, 9, 2]
    # Reverse-recency lags: oldest gets 2, newest gets 0!
    assert h_lags[0, :valid_len].tolist() == [2, 1, 0]
    # Padded tail uses padding_item_idx = 5, rating = 0, lag = 8
    assert h_items[0, valid_len].item() == 5
    assert h_ratings[0, valid_len].item() == 0
    assert h_lags[0, valid_len].item() == 8


def test_empty_and_single_item_history_no_nan() -> None:
    """
    Row 0 has 0 valid history tokens (all padded); Row 1 has 1 valid history token.
    Both forward logits and backward gradients must remain 100% finite (no 0/0 NaN).
    """
    model = _make_dummy_reranker(num_movies=30, max_history_len=10)
    model.train()

    bsz, seq_len, m = 2, 10, 8
    pad_item = 30
    hist_items = torch.full((bsz, seq_len), pad_item, dtype=torch.long)
    hist_ratings = torch.zeros((bsz, seq_len), dtype=torch.long)
    hist_lags = torch.full((bsz, seq_len), seq_len, dtype=torch.long)
    hist_dt = torch.zeros((bsz, seq_len), dtype=torch.float32)
    hist_valid = torch.zeros((bsz, seq_len), dtype=torch.bool)

    # Row 1 gets a single valid interaction
    hist_items[1, 0] = 7
    hist_ratings[1, 0] = 10
    hist_lags[1, 0] = 0
    hist_valid[1, 0] = True

    cands = torch.randint(0, 30, (bsz, m))
    s1_cos = torch.randn(bsz, m) * 0.2
    s1_rank = torch.rand(bsz, m)

    logits = model(hist_items, hist_ratings, hist_lags, hist_dt, hist_valid, cands, s1_cos, s1_rank)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(bsz, dtype=torch.long))
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


def test_warm_start_from_two_tower_preserves_padding_zero() -> None:
    num_users, num_movies = 12, 25
    genres = torch.randint(0, 2, (num_movies, 6)).float()
    years = torch.randn(num_movies)
    hist_pad = torch.full((num_users, 10), num_movies, dtype=torch.long)

    s1 = FeatureEnrichedRetrievalModel(
        num_users=num_users,
        num_movies=num_movies,
        movie_genre_features=genres,
        movie_year_features=years,
        user_history_padded=hist_pad,
        embedding_dim=32,
        hidden_dim=64,
        output_dim=64,
    )
    with torch.no_grad():
        s1.movie_embedding.weight[:num_movies].uniform_(0.5, 1.5)

    probs = torch.ones(num_movies) / num_movies
    reranker = CrossAttentionReranker(
        num_movies=num_movies,
        movie_genre_features=genres,
        movie_year_features=years,
        movie_logq_features=compute_zscored_logq_features(probs),
        max_history_len=10,
        emb_dim=32,
        d_model=64,
    )
    reranker.warm_start_from_two_tower(s1)

    assert torch.allclose(
        reranker.item_spine.movie_embedding.weight[:num_movies],
        s1.movie_embedding.weight[:num_movies],
    )
    assert torch.all(reranker.item_spine.movie_embedding.weight[num_movies] == 0.0)
    assert torch.allclose(reranker.item_spine.genre_proj.weight, s1.genre_proj.weight)


def test_stratified_slate_excludes_all_known_positives_and_alibi_monotonic() -> None:
    num_users, num_movies = 16, 60
    user_map = {u: u for u in range(num_users)}
    movie_map = {m: m for m in range(num_movies)}

    rows = []
    all_pos = {}
    for u in range(num_users):
        pos_items = [(u * 3 + k) % num_movies for k in range(10)]
        all_pos[u] = set(pos_items)
        for step, m in enumerate(pos_items):
            rows.append({"userId": u, "movieId": m, "rating": 4.5, "timestamp": 1000 + step * 10})
    train_df = pl.DataFrame(rows)
    base_df, rank_df = split_train_for_reranker(train_df, min_interactions=8, k_target=3)
    assert len(rank_df) == num_users * 3
    assert len(base_df) == num_users * 7

    # Synthetic Stage-1 cache intentionally containing ranker_train positives inside Top-C
    rng = np.random.default_rng(99)
    top_c = 30
    cand_ids = np.vstack([rng.permutation(num_movies)[:top_c] for _ in range(num_users)]).astype(np.int32)
    u_embs = rng.normal(size=(num_users, 16)).astype(np.float16)
    m_embs = rng.normal(size=(num_movies, 16)).astype(np.float16)
    cand_scores = np.zeros((num_users, top_c), dtype=np.float16)
    cache = Stage1CandidateCache(cand_ids, cand_scores, u_embs, m_embs)

    tl = CSRBehavioralTimeline.from_dataframe(train_df, user_map, movie_map)
    ds = StratifiedSlateDataset(
        queries_df=rank_df,
        user_map=user_map,
        movie_map=movie_map,
        timeline=tl,
        cache=cache,
        all_known_positives=all_pos,
        max_history_len=12,
        slate_size=16,
        num_top_hard=5,
        num_semi_hard=5,
        top_hard_cutoff=12,
    )

    batch = ds.get_batch(np.arange(len(ds)))
    slates = batch["cand_items"].numpy()
    for q_idx in range(len(ds)):
        u = int(ds.query_users[q_idx])
        assert int(slates[q_idx, 0]) in all_pos[u]
        neg_set = set(int(x) for x in slates[q_idx, 1:])
        assert len(neg_set & all_pos[u]) == 0, f"Leaked positive in negative slate for user {u}"

    # Verify ALiBi recency diagnostic places higher lag-0 mass on Head 0 (slope=0.5) than Head 3 (slope=0.0)
    model = _make_dummy_reranker(num_movies=num_movies, max_history_len=12)
    diag = model.inspect_head_recency_attention(
        batch["hist_items"],
        batch["hist_ratings"],
        batch["hist_lags"],
        batch["hist_log_dt"],
        batch["hist_valid_mask"],
        batch["cand_items"],
    )
    assert len(diag) == 4
    assert diag[0]["attn_mass_lag0_2_last3"] > diag[3]["attn_mass_lag0_2_last3"]


def test_end_to_end_synthetic_sequential_convergence() -> None:
    """
    Plants a deterministic sequential Markov transition rule `last_liked_item -> (last_liked_item + 1) % M`
    where Stage-1 cosine is random noise (flat Two-Tower fails!), and verifies `CrossAttentionTrainer`
    rapidly cuts loss by >50% and achieves high validation Recall@5 / NDCG@5.
    """
    torch.manual_seed(42)
    np.random.seed(42)
    num_users, num_movies = 64, 32
    user_map = {u: u for u in range(num_users)}
    movie_map = {m: m for m in range(num_movies)}

    rows = []
    val_gt = {}
    all_pos = {}
    for u in range(num_users):
        start_m = u % num_movies
        seq = [(start_m + s) % num_movies for s in range(9)]
        all_pos[u] = set(seq[:8])
        for step, m in enumerate(seq[:8]):
            rows.append({"userId": u, "movieId": m, "rating": 5.0, "timestamp": 100 + step * 60})
        val_gt[u] = {seq[8]}

    train_df = pl.DataFrame(rows)
    _, rank_df = split_train_for_reranker(train_df, min_interactions=6, k_target=3)

    # Stage 1 gives a noisy candidate pool containing the next item at random rank (1..24)
    genres = torch.eye(num_movies, 8).float()
    years = torch.zeros(num_movies)
    hist_pad = torch.full((num_users, 8), num_movies, dtype=torch.long)
    s1 = FeatureEnrichedRetrievalModel(
        num_users=num_users,
        num_movies=num_movies,
        movie_genre_features=genres,
        movie_year_features=years,
        user_history_padded=hist_pad,
        embedding_dim=16,
        hidden_dim=32,
        output_dim=16,
    )
    val_seen = {u: set((u % num_movies + s) % num_movies for s in range(8)) for u in range(num_users)}
    cache = build_stage1_candidate_cache(
        model=s1,
        num_users=num_users,
        num_movies=num_movies,
        seen_items=val_seen,
        top_c=24,
        device="cpu",
    )

    tl = CSRBehavioralTimeline.from_dataframe(train_df, user_map, movie_map)
    ds = StratifiedSlateDataset(
        queries_df=rank_df,
        user_map=user_map,
        movie_map=movie_map,
        timeline=tl,
        cache=cache,
        all_known_positives=all_pos,
        max_history_len=10,
        slate_size=12,
        num_top_hard=4,
        num_semi_hard=4,
        top_hard_cutoff=10,
    )

    probs = torch.ones(num_movies) / num_movies
    model = CrossAttentionReranker(
        num_movies=num_movies,
        movie_genre_features=genres,
        movie_year_features=years,
        movie_logq_features=compute_zscored_logq_features(probs),
        max_history_len=10,
        emb_dim=16,
        d_model=32,
        n_heads=4,
        n_enc_layers=1,
        n_dec_layers=1,
        dropout=0.0,
        stage1_dropout=0.5,
        use_stage1_skip=False,
    )

    val_uids = np.arange(num_users, dtype=np.int64)
    val_ts = np.full(num_users, 1000, dtype=np.int64)
    s1_base_metrics, oracle_metrics = evaluate_stage1_pool_ceiling(
        cache, val_uids, val_gt, catalog_size=num_movies, ks=[5, 24]
    )
    assert oracle_metrics["Recall@5"] == 1.0

    cfg = {
        "seed": 42,
        "rerank_batch_size": 32,
        "rerank_epochs": 24,
        "rerank_patience": 24,
        "rerank_lr": 4e-3,
        "rerank_emb_lr": 4e-3,
        "rerank_weight_decay": 1e-4,
        "rerank_pairwise_weight": 0.25,
        "eval_ks": [1, 5, 10],
        "primary_metric": "NDCG@5",
        "wandb_enabled": False,
    }
    trainer = CrossAttentionTrainer(
        model=model,
        train_dataset=ds,
        config=cfg,
        device=torch.device("cpu"),
        val_cache=cache,
        val_user_ids=val_uids,
        val_ground_truth=val_gt,
        val_timeline=tl,
        val_cutoff_timestamps=val_ts,
        catalog_size=num_movies,
    )
    history, best_val = trainer.train(log_every=0)
    assert history[-1]["train_loss"] < 0.45 * history[0]["train_loss"]
    assert best_val["Recall@5"] > max(0.75, s1_base_metrics["Recall@5"] + 0.30)


def test_hybrid_candidate_cache_with_classical_retriever() -> None:
    """Verifies ClassicalRetrieverSuite.fit + build_hybrid_candidate_cache end-to-end."""
    from recommender.gbdt.retrievers import ClassicalRetrieverSuite
    from recommender.reranking import build_hybrid_candidate_cache

    num_users, num_movies = 12, 30
    user_map = {u: u for u in range(num_users)}
    movie_map = {m: m for m in range(num_movies)}
    rows = [
        {"userId": u, "movieId": (u * 2 + k) % num_movies, "rating": 4.5, "timestamp": 100 + k}
        for u in range(num_users)
        for k in range(6)
    ]
    df = pl.DataFrame(rows)
    seen = {u: set((u * 2 + k) % num_movies for k in range(6)) for u in range(num_users)}

    rng = np.random.default_rng(7)
    top_c = 15
    neural_cache = Stage1CandidateCache(
        cand_ids=np.vstack([rng.permutation(num_movies)[:top_c] for _ in range(num_users)]).astype(np.int32),
        cand_scores=np.zeros((num_users, top_c), dtype=np.float16),
        user_embs=rng.normal(size=(num_users, 8)).astype(np.float16),
        movie_embs=rng.normal(size=(num_movies, 8)).astype(np.float16),
    )
    cls_ret = ClassicalRetrieverSuite(num_users=num_users, num_movies=num_movies, svd_dim=6)
    cls_ret.fit(df, user_map=user_map, movie_map=movie_map)
    hyb = build_hybrid_candidate_cache(
        neural_cache=neural_cache,
        classical_retriever=cls_ret,
        seen_items=seen,
        top_c=top_c,
    )
    assert hyb.cand_ids.shape == (num_users, top_c)
    assert hyb.cand_scores.shape == (num_users, top_c)
    assert np.isfinite(hyb.cand_scores.astype(np.float32)).all()

