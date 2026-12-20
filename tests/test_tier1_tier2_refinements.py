"""Unit tests for Exp 6 Tier 1 & Tier 2 refinements."""

import pytest
import polars as pl
import torch
from torch.utils.data import DataLoader

from recommender.data import (
    MovieLensDataset,
    NegativeSampler,
    build_causal_history_index,
    extract_all_rated_and_disliked_items,
    refresh_user_history,
)
from recommender.evaluation.retrieval import evaluate_full_catalog
from recommender.losses import InBatchRetrievalLoss, MixedNegativeRetrievalLoss
from recommender.models.two_tower import FeatureEnrichedRetrievalModel, build_model_from_config
from recommender.training.trainer import ModelTrainer, run_ablation_experiments


def _make_dummy_feature_model(
    num_users: int = 6,
    num_movies: int = 12,
    use_item_bias: bool = False,
    score_temperature: float = 0.10,
    causal_history_items=None,
    causal_user_offsets=None,
):
    torch.manual_seed(0)
    genres = torch.eye(4).repeat((num_movies + 3) // 4, 1)[:num_movies]
    years = torch.linspace(-1.0, 1.0, num_movies)
    history = torch.full((num_users, 4), num_movies, dtype=torch.long)
    return FeatureEnrichedRetrievalModel(
        num_users=num_users,
        num_movies=num_movies,
        movie_genre_features=genres,
        movie_year_features=years,
        user_history_padded=history,
        embedding_dim=16,
        hidden_dim=32,
        output_dim=16,
        use_item_bias=use_item_bias,
        score_temperature=score_temperature,
        causal_history_items=causal_history_items,
        causal_user_offsets=causal_user_offsets,
    )


def test_learned_item_bias_in_loss_and_full_catalog_eval():
    """Tier 1 #6: item_bias receives gradients and shifts full-catalog Top-K ranking."""
    model = _make_dummy_feature_model(use_item_bias=True, score_temperature=0.10)
    u_ids = torch.tensor([0, 1, 2])
    m_ids = torch.tensor([1, 2, 3])
    u_emb, m_emb = model(u_ids, m_ids)
    biases = model.get_item_bias(m_ids)
    assert biases is not None and biases.shape == (3,)

    loss_fn = InBatchRetrievalLoss(temperature=0.10, use_logq=False)
    loss, _ = loss_fn(u_emb, m_emb, m_ids, item_biases=biases)
    loss.backward()
    assert model.item_bias.grad is not None
    assert model.item_bias.grad[m_ids].abs().sum().item() > 0.0

    # Large positive bias on item 9 must push it to rank #1 in full-catalog evaluation
    with torch.no_grad():
        model.item_bias.zero_()
        model.item_bias[9] = 50.0
    metrics = evaluate_full_catalog(
        model=model,
        user_ids=torch.tensor([0, 1]),
        candidate_item_ids=torch.arange(12),
        ground_truth={0: {9}, 1: {9}},
        seen_items={0: set(), 1: set()},
        ks=[1, 5],
        batch_size=4,
        device="cpu",
    )
    assert metrics["Recall@1"] == pytest.approx(1.0)
    assert metrics["NDCG@1"] == pytest.approx(1.0)


def test_causal_prefix_history_excludes_future_and_target_items():
    """Tier 1 #8: Causal history at position k only pools items at positions < k."""
    train_df = pl.DataFrame({
        "userId": [10, 10, 10, 10, 20],
        "movieId": [100, 101, 102, 103, 100],
        "timestamp": [10, 20, 30, 40, 15],
    })
    user_map = {10: 0, 20: 1}
    movie_map = {100: 0, 101: 1, 102: 2, 103: 3}

    c_items, c_offsets, hist_pos = build_causal_history_index(train_df, user_map, movie_map)
    assert hist_pos.tolist() == [0, 1, 2, 3, 0]

    model = _make_dummy_feature_model(
        num_users=2,
        num_movies=4,
        causal_history_items=c_items,
        causal_user_offsets=c_offsets,
    )
    model.eval()

    # Position 0 has no prior items -> must equal empty padded history
    out_pos0 = model.encode_user(
        torch.tensor([0]), target_movie_indices=torch.tensor([0]), history_positions=torch.tensor([0])
    )
    out_empty = model.encode_user(torch.tensor([0]), target_movie_indices=None)
    assert torch.allclose(out_pos0, out_empty, atol=1e-6)

    # Position 2 pools only movies {0, 1}: mutating future movie 3 must have ZERO effect
    out_pos2_before = model.encode_user(
        torch.tensor([0]), target_movie_indices=torch.tensor([2]), history_positions=torch.tensor([2])
    ).detach().clone()
    with torch.no_grad():
        model.movie_embedding.weight[3].fill_(99.0)
    out_pos2_after = model.encode_user(
        torch.tensor([0]), target_movie_indices=torch.tensor([2]), history_positions=torch.tensor([2])
    )
    assert torch.allclose(out_pos2_before, out_pos2_after, atol=1e-6)

    # Mutating past movie 1 MUST change position 2's encoding
    with torch.no_grad():
        model.movie_embedding.weight[1].fill_(99.0)
    out_pos2_changed = model.encode_user(
        torch.tensor([0]), target_movie_indices=torch.tensor([2]), history_positions=torch.tensor([2])
    )
    assert not torch.allclose(out_pos2_before, out_pos2_changed)


def test_refresh_user_history_updates_inference_buffer():
    """Tier 1 #8: Refreshing inference history with val items changes user embeddings."""
    model = _make_dummy_feature_model(num_users=2, num_movies=6)
    model.eval()
    with torch.no_grad():
        model.movie_embedding.weight[5].fill_(10.0)

    before = model.get_user_embeddings(torch.tensor([0])).clone()
    train_val_df = pl.DataFrame({
        "userId": [100],
        "movieId": [500],
        "timestamp": [999],
    })
    refreshed = refresh_user_history(
        train_val_df, user_map={100: 0, 200: 1}, movie_map={500: 5}, max_history_len=4
    )
    model.update_user_history(refreshed)
    after = model.get_user_embeddings(torch.tensor([0]))
    assert not torch.allclose(before, after)


def test_mixed_negative_retrieval_loss_and_hard_negatives():
    """Tier 1 #9 & Tier 2 #2B: MNS combines in-batch, explicit, and weighted hard negatives."""
    torch.manual_seed(42)
    b, m, k_hard, dim = 4, 6, 2, 8
    u = torch.randn(b, dim, requires_grad=True)
    v_batch = torch.randn(b, dim, requires_grad=True)
    v_exp = torch.randn(m, dim, requires_grad=True)
    v_hard = torch.randn(b, k_hard, dim, requires_grad=True)

    batch_ids = torch.tensor([0, 1, 2, 3])
    exp_ids = torch.tensor([4, 5, 6, 7, 8, 9])
    emp_probs_b = torch.full((b,), 0.05)
    exp_probs_b = torch.full((b,), 0.01)
    emp_probs_e = torch.full((m,), 0.02)
    exp_probs_e = torch.full((m,), 0.01)

    loss_fn = MixedNegativeRetrievalLoss(temperature=0.1, use_logq=True)
    loss_no_hard, diag = loss_fn(
        user_embeddings=u,
        batch_item_embeddings=v_batch,
        batch_item_ids=batch_ids,
        exp_neg_embeddings=v_exp,
        exp_neg_ids=exp_ids,
        batch_item_emp_probs=emp_probs_b,
        batch_item_exp_probs=exp_probs_b,
        exp_neg_emp_probs=emp_probs_e,
        exp_neg_exp_probs=exp_probs_e,
    )
    assert torch.isfinite(loss_no_hard)
    assert diag["raw_loss"] > 0.0

    # Adding unmasked hard negatives increases denominator and thus loss
    hard_mask = torch.tensor([[False, True], [False, False], [True, True], [False, True]])
    loss_with_hard, _ = loss_fn(
        user_embeddings=u,
        batch_item_embeddings=v_batch,
        batch_item_ids=batch_ids,
        exp_neg_embeddings=v_exp,
        exp_neg_ids=exp_ids,
        batch_item_emp_probs=emp_probs_b,
        batch_item_exp_probs=exp_probs_b,
        exp_neg_emp_probs=emp_probs_e,
        exp_neg_exp_probs=exp_probs_e,
        hard_neg_embeddings=v_hard,
        hard_neg_mask=hard_mask,
        hard_neg_weight=2.0,
    )
    assert loss_with_hard.item() > loss_no_hard.item()
    loss_with_hard.backward()
    assert u.grad is not None and torch.isfinite(u.grad).all()
    assert v_exp.grad is not None and torch.isfinite(v_exp.grad).all()


def test_separate_embedding_optimizer_group_zero_weight_decay():
    """Tier 2 #13 (revised): Untouched embedding rows must NOT decay when embedding_weight_decay=0.0."""
    model = _make_dummy_feature_model(num_users=4, num_movies=8, use_item_bias=True)
    with torch.no_grad():
        model.movie_embedding.weight[7].fill_(3.0)  # Rare movie never in batch

    df = pl.DataFrame({"userId": [0, 1], "movieId": [0, 1]})
    ds = MovieLensDataset(df, {0: 0, 1: 1}, {i: i for i in range(8)}, {i: 0.125 for i in range(8)})
    loader = DataLoader(ds, batch_size=2)

    trainer = ModelTrainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        config={
            "learning_rate": 0.01,
            "weight_decay": 0.5,
            "separate_embedding_optimizer_group": True,
            "embedding_weight_decay": 0.0,
            "epochs": 1,
            "use_logq": False,
        },
        device=torch.device("cpu"),
        train_user_positives={0: {0}, 1: {1}},
        val_ground_truth={0: {2}},
        candidate_item_ids=torch.arange(8),
    )

    # Run one optimization step touching only movies 0 and 1
    batch = ds.get_batch(torch.tensor([0, 1]))
    loss, _, _ = trainer._step_batch(batch)
    trainer.optimizer.zero_grad()
    loss.backward()
    trainer.optimizer.step()

    # Rare untouched movie 7 must remain strictly 3.0 (zero decoupled WD shrinkage)
    assert torch.allclose(model.movie_embedding.weight[7], torch.full((16,), 3.0))


def test_batch_size_override_and_silent_override_guard():
    """Tier 1 #1: config['batch_size'] overrides loader.batch_size; unsupported overrides raise ValueError."""
    df = pl.DataFrame({"userId": [0, 0, 1, 1, 2, 2], "movieId": [0, 1, 1, 2, 2, 3]})
    u_map = {0: 0, 1: 1, 2: 2}
    m_map = {0: 0, 1: 1, 2: 2, 3: 3}
    p_map = {i: 0.25 for i in range(4)}
    ds = MovieLensDataset(df, u_map, m_map, p_map)
    shared_loader = DataLoader(ds, batch_size=6)  # Shared loader has batch_size=6

    model = build_model_from_config(
        {"model_type": "mlp_two_tower", "embedding_dim": 8, "hidden_dim": 16, "output_dim": 8},
        num_users=3,
        num_movies=4,
        device=torch.device("cpu"),
    )
    trainer = ModelTrainer(
        model=model,
        train_loader=shared_loader,
        val_loader=shared_loader,
        config={"batch_size": 2, "epochs": 1, "use_logq": False, "user_weight_alpha": 0.5},
        device=torch.device("cpu"),
        train_user_positives={0: {0, 1}, 1: {1, 2}, 2: {2, 3}},
        val_ground_truth={0: {3}},
        candidate_item_ids=torch.arange(4),
    )
    batch_iter, total_batches = trainer._iter_batches(shared_loader, shuffle=False)
    batches = list(batch_iter)
    assert total_batches == 3
    assert [b["userId"].size(0) for b in batches] == [2, 2, 2]
    assert trainer.user_loss_weights is not None

    # Unsupported static override must fail loudly instead of silently doing nothing
    with pytest.raises(ValueError, match="max_history_len"):
        run_ablation_experiments(
            base_config={"model_type": "mlp_two_tower", "wandb_enabled": False},
            ablation_configs={"bad_run": {"max_history_len": 100}},
            train_loader=shared_loader,
            val_loader=shared_loader,
            num_users=3,
            num_movies=4,
            device=torch.device("cpu"),
            train_user_positives={0: {0, 1}, 1: {1, 2}, 2: {2, 3}},
            val_ground_truth={0: {3}},
            candidate_item_ids=torch.arange(4),
            epochs_per_run=1,
        )


def test_extract_all_rated_and_disliked_items_excludes_low_ratings_and_respects_cutoff(tmp_path):
    """Tier 2 #2: Eval seen masks include <3.5 ratings; training hard negatives respect <=2.5 & train cutoff."""
    ratings_csv = tmp_path / "ratings.csv"
    pl.DataFrame({
        "userId":    [10,  10,  10,  10,  10,  10],
        "movieId":   [100, 101, 102, 103, 104, 105],
        "rating":    [4.0, 2.0, 3.0, 4.5, 1.5, 5.0],
        "timestamp": [10,  15,  18,  30,  35,  40],
    }).write_csv(ratings_csv)

    train_df = pl.DataFrame({"userId": [10], "movieId": [100], "rating": [4.0], "timestamp": [10]})
    user_map = {10: 0}
    movie_map = {100: 0, 101: 1, 102: 2, 103: 3, 104: 4, 105: 5}
    val_gt = {0: {3}}
    test_gt = {0: {5}}

    # Note: movie 101 (rating 2.0, ts 15) is AFTER max_train_ts=10!
    # Add another train positive at ts=20 so movie 101 is before cutoff while 104 (ts=35) is after.
    train_df = pl.DataFrame({
        "userId": [10, 10],
        "movieId": [100, 100],
        "rating": [4.0, 4.0],
        "timestamp": [10, 20],
    })

    seen_val, seen_test, disliked_pad, disliked_cnt = extract_all_rated_and_disliked_items(
        ratings_path=ratings_csv,
        train_df=train_df,
        user_map=user_map,
        movie_map=movie_map,
        val_ground_truth=val_gt,
        test_ground_truth=test_gt,
        positive_threshold=3.5,
        dislike_threshold=2.5,
        max_disliked_per_user=8,
    )

    # All <3.5 movies (1, 2, 4) are excluded in eval seen sets, while ground truth (3, 5) is NEVER masked
    assert {0, 1, 2, 4}.issubset(seen_val[0])
    assert 3 not in seen_val[0] and 5 not in seen_val[0]
    assert {0, 1, 2, 3, 4}.issubset(seen_test[0])
    assert 5 not in seen_test[0]

    # Training hard negatives must include movie 1 (rating 2.0, ts 15 <= 20),
    # exclude movie 2 (rating 3.0 > 2.5), and exclude movie 4 (rating 1.5, ts 35 > 20)
    assert disliked_cnt[0].item() == 1
    assert disliked_pad[0, 0].item() == 1
