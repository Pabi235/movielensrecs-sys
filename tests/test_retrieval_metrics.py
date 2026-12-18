"""Unit tests for full-catalog retrieval evaluation, seen-item filtering, and ranking metrics."""

import polars as pl
import torch

from recommender.evaluation.metrics import (
    catalog_coverage_at_k,
    compute_user_ranking_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from recommender.evaluation.retrieval import evaluate_full_catalog
from recommender.models.matrix_factorization import PopularityBaseline, SimpleTwoTower


def test_metrics_with_variable_numbers_of_positives():
    """Invariant: Metrics must remain accurate when users have different numbers of positives."""
    user_recs = {
        0: [10, 20, 30, 40],
        1: [50, 60, 70, 80],
    }
    ground_truth = {
        0: {10},              # 1 positive -> Recall@2 = 1.0, Precision@2 = 0.5, NDCG@2 = 1.0
        1: {60, 70, 99},      # 3 positives -> at K=2 only item 60 is hit (rank 1 -> 2nd position)
    }

    assert abs(recall_at_k(user_recs[0], ground_truth[0], k=2) - 1.0) < 1e-6
    assert abs(precision_at_k(user_recs[0], ground_truth[0], k=2) - 0.5) < 1e-6
    assert abs(ndcg_at_k(user_recs[0], ground_truth[0], k=2) - 1.0) < 1e-6

    assert abs(recall_at_k(user_recs[1], ground_truth[1], k=2) - (1.0 / 3.0)) < 1e-6
    assert abs(precision_at_k(user_recs[1], ground_truth[1], k=2) - 0.5) < 1e-6

    agg = compute_user_ranking_metrics(user_recs, ground_truth, catalog_size=10, ks=[2, 4])
    assert abs(agg["Recall@2"] - (1.0 + 1.0 / 3.0) / 2.0) < 1e-6
    assert abs(catalog_coverage_at_k(user_recs.values(), catalog_size=10, k=2) - 0.4) < 1e-6


def test_full_catalog_evaluator_excludes_seen_items():
    """
    Invariant: Previously consumed movies in seen_items must be excluded from
    top-K recommendations during full-catalog evaluation.
    """
    model = SimpleTwoTower(num_users=2, num_movies=5, embedding_dim=4, normalize=True)
    with torch.no_grad():
        # Make user 0 identical to item 0 and item 1
        model.user_embedding.weight[0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        model.movie_embedding.weight[0] = torch.tensor([1.0, 0.0, 0.0, 0.0])  # Seen item!
        model.movie_embedding.weight[1] = torch.tensor([0.9, 0.1, 0.0, 0.0])  # Validation target!
        model.movie_embedding.weight[2] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        model.movie_embedding.weight[3] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        model.movie_embedding.weight[4] = torch.tensor([0.0, 0.0, 0.0, 1.0])

    candidates = torch.arange(5)
    ground_truth = {0: {1}}

    # Without seen-item exclusion, item 0 ranks #1 so Recall@1 for item 1 is 0.0
    metrics_no_filter = evaluate_full_catalog(
        model=model,
        user_ids=torch.tensor([0]),
        candidate_item_ids=candidates,
        ground_truth=ground_truth,
        seen_items={0: set()},
        ks=[1],
    )
    assert metrics_no_filter["Recall@1"] == 0.0

    # With item 0 in seen_items, item 0 is masked (-inf) and item 1 becomes #1 -> Recall@1 == 1.0
    metrics_with_filter = evaluate_full_catalog(
        model=model,
        user_ids=torch.tensor([0]),
        candidate_item_ids=candidates,
        ground_truth=ground_truth,
        seen_items={0: {0}},
        ks=[1],
    )
    assert metrics_with_filter["Recall@1"] == 1.0


def test_popularity_baseline_excludes_seen_items_and_matches_protocol():
    train_df = pl.DataFrame({
        "userId": [1, 2, 3, 1, 2, 1],
        "movieId": [100, 100, 100, 200, 200, 300],
    })
    movie_map = {100: 0, 200: 1, 300: 2}
    baseline = PopularityBaseline(train_df, movie_map).fit()

    # User 0 has already consumed the most popular movie (index 0), and their val target is index 1
    metrics = baseline.evaluate(
        ground_truth={0: {1}},
        seen_items={0: {0}},
        ks=[1],
    )
    assert metrics["Recall@1"] == 1.0
    assert metrics["NDCG@1"] == 1.0
