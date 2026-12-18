"""Unit tests for item sampling probabilities Q(i) and NegativeSampler strategies."""

import polars as pl
import torch

from recommender.data.sampling import NegativeSampler, compute_item_sampling_probabilities


def test_empirical_item_sampling_probabilities():
    train_df = pl.DataFrame({
        "userId": [1, 2, 3, 4, 5, 6],
        "movieId": [10, 10, 10, 20, 20, 30],
    })
    movie_map = {10: 0, 20: 1, 30: 2}

    prob_map, prob_tensor = compute_item_sampling_probabilities(
        train_df=train_df,
        movie_map=movie_map,
        smoothing_alpha=1.0,
    )

    assert abs(prob_map[10] - 0.5) < 1e-5
    assert abs(prob_map[20] - (2.0 / 6.0)) < 1e-5
    assert abs(prob_map[30] - (1.0 / 6.0)) < 1e-5
    assert torch.isclose(prob_tensor.sum(), torch.tensor(1.0), atol=1e-5)
    assert prob_tensor[0] > prob_tensor[1] > prob_tensor[2]


def test_smoothed_popularity_flattens_head_items():
    train_df = pl.DataFrame({
        "userId": list(range(10)),
        "movieId": [100] * 9 + [200],
    })
    movie_map = {100: 0, 200: 1}

    _, probs_raw = compute_item_sampling_probabilities(train_df, movie_map, smoothing_alpha=1.0)
    _, probs_smoothed = compute_item_sampling_probabilities(train_df, movie_map, smoothing_alpha=0.5)

    # Smoothed popularity should assign higher tail probability than raw popularity
    assert probs_smoothed[1] > probs_raw[1]
    assert probs_smoothed[0] < probs_raw[0]


def test_negative_sampler_strategies():
    emp = torch.tensor([0.7, 0.2, 0.1])
    for strategy in ("uniform", "popularity", "smoothed_popularity", "mixed"):
        sampler = NegativeSampler(
            num_items=3,
            empirical_probs=emp,
            strategy=strategy,
            smoothing_alpha=0.75,
            uniform_mix_ratio=0.25,
        )
        ids, probs = sampler.sample(batch_size=4, num_negatives=5)
        assert ids.shape == (4, 5)
        assert probs.shape == (4, 5)
        assert (probs > 0).all()
        assert torch.isclose(sampler.sampling_probs.sum(), torch.tensor(1.0), atol=1e-5)
