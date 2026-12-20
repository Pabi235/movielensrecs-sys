"""Unit tests verifying duplicate-movie masking, known-positive masking, and history leak prevention."""

import torch

from recommender.data.sampling import KnownPositiveLookup, build_known_positive_mask
from recommender.losses.contrastive import InBatchRetrievalLoss, mask_duplicate_items
from recommender.losses.sampled_softmax import SampledSoftmaxLoss
from recommender.models.two_tower import FeatureEnrichedRetrievalModel, RetrievalModel


def test_duplicate_movie_never_becomes_negative_of_itself():
    """Invariant: A duplicate movie in a batch must be masked on off-diagonal positions."""
    logits = torch.zeros((3, 3), dtype=torch.float32)
    item_ids = torch.tensor([10, 20, 10])  # Columns 0 and 2 are the exact same movie

    masked = mask_duplicate_items(logits, item_ids)
    min_val = torch.finfo(logits.dtype).min

    # Diagonal entries must remain untouched
    assert masked[0, 0].item() == 0.0
    assert masked[1, 1].item() == 0.0
    assert masked[2, 2].item() == 0.0

    # Off-diagonal duplicate positions (0, 2) and (2, 0) must be masked to finfo.min
    assert masked[0, 2].item() == min_val
    assert masked[2, 0].item() == min_val

    # Non-duplicate off-diagonal entries must remain untouched
    assert masked[0, 1].item() == 0.0
    assert masked[1, 0].item() == 0.0


def test_known_positive_interaction_is_not_labeled_negative():
    """Invariant: A known positive interaction for user u_r in column c != r must be masked."""
    batch_users = torch.tensor([0, 1, 2])
    batch_items = torch.tensor([100, 200, 300])
    user_positives = {
        0: {100, 200},  # User 0 also interacted positively with item 200 (column 1)
        1: {200},
        2: {300, 100},  # User 2 also interacted positively with item 100 (column 0)
    }

    kp_mask = build_known_positive_mask(batch_users, batch_items, user_positives)
    assert kp_mask.shape == (3, 3)
    assert kp_mask[0, 1].item() is True
    assert kp_mask[0, 2].item() is False
    assert kp_mask[2, 0].item() is True

    u_emb = torch.tensor([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]])
    i_emb = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    loss_unmasked, _ = InBatchRetrievalLoss(
        temperature=0.1,
        use_logq=False,
        mask_duplicates=True,
        mask_known_positives=False,
    )(u_emb, i_emb, batch_items, known_positive_mask=kp_mask)

    loss_masked, diag = InBatchRetrievalLoss(
        temperature=0.1,
        use_logq=False,
        mask_duplicates=True,
        mask_known_positives=True,
    )(u_emb, i_emb, batch_items, known_positive_mask=kp_mask)

    assert loss_masked.item() < loss_unmasked.item()
    assert diag["masked_negatives_ratio"] > 0.0


def test_target_interaction_excluded_from_user_history_feature():
    """Invariant: The target interaction being predicted must be masked out of user history."""
    num_users, num_movies = 5, 10
    genres = torch.ones((num_movies, 4), dtype=torch.float32)
    years = torch.zeros(num_movies, dtype=torch.float32)
    history = torch.full((num_users, 4), num_movies, dtype=torch.long)
    history[0, 0] = 3  # User 0 has only movie 3 in history

    model = FeatureEnrichedRetrievalModel(
        num_users=num_users,
        num_movies=num_movies,
        movie_genre_features=genres,
        movie_year_features=years,
        user_history_padded=history,
        embedding_dim=16,
        hidden_dim=32,
        output_dim=16,
    )
    # Make movie 3's embedding distinctly non-zero
    with torch.no_grad():
        model.movie_embedding.weight[3].fill_(5.0)

    u_when_predicting_movie_3 = model.encode_user(
        torch.tensor([0]), target_movie_indices=torch.tensor([3])
    )
    u_when_predicting_movie_4 = model.encode_user(
        torch.tensor([0]), target_movie_indices=torch.tensor([4])
    )
    assert not torch.allclose(u_when_predicting_movie_3, u_when_predicting_movie_4)

    # All-padded row (target masked out the only history entry) must match empty-history user
    with torch.no_grad():
        model.user_embedding.weight[1].copy_(model.user_embedding.weight[0])
    u_empty_history = model.encode_user(torch.tensor([1]), target_movie_indices=None)
    assert torch.allclose(u_when_predicting_movie_3, u_empty_history, atol=1e-6)

    # Backward through F.embedding_bag must keep padding_idx gradient strictly zero
    loss = u_when_predicting_movie_4.sum()
    loss.backward()
    assert torch.all(model.movie_embedding.weight.grad[model.padding_idx] == 0.0)


def test_model_settings_match_instantiated_architecture():
    """Invariant: RetrievalModel must wire embedding_dim, hidden_dim, and output_dim (Fix B6)."""
    model = RetrievalModel(
        num_users=20,
        num_movies=30,
        embedding_dim=32,
        hidden_dim=96,
        output_dim=48,
        use_layer_norm=False,
    )
    u_out, m_out = model(torch.tensor([0, 1]), torch.tensor([2, 3]))
    assert u_out.shape == (2, 48)
    assert m_out.shape == (2, 48)
    assert model.user_tower[1].in_features == 32
    assert model.user_tower[1].out_features == 96
    assert model.user_tower[3].in_features == 96
    assert model.user_tower[3].out_features == 48


def test_vectorized_known_positive_lookup_matches_reference():
    """Invariant: Vectorized searchsorted KnownPositiveLookup matches Python loop bit-for-bit."""
    user_positives = {
        0: {10, 20, 35, 100},
        1: {20, 50},
        3: {10, 99, 200},
        7: set(),
    }
    lookup = KnownPositiveLookup(user_positives)
    batch_users = torch.tensor([0, 1, 2, 3, 7, 0], dtype=torch.long)
    batch_items = torch.tensor([10, 20, 30, 50, 99, 100], dtype=torch.long)

    ref_mask = build_known_positive_mask(batch_users, batch_items, user_positives)
    fast_mask = build_known_positive_mask(
        batch_users, batch_items, user_positives, lookup=lookup
    )
    assert torch.equal(ref_mask, fast_mask)

    # Also verify rectangular sampled-negative mask in SampledSoftmaxLoss
    neg_ids = torch.tensor(
        [
            [20, 99, 100, 5],
            [10, 50, 77, 20],
            [10, 20, 30, 40],
            [99, 200, 1, 2],
            [10, 20, 30, 40],
            [35, 10, 2, 3],
        ],
        dtype=torch.long,
    )
    torch.manual_seed(0)
    u_emb = torch.randn(6, 8)
    pos_emb = torch.randn(6, 8)
    neg_emb = torch.randn(6, 4, 8)
    pos_ids = torch.tensor([10, 20, 30, 10, 50, 100], dtype=torch.long)

    loss_fn = SampledSoftmaxLoss(temperature=0.1, use_logq=False)
    loss_ref, diag_ref = loss_fn(
        u_emb, pos_emb, neg_emb, pos_ids, neg_ids,
        user_ids=batch_users, user_positives=user_positives,
    )
    loss_fast, diag_fast = loss_fn(
        u_emb, pos_emb, neg_emb, pos_ids, neg_ids,
        user_ids=batch_users, known_positive_lookup=lookup,
    )
    assert torch.allclose(loss_ref, loss_fast, atol=1e-6)
    assert abs(diag_ref["masked_negatives_ratio"] - diag_fast["masked_negatives_ratio"]) < 1e-6
