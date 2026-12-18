"""Unit tests for InBatchRetrievalLoss, MultiPositiveInBatchLoss, and SampledSoftmaxLoss."""

import torch

from recommender.losses.contrastive import InBatchRetrievalLoss, MultiPositiveInBatchLoss
from recommender.losses.sampled_softmax import SampledSoftmaxLoss


def test_logq_correction_operates_on_candidate_columns():
    """
    Invariant: Subtracting log(Q) must penalize high-probability (popular) negative
    candidate columns relative to low-probability (rare) candidate columns.
    """
    u_emb = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    i_emb = torch.tensor([[1.0, 0.0], [1.0, 0.0]])  # Both items have identical raw similarity to user 0
    item_ids = torch.tensor([10, 20])

    # Case A: Negative candidate (col 1) has tiny Q -> large boost (-log Q is huge) -> higher loss for row 0
    probs_rare_neg = torch.tensor([0.5, 1e-4])
    # Case B: Negative candidate (col 1) has high Q -> small boost -> lower loss for row 0
    probs_pop_neg = torch.tensor([1e-4, 0.5])

    loss_fn = InBatchRetrievalLoss(
        temperature=0.1,
        use_logq=True,
        mask_duplicates=True,
        mask_known_positives=False,
    )
    loss_a, diag_a = loss_fn(u_emb, i_emb, item_ids, item_probs=probs_rare_neg)
    loss_b, diag_b = loss_fn(u_emb, i_emb, item_ids, item_probs=probs_pop_neg)

    assert not torch.isclose(loss_a, loss_b)
    # Raw losses must be identical because raw embeddings and temperatures are identical
    assert abs(diag_a["raw_loss"] - diag_b["raw_loss"]) < 1e-5


def test_multi_positive_in_batch_loss_handles_multiple_positives():
    loss_fn = MultiPositiveInBatchLoss(temperature=0.1, use_logq=False)
    u_emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    i_emb = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    item_ids = torch.tensor([10, 20, 10])
    loss, diag = loss_fn(u_emb, i_emb, item_ids)
    assert loss.item() > 0.0
    assert "raw_loss" in diag


def test_sampled_softmax_masks_colliding_negatives():
    loss_fn = SampledSoftmaxLoss(temperature=0.1, use_logq=True)
    u_emb = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    pos_emb = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    neg_emb = torch.tensor([
        [[1.0, 0.0], [0.0, 1.0]],  # First negative for user 0 collides with positive item 5
        [[1.0, 0.0], [0.0, 1.0]],
    ])
    pos_ids = torch.tensor([5, 6])
    neg_ids = torch.tensor([[5, 7], [8, 6]])  # Collisions at (0, 0) and (1, 1)
    pos_probs = torch.tensor([0.1, 0.1])
    neg_probs = torch.tensor([[0.1, 0.1], [0.1, 0.1]])

    loss, diag = loss_fn(
        user_embeddings=u_emb,
        pos_item_embeddings=pos_emb,
        neg_item_embeddings=neg_emb,
        pos_item_ids=pos_ids,
        neg_item_ids=neg_ids,
        pos_item_probs=pos_probs,
        neg_item_probs=neg_probs,
    )
    assert loss.item() >= 0.0
    assert abs(diag["masked_negatives_ratio"] - 0.5) < 1e-6
