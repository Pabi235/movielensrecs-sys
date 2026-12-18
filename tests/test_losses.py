"""Unit tests for InBatchRetrievalLoss, MultiPositiveInBatchLoss, and SampledSoftmaxLoss."""

import torch

from recommender.losses.contrastive import InBatchRetrievalLoss, MultiPositiveInBatchLoss
from recommender.losses.sampled_softmax import SampledSoftmaxLoss


def test_logq_correction_operates_on_candidate_columns():
    """
    Invariant: Subtracting log(Q) must broadcast across candidate columns (dim=1),
    matching raw_logits - log(Q).unsqueeze(0) (not row-wise and not raw logits).
    """
    u_emb = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    i_emb = torch.tensor([[1.0, 0.0], [0.8, 0.6]])
    item_ids = torch.tensor([10, 20])
    temperature = 0.1

    probs_skewed = torch.tensor([0.5, 1e-4])
    probs_uniform = torch.tensor([0.5, 0.5])

    loss_fn = InBatchRetrievalLoss(
        temperature=temperature,
        use_logq=True,
        mask_duplicates=True,
        mask_known_positives=False,
    )
    loss_skewed, diag_skewed = loss_fn(u_emb, i_emb, item_ids, item_probs=probs_skewed)
    loss_uniform, diag_uniform = loss_fn(u_emb, i_emb, item_ids, item_probs=probs_uniform)

    # Exact column-wise reference calculation
    u_norm = torch.nn.functional.normalize(u_emb, dim=-1)
    i_norm = torch.nn.functional.normalize(i_emb, dim=-1)
    raw_logits = (u_norm @ i_norm.T) / temperature
    expected_col_loss = torch.nn.functional.cross_entropy(
        raw_logits - torch.log(probs_skewed).unsqueeze(0),
        torch.arange(2),
    )

    assert torch.isclose(loss_skewed, expected_col_loss, atol=1e-5)
    assert not torch.isclose(loss_skewed, loss_uniform)
    # Uniform Q adds the same constant to every column, so corrected loss equals raw loss
    assert abs(loss_uniform.item() - diag_uniform["raw_loss"]) < 1e-5
    # Raw losses must be identical regardless of Q
    assert abs(diag_skewed["raw_loss"] - diag_uniform["raw_loss"]) < 1e-5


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
