"""Contrastive in-batch and explicit sampled-softmax loss functions."""

from recommender.losses.contrastive import (
    InBatchRetrievalLoss,
    MultiPositiveInBatchLoss,
    mask_duplicate_items,
)
from recommender.losses.mixed_negative import MixedNegativeRetrievalLoss
from recommender.losses.sampled_softmax import SampledSoftmaxLoss

__all__ = [
    "mask_duplicate_items",
    "InBatchRetrievalLoss",
    "MultiPositiveInBatchLoss",
    "MixedNegativeRetrievalLoss",
    "SampledSoftmaxLoss",
]
