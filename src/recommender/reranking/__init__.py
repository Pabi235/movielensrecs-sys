"""Stage-2 Target-Aware Cross-Attention Transformer Reranking Package (Experiment 8)."""

from recommender.reranking.candidate_cache import (
    Stage1CandidateCache,
    build_hybrid_candidate_cache,
    build_seen_dict_from_df,
    build_stage1_candidate_cache,
    split_train_for_reranker,
)
from recommender.reranking.cross_attention_model import (
    CrossAttentionReranker,
    ItemSemanticSpine,
    PreLNSelfAttentionBlock,
    TargetCrossAttentionBlock,
    compute_zscored_logq_features,
)
from recommender.reranking.evaluator import (
    evaluate_stage1_pool_ceiling,
    evaluate_two_stage_reranker,
    rerank_candidates_topk,
)
from recommender.reranking.losses import HybridListwiseRankingLoss
from recommender.reranking.sequence_store import (
    CSRBehavioralTimeline,
    PrecomputedSequenceBank,
    compute_user_max_timestamps,
)
from recommender.reranking.slate_dataset import StratifiedSlateDataset
from recommender.reranking.trainer import (
    CrossAttentionTrainer,
    build_decoupled_reranker_optimizer,
)

__all__ = [
    "CSRBehavioralTimeline",
    "CrossAttentionReranker",
    "CrossAttentionTrainer",
    "HybridListwiseRankingLoss",
    "ItemSemanticSpine",
    "PreLNSelfAttentionBlock",
    "PrecomputedSequenceBank",
    "Stage1CandidateCache",
    "StratifiedSlateDataset",
    "TargetCrossAttentionBlock",
    "build_decoupled_reranker_optimizer",
    "build_hybrid_candidate_cache",
    "build_seen_dict_from_df",
    "build_stage1_candidate_cache",
    "compute_user_max_timestamps",
    "compute_zscored_logq_features",
    "evaluate_stage1_pool_ceiling",
    "evaluate_two_stage_reranker",
    "rerank_candidates_topk",
    "split_train_for_reranker",
]
