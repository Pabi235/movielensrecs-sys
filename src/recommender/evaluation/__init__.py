"""Full-catalog ranking evaluation and user-level retrieval metrics."""

from recommender.evaluation.metrics import (
    catalog_coverage_at_k,
    compute_user_ranking_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from recommender.evaluation.retrieval import (
    evaluate_full_catalog,
    run_segmented_error_analysis,
)

__all__ = [
    "recall_at_k",
    "precision_at_k",
    "ndcg_at_k",
    "catalog_coverage_at_k",
    "compute_user_ranking_metrics",
    "evaluate_full_catalog",
    "run_segmented_error_analysis",
]
