"""User-level ranking metrics: Recall@K, Precision@K, NDCG@K, and Coverage@K."""

import math
from typing import Dict, Iterable, List, Sequence, Set


def recall_at_k(recommended_items: Sequence[int], relevant_items: Set[int], k: int) -> float:
    """Computes Recall@K = |TopK(u) intersect I_u^{val}| / |I_u^{val}|."""
    if not relevant_items or k <= 0:
        return 0.0
    top_k = recommended_items[:k]
    hits = sum(1 for item in top_k if item in relevant_items)
    return hits / len(relevant_items)


def precision_at_k(recommended_items: Sequence[int], relevant_items: Set[int], k: int) -> float:
    """Computes Precision@K = |TopK(u) intersect I_u^{val}| / K."""
    if k <= 0:
        return 0.0
    top_k = recommended_items[:k]
    hits = sum(1 for item in top_k if item in relevant_items)
    return hits / k


def ndcg_at_k(recommended_items: Sequence[int], relevant_items: Set[int], k: int) -> float:
    """Computes binary NDCG@K with log2(rank + 2) discounting."""
    if not relevant_items or k <= 0:
        return 0.0
    top_k = recommended_items[:k]
    dcg = 0.0
    for rank, item in enumerate(top_k):
        if item in relevant_items:
            dcg += 1.0 / math.log2(rank + 2.0)

    ideal_hits = min(len(relevant_items), k)
    idcg = sum(1.0 / math.log2(rank + 2.0) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def catalog_coverage_at_k(
    all_user_recommendations: Iterable[Sequence[int]],
    catalog_size: int,
    k: int,
) -> float:
    """Computes Coverage@K = |Union_u TopK(u)| / |I| (Review Section G3)."""
    if catalog_size <= 0 or k <= 0:
        return 0.0
    unique_recommended: Set[int] = set()
    for recs in all_user_recommendations:
        unique_recommended.update(recs[:k])
    return len(unique_recommended) / catalog_size


def compute_user_ranking_metrics(
    user_recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    catalog_size: int,
    ks: List[int] = [1, 5, 10, 20, 50, 100],
) -> Dict[str, float]:
    """Aggregates Recall@K, Precision@K, NDCG@K, and Coverage@K across all users with non-empty ground truth."""
    valid_ks = [k for k in sorted(ks) if k > 0]
    recall_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
    precision_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
    ndcg_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
    recommended_sets: Dict[int, Set[int]] = {k: set() for k in valid_ks}

    for uid, relevant in ground_truth.items():
        if not relevant or uid not in user_recommendations:
            continue
        recs = user_recommendations[uid]
        for k in valid_ks:
            recall_lists[k].append(recall_at_k(recs, relevant, k))
            precision_lists[k].append(precision_at_k(recs, relevant, k))
            ndcg_lists[k].append(ndcg_at_k(recs, relevant, k))
            recommended_sets[k].update(recs[:k])

    metrics: Dict[str, float] = {}
    for k in valid_ks:
        n_users = len(recall_lists[k])
        metrics[f"Recall@{k}"] = sum(recall_lists[k]) / n_users if n_users else 0.0
        metrics[f"Precision@{k}"] = sum(precision_lists[k]) / n_users if n_users else 0.0
        metrics[f"NDCG@{k}"] = sum(ndcg_lists[k]) / n_users if n_users else 0.0
        metrics[f"Coverage@{k}"] = (
            len(recommended_sets[k]) / catalog_size if catalog_size > 0 else 0.0
        )
    metrics["evaluated_users"] = float(len(recall_lists[valid_ks[0]])) if valid_ks else 0.0
    return metrics
