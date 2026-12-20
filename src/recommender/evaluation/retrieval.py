"""Full-catalog exact retrieval evaluator and segmented error analysis (Review Sections C3 & G)."""

import math
from typing import Dict, List, Optional, Set, Tuple
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.inference_mode()
def evaluate_full_catalog(
    model: nn.Module,
    user_ids: torch.Tensor,
    candidate_item_ids: torch.Tensor,
    ground_truth: Dict[int, Set[int]],
    seen_items: Dict[int, Set[int]],
    ks: List[int] = [1, 5, 10, 20, 50, 100],
    batch_size: int = 512,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Evaluates a retrieval model against the complete eligible movie catalog:
      1. Computes candidate movie embeddings once across the catalog.
      2. Ranks all catalog movies for each unique evaluation user.
      3. Excludes previously consumed items (seen_items) prior to Top-K selection.
      4. Computes user-level Recall@K, Precision@K, NDCG@K, and catalog Coverage@K.
    Supports passing either a single `k: int` (via `ks`) or a list of `ks: List[int]`.
    """
    model.eval()
    dev = torch.device(device)

    if isinstance(ks, int):
        ks_list = [ks]
    else:
        ks_list = list(ks)

    valid_ks = [k for k in sorted(ks_list) if 0 < k <= len(candidate_item_ids)]
    if not valid_ks:
        raise ValueError("Invalid ks for candidate catalog size.")
    max_k = max(valid_ks)

    candidate_item_ids = candidate_item_ids.to(device=dev, dtype=torch.long)

    # Precompute all candidate movie embeddings once
    item_embeddings_list = []
    for item_batch in candidate_item_ids.split(2048):
        if hasattr(model, "get_movie_embeddings"):
            movie_embeddings = model.get_movie_embeddings(item_batch)
        else:
            movie_embeddings = F.normalize(model.movie_tower(item_batch), dim=-1)
        item_embeddings_list.append(movie_embeddings)
    item_embeddings = torch.cat(item_embeddings_list, dim=0)

    # Optional learned item bias (Tier 1 #6): score as (cos / tau) + b_i
    item_biases: Optional[torch.Tensor] = None
    score_temperature = 1.0
    if getattr(model, "use_item_bias", False) and hasattr(model, "get_item_bias"):
        bias_tensor = model.get_item_bias(candidate_item_ids)
        if bias_tensor is not None:
            item_biases = bias_tensor.to(device=dev, dtype=item_embeddings.dtype)
            score_temperature = float(getattr(model, "score_temperature", 1.0))

    item_to_col = {
        int(item_id): idx
        for idx, item_id in enumerate(candidate_item_ids.cpu().tolist())
    }

    discounts = [1.0 / math.log2(rank + 2.0) for rank in range(max_k)]
    recall_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
    precision_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
    ndcg_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
    recommended_sets: Dict[int, Set[int]] = {k: set() for k in valid_ks}

    for user_batch in user_ids.split(batch_size):
        user_batch = user_batch.to(device=dev, dtype=torch.long)
        if hasattr(model, "get_user_embeddings"):
            user_embeddings = model.get_user_embeddings(user_batch)
        else:
            user_embeddings = F.normalize(model.user_tower(user_batch), dim=-1)

        if item_biases is not None:
            scores = (user_embeddings @ item_embeddings.T) / score_temperature + item_biases.unsqueeze(0)
        else:
            scores = user_embeddings @ item_embeddings.T
        batch_user_ids = user_batch.cpu().tolist()

        # Exclude historical interactions per user using a single vectorized GPU index write
        rows_to_mask: List[int] = []
        cols_to_mask: List[int] = []
        for row, user_id in enumerate(batch_user_ids):
            seen = seen_items.get(int(user_id))
            if seen:
                for seen_item_id in seen:
                    col = item_to_col.get(int(seen_item_id))
                    if col is not None:
                        rows_to_mask.append(row)
                        cols_to_mask.append(col)
        if rows_to_mask:
            row_idx = torch.tensor(rows_to_mask, dtype=torch.long, device=dev)
            col_idx = torch.tensor(cols_to_mask, dtype=torch.long, device=dev)
            scores[row_idx, col_idx] = float("-inf")

        top_indices = torch.topk(scores, k=max_k, dim=1).indices
        top_item_ids = candidate_item_ids[top_indices].cpu().tolist()

        for user_id, recommendations in zip(batch_user_ids, top_item_ids):
            relevant = ground_truth.get(int(user_id), set())
            if not relevant:
                continue

            hits = [1 if item_id in relevant else 0 for item_id in recommendations]
            num_rel = len(relevant)

            for k in valid_ks:
                hits_k = hits[:k]
                num_hits = sum(hits_k)
                recall_lists[k].append(num_hits / num_rel)
                precision_lists[k].append(num_hits / k)
                recommended_sets[k].update(recommendations[:k])

                dcg = sum(h * d for h, d in zip(hits_k, discounts[:k]))
                ideal_hits = min(num_rel, k)
                idcg = sum(discounts[:ideal_hits])
                ndcg_lists[k].append(dcg / idcg if idcg > 0 else 0.0)

    metrics: Dict[str, float] = {}
    catalog_size = len(candidate_item_ids)
    for k in valid_ks:
        n_users = len(recall_lists[k])
        metrics[f"Recall@{k}"] = sum(recall_lists[k]) / n_users if n_users else 0.0
        metrics[f"Precision@{k}"] = sum(precision_lists[k]) / n_users if n_users else 0.0
        metrics[f"NDCG@{k}"] = sum(ndcg_lists[k]) / n_users if n_users else 0.0
        metrics[f"Coverage@{k}"] = (
            len(recommended_sets[k]) / catalog_size if catalog_size else 0.0
        )
    metrics["evaluated_users"] = float(len(recall_lists[valid_ks[0]]))
    return metrics


def run_segmented_error_analysis(
    model: nn.Module,
    candidate_item_ids: torch.Tensor,
    ground_truth: Dict[int, Set[int]],
    seen_items: Dict[int, Set[int]],
    train_user_positives: Dict[int, Set[int]],
    train_df: pl.DataFrame,
    movie_map: Dict[int, int],
    k: int = 20,
    batch_size: int = 512,
    device: str = "cpu",
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Breaks down full-catalog retrieval performance across:
      1. User Activity Segments (1-10, 11-50, 51-200, >200 training interactions)
      2. Item Popularity Buckets (Head: Top 10%, Middle: 10%-50%, Tail: Bottom 50%)
    (Addresses Review Section G).
    """
    activity_buckets: Dict[str, Dict[int, Set[int]]] = {
        "1_Light (1-10)": {},
        "2_Moderate (11-50)": {},
        "3_Heavy (51-200)": {},
        "4_Power (>200)": {},
    }
    for uid, rel_items in ground_truth.items():
        n_train = len(train_user_positives.get(uid, set()))
        if n_train <= 10:
            activity_buckets["1_Light (1-10)"][uid] = rel_items
        elif n_train <= 50:
            activity_buckets["2_Moderate (11-50)"][uid] = rel_items
        elif n_train <= 200:
            activity_buckets["3_Heavy (51-200)"][uid] = rel_items
        else:
            activity_buckets["4_Power (>200)"][uid] = rel_items

    user_segment_rows = []
    for seg_name, seg_gt in activity_buckets.items():
        if not seg_gt:
            continue
        seg_uids = torch.tensor(sorted(seg_gt.keys()), dtype=torch.long)
        m = evaluate_full_catalog(
            model=model,
            user_ids=seg_uids,
            candidate_item_ids=candidate_item_ids,
            ground_truth=seg_gt,
            seen_items=seen_items,
            ks=[k],
            batch_size=batch_size,
            device=device,
        )
        user_segment_rows.append({
            "User_Activity_Segment": seg_name,
            "Users": int(m["evaluated_users"]),
            f"Recall@{k}": m[f"Recall@{k}"],
            f"NDCG@{k}": m[f"NDCG@{k}"],
            f"Coverage@{k}": m[f"Coverage@{k}"],
        })

    pop_sorted = (
        train_df.group_by("movieId")
        .len()
        .sort("len", descending=True)["movieId"]
        .to_list()
    )
    ranked_mids = [movie_map[int(m)] for m in pop_sorted if int(m) in movie_map]
    n_items = len(ranked_mids)
    head_cut = max(int(n_items * 0.10), 1)
    mid_cut = max(int(n_items * 0.50), head_cut + 1)

    pop_sets = {
        "1_Head (Top 10%)": set(ranked_mids[:head_cut]),
        "2_Middle (10%-50%)": set(ranked_mids[head_cut:mid_cut]),
        "3_Tail (Bottom 50%)": set(ranked_mids[mid_cut:]),
    }

    item_bucket_rows = []
    for bucket_name, bucket_items in pop_sets.items():
        bucket_gt = {
            uid: (rel & bucket_items)
            for uid, rel in ground_truth.items()
            if (rel & bucket_items)
        }
        if not bucket_gt:
            continue
        bucket_uids = torch.tensor(sorted(bucket_gt.keys()), dtype=torch.long)
        m = evaluate_full_catalog(
            model=model,
            user_ids=bucket_uids,
            candidate_item_ids=candidate_item_ids,
            ground_truth=bucket_gt,
            seen_items=seen_items,
            ks=[k],
            batch_size=batch_size,
            device=device,
        )
        item_bucket_rows.append({
            "Item_Popularity_Bucket": bucket_name,
            "Evaluated_Users": int(m["evaluated_users"]),
            f"Recall@{k}": m[f"Recall@{k}"],
            f"NDCG@{k}": m[f"NDCG@{k}"],
        })

    return pl.DataFrame(user_segment_rows), pl.DataFrame(item_bucket_rows)
