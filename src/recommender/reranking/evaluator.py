"""Batched Two-Stage Cross-Attention inference, full-catalog parity evaluator & oracle diagnostics."""

from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import torch

from recommender.gbdt.ranker_ensemble import evaluate_topk_arrays
from recommender.reranking.candidate_cache import Stage1CandidateCache
from recommender.reranking.cross_attention_model import CrossAttentionReranker
from recommender.reranking.sequence_store import CSRBehavioralTimeline, PrecomputedSequenceBank


def evaluate_stage1_pool_ceiling(
    cache: Stage1CandidateCache,
    eval_user_ids: np.ndarray,
    ground_truth: Dict[int, Set[int]],
    catalog_size: int,
    ks: List[int] = [1, 5, 10, 20, 50, 100, 300],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Computes:
      1. `stage1_metrics`: Exact Stage-1 baseline metrics directly from `cache.cand_ids[eval_user_ids]`
      2. `oracle_metrics`: Theoretical upper-bound metrics achievable by an Oracle Stage-2 reranker
         that moves every retrieved ground-truth hit inside Top-C to ranks #1..#hits.
    """
    u_arr = np.asarray(eval_user_ids, dtype=np.int64)
    cands = cache.cand_ids[u_arr]
    top_c = cands.shape[1]
    valid_ks = [k for k in sorted(ks) if 0 < k <= top_c]

    stage1_metrics = evaluate_topk_arrays(
        user_ids=u_arr,
        top_item_ids=cands,
        ground_truth=ground_truth,
        catalog_size=catalog_size,
        ks=valid_ks,
    )

    # Build Oracle permutation per user placing hits first
    oracle_cands = cands.copy()
    for row_idx, uid in enumerate(u_arr.tolist()):
        rel = ground_truth.get(int(uid))
        if not rel:
            continue
        row = oracle_cands[row_idx]
        hits = [m for m in row if int(m) in rel]
        if hits:
            non_hits = [m for m in row if int(m) not in rel]
            oracle_cands[row_idx] = np.asarray(hits + non_hits, dtype=np.int32)

    oracle_metrics = evaluate_topk_arrays(
        user_ids=u_arr,
        top_item_ids=oracle_cands,
        ground_truth=ground_truth,
        catalog_size=catalog_size,
        ks=valid_ks,
    )
    return stage1_metrics, oracle_metrics


@torch.inference_mode()
def rerank_candidates_topk(
    model: CrossAttentionReranker,
    cache: Stage1CandidateCache,
    eval_user_ids: np.ndarray,
    timeline: Optional[CSRBehavioralTimeline] = None,
    user_cutoff_timestamps: Optional[np.ndarray] = None,
    seq_bank: Optional[PrecomputedSequenceBank] = None,
    out_top_k: int = 100,
    batch_size: int = 512,
    device: str = "cpu",
) -> np.ndarray:
    """
    Scores all `C` Stage-1 candidates per user in parallel via `CrossAttentionReranker`
    and returns sorted `int32[len(eval_user_ids), out_top_k]` predicted item arrays.
    """
    if seq_bank is None and (timeline is None or user_cutoff_timestamps is None):
        raise ValueError("Provide either `seq_bank` or `(timeline, user_cutoff_timestamps)`.")

    model.eval()
    dev = torch.device(device)
    u_arr = np.asarray(eval_user_ids, dtype=np.int64)
    n_eval = len(u_arr)
    top_c = int(cache.cand_ids.shape[1])
    keep_k = min(int(out_top_k), top_c)
    log_max_rank = float(np.log1p(float(top_c + 1)))

    ranks_1_to_c = np.arange(1, top_c + 1, dtype=np.float32)
    rank_feat_row = (1.0 - np.log1p(ranks_1_to_c) / log_max_rank).astype(np.float32)

    reranked_top_items = np.empty((n_eval, keep_k), dtype=np.int32)
    use_cuda_amp = dev.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_cuda_amp and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        u_batch = u_arr[start:end]

        if seq_bank is not None:
            row_idx = np.arange(start, end, dtype=np.int64)
            h_items, h_ratings, h_lags, h_dt, h_valid = seq_bank.get_batch_tensors(row_idx)
        else:
            assert timeline is not None and user_cutoff_timestamps is not None
            ts_batch = user_cutoff_timestamps[start:end]
            h_items, h_ratings, h_lags, h_dt, h_valid = timeline.extract_batch_sequences(
                user_ids=u_batch,
                query_timestamps=ts_batch,
                exclude_targets=None,
                max_len=model.max_history_len,
            )

        c_ids_np = cache.cand_ids[u_batch]
        c_cos_np = cache.cand_scores[u_batch].astype(np.float32)
        c_rank_np = np.broadcast_to(rank_feat_row, c_ids_np.shape).copy()

        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_cuda_amp):
            logits = model(
                hist_items=h_items.to(dev),
                hist_ratings=h_ratings.to(dev),
                hist_lags=h_lags.to(dev),
                hist_log_dt=h_dt.to(dev),
                hist_valid_mask=h_valid.to(dev),
                cand_items=torch.from_numpy(c_ids_np.astype(np.int64)).to(dev),
                cand_s1_cos=torch.from_numpy(c_cos_np).to(dev),
                cand_s1_rank_feat=torch.from_numpy(c_rank_np).to(dev),
            )

        order = torch.topk(logits.float(), k=keep_k, dim=1).indices.cpu().numpy()
        reranked_top_items[start:end] = np.take_along_axis(c_ids_np, order, axis=1)

    return reranked_top_items


def evaluate_two_stage_reranker(
    model: CrossAttentionReranker,
    cache: Stage1CandidateCache,
    eval_user_ids: np.ndarray,
    ground_truth: Dict[int, Set[int]],
    catalog_size: int,
    timeline: Optional[CSRBehavioralTimeline] = None,
    user_cutoff_timestamps: Optional[np.ndarray] = None,
    seq_bank: Optional[PrecomputedSequenceBank] = None,
    ks: List[int] = [1, 5, 10, 20, 50, 100],
    batch_size: int = 512,
    device: str = "cpu",
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Reranks all Stage-1 candidates per user via `CrossAttentionReranker` and evaluates
    exact full-catalog metrics via `evaluate_topk_arrays` (bit-for-bit parity with Exp 6 & Exp 7).
    """
    max_k = min(max(ks), int(cache.cand_ids.shape[1]))
    top_items = rerank_candidates_topk(
        model=model,
        cache=cache,
        eval_user_ids=eval_user_ids,
        timeline=timeline,
        user_cutoff_timestamps=user_cutoff_timestamps,
        seq_bank=seq_bank,
        out_top_k=max_k,
        batch_size=batch_size,
        device=device,
    )
    metrics = evaluate_topk_arrays(
        user_ids=np.asarray(eval_user_ids, dtype=np.int64),
        top_item_ids=top_items,
        ground_truth=ground_truth,
        catalog_size=catalog_size,
        ks=ks,
    )
    return metrics, top_items
