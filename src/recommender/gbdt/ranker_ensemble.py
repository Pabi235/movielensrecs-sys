"""Tree-based GBDT ranking ensemble (LightGBM + CatBoost + XGBoost) & full-catalog evaluation."""

from typing import Dict, List, Optional, Set, Tuple
import math
import time
import numpy as np
import polars as pl
import torch

from recommender.gbdt.features import FEATURE_NAMES, TabularFeatureBuilder
from recommender.gbdt.retrievers import ClassicalRetrieverSuite


def split_train_for_gbdt(
    train_df: pl.DataFrame,
    min_interactions: int = 6,
    k_target: int = 2,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Leak-free internal temporal split strictly inside `train_df`:
    holds out each active user's last `k_target` training positives as GBDT supervision
    targets (`gbdt_target_df`), leaving `train_base_df` for fitting Stage-1 retrievers
    and computing Stage-2 tabular features.
    """
    ranked = train_df.sort(["userId", "timestamp"]).with_columns(
        pl.col("userId").len().over("userId").alias("_cnt"),
        pl.col("timestamp").rank("ordinal", descending=True).over("userId").alias("_trank"),
    )
    is_target = (pl.col("_cnt") >= min_interactions) & (pl.col("_trank") <= k_target)
    drop_cols = ["_cnt", "_trank"]
    train_base_df = ranked.filter(~is_target).drop(drop_cols)
    gbdt_target_df = ranked.filter(is_target).drop(drop_cols)
    return train_base_df, gbdt_target_df


def build_ranking_labels(
    user_ids: np.ndarray,
    cand_items: np.ndarray,
    ground_truth: Dict[int, Set[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructs binary relevance labels `y: int32[N_users, C]` and boolean mask
    `has_hit: bool[N_users]` indicating users with >= 1 positive hit in `cand_items`.
    """
    n_users, c = cand_items.shape
    labels = np.zeros((n_users, c), dtype=np.int32)
    for row_idx, uid in enumerate(user_ids):
        rel = ground_truth.get(int(uid))
        if not rel:
            continue
        row_cands = cand_items[row_idx]
        for col_idx in range(c):
            if int(row_cands[col_idx]) in rel:
                labels[row_idx, col_idx] = 1
    has_hit = labels.sum(axis=1) > 0
    return labels, has_hit


def evaluate_topk_arrays(
    user_ids: np.ndarray,
    top_item_ids: np.ndarray,
    ground_truth: Dict[int, Set[int]],
    catalog_size: int,
    ks: List[int] = [1, 5, 10, 20, 50, 100],
) -> Dict[str, float]:
    """
    Exact full-catalog ranking evaluator matching `evaluate_full_catalog` bit-for-bit
    given pre-ranked candidate arrays `top_item_ids: int32[N_users, max_k]`.
    """
    max_avail = top_item_ids.shape[1]
    valid_ks = [k for k in sorted(ks) if 0 < k <= max_avail]
    if not valid_ks:
        raise ValueError(f"No valid ks in {ks} for candidate width {max_avail}.")
    max_k = max(valid_ks)
    discounts = [1.0 / math.log2(rank + 2.0) for rank in range(max_k)]

    recall_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
    precision_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
    ndcg_lists: Dict[int, List[float]] = {k: [] for k in valid_ks}
    recommended_sets: Dict[int, Set[int]] = {k: set() for k in valid_ks}

    for u_idx, recs in zip(user_ids.tolist(), top_item_ids[:, :max_k].tolist()):
        relevant = ground_truth.get(int(u_idx))
        if not relevant:
            continue
        hits = [1 if item_id in relevant else 0 for item_id in recs]
        num_rel = len(relevant)
        for k in valid_ks:
            hits_k = hits[:k]
            num_hits = sum(hits_k)
            recall_lists[k].append(num_hits / num_rel)
            precision_lists[k].append(num_hits / k)
            recommended_sets[k].update(recs[:k])

            dcg = sum(h * d for h, d in zip(hits_k, discounts[:k]))
            ideal_hits = min(num_rel, k)
            idcg = sum(discounts[:ideal_hits])
            ndcg_lists[k].append(dcg / idcg if idcg > 0 else 0.0)

    metrics: Dict[str, float] = {}
    for k in valid_ks:
        n_u = len(recall_lists[k])
        metrics[f"Recall@{k}"] = sum(recall_lists[k]) / n_u if n_u else 0.0
        metrics[f"Precision@{k}"] = sum(precision_lists[k]) / n_u if n_u else 0.0
        metrics[f"NDCG@{k}"] = sum(ndcg_lists[k]) / n_u if n_u else 0.0
        metrics[f"Coverage@{k}"] = len(recommended_sets[k]) / catalog_size if catalog_size else 0.0
    metrics["evaluated_users"] = float(len(recall_lists[valid_ks[0]]))
    return metrics


def segmented_error_analysis_from_topk(
    user_ids: np.ndarray,
    top_item_ids: np.ndarray,
    ground_truth: Dict[int, Set[int]],
    train_user_positives: Dict[int, Set[int]],
    train_df: pl.DataFrame,
    movie_map: Dict[int, int],
    k: int = 20,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Matches `run_segmented_error_analysis` (Section G) directly from ranked Top-K arrays.
    """
    catalog_size = len(movie_map)
    uid_to_row = {int(u): idx for idx, u in enumerate(user_ids.tolist())}

    activity_buckets: Dict[str, Dict[int, Set[int]]] = {
        "1_Light (1-10)": {},
        "2_Moderate (11-50)": {},
        "3_Heavy (51-200)": {},
        "4_Power (>200)": {},
    }
    for uid, rel_items in ground_truth.items():
        if uid not in uid_to_row:
            continue
        n_train = len(train_user_positives.get(uid, set()))
        if n_train <= 10:
            activity_buckets["1_Light (1-10)"][uid] = rel_items
        elif n_train <= 50:
            activity_buckets["2_Moderate (11-50)"][uid] = rel_items
        elif n_train <= 200:
            activity_buckets["3_Heavy (51-200)"][uid] = rel_items
        else:
            activity_buckets["4_Power (>200)"][uid] = rel_items

    user_rows = []
    for seg_name, seg_gt in activity_buckets.items():
        if not seg_gt:
            continue
        seg_uids = np.array(sorted(seg_gt.keys()), dtype=np.int32)
        seg_rows = np.array([uid_to_row[int(u)] for u in seg_uids], dtype=np.int32)
        m = evaluate_topk_arrays(
            seg_uids, top_item_ids[seg_rows], seg_gt, catalog_size=catalog_size, ks=[k]
        )
        user_rows.append({
            "User_Activity_Segment": seg_name,
            "Users": int(m["evaluated_users"]),
            f"Recall@{k}": m[f"Recall@{k}"],
            f"NDCG@{k}": m[f"NDCG@{k}"],
            f"Coverage@{k}": m[f"Coverage@{k}"],
        })

    pop_sorted = (
        train_df.group_by("movieId").len().sort("len", descending=True)["movieId"].to_list()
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

    item_rows = []
    for bucket_name, bucket_items in pop_sets.items():
        bucket_gt = {
            uid: (rel & bucket_items)
            for uid, rel in ground_truth.items()
            if uid in uid_to_row and (rel & bucket_items)
        }
        if not bucket_gt:
            continue
        b_uids = np.array(sorted(bucket_gt.keys()), dtype=np.int32)
        b_rows = np.array([uid_to_row[int(u)] for u in b_uids], dtype=np.int32)
        m = evaluate_topk_arrays(
            b_uids, top_item_ids[b_rows], bucket_gt, catalog_size=catalog_size, ks=[k]
        )
        item_rows.append({
            "Item_Popularity_Bucket": bucket_name,
            "Evaluated_Users": int(m["evaluated_users"]),
            f"Recall@{k}": m[f"Recall@{k}"],
            f"NDCG@{k}": m[f"NDCG@{k}"],
        })

    return pl.DataFrame(user_rows), pl.DataFrame(item_rows)


def _row_zscore_2d(scores: np.ndarray) -> np.ndarray:
    mean = scores.mean(axis=1, keepdims=True)
    std = scores.std(axis=1, keepdims=True)
    return ((scores - mean) / np.maximum(std, 1e-6)).astype(np.float32, copy=False)


def _fast_ndcg_at_k(scores_2d: np.ndarray, labels_2d: np.ndarray, k: int = 20) -> float:
    """Vectorized mean NDCG@k over [N_users, C] candidate score and binary label arrays."""
    k_eff = min(k, scores_2d.shape[1])
    top_idx = np.argpartition(-scores_2d, k_eff - 1, axis=1)[:, :k_eff]
    top_scores = np.take_along_axis(scores_2d, top_idx, axis=1)
    order = np.argsort(-top_scores, axis=1)
    sorted_idx = np.take_along_axis(top_idx, order, axis=1)
    hits = np.take_along_axis(labels_2d, sorted_idx, axis=1).astype(np.float64)

    discounts = 1.0 / np.log2(np.arange(2, k_eff + 2, dtype=np.float64))
    dcg = (hits * discounts[None, :]).sum(axis=1)

    num_pos = np.minimum(labels_2d.sum(axis=1), k_eff).astype(np.int32)
    cum_disc = np.concatenate([[0.0], np.cumsum(discounts)])
    idcg = cum_disc[num_pos]
    valid = idcg > 0
    if not np.any(valid):
        return 0.0
    return float((dcg[valid] / idcg[valid]).mean())


class GBDTRankerEnsemble:
    """
    Diverse 4-model Gradient Boosted Decision Tree ranking ensemble across 3 tree families:
      1. LightGBM LambdaRank (`LGBMRanker`, leaf-wise trees, `lambdarank`)
      2. LightGBM XE-NDCG (`LGBMRanker`, deeper leaf-wise trees, `rank_xendcg`)
      3. CatBoost (`CatBoostRanker`, symmetric oblivious trees, `QuerySoftMax`)
      4. XGBoost (`XGBRanker`, depth-wise histogram trees, `rank:ndcg`)
    Predictions are query-wise Z-score normalized and combined via validation-tuned
    convex simplex weights.
    """

    def __init__(
        self,
        n_estimators: int = 1500,
        learning_rate: float = 0.04,
        early_stopping_rounds: int = 75,
        seed: int = 42,
        use_gpu: Optional[bool] = None,
    ):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.seed = int(seed)
        self.use_gpu = torch.cuda.is_available() if use_gpu is None else bool(use_gpu)

        self.models: Dict[str, object] = {}
        self.weights: Dict[str, float] = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        train_group_size: int,
        X_val: np.ndarray,
        y_val: np.ndarray,
        val_group_size: int,
        val_user_ids: Optional[np.ndarray] = None,
        val_cand_items: Optional[np.ndarray] = None,
        val_ground_truth: Optional[Dict[int, Set[int]]] = None,
        catalog_size: int = 22657,
    ) -> Dict[str, float]:
        """Trains 4 diverse GBDT rankers and optimizes convex ensemble blend weights on Val."""
        import lightgbm as lgb
        import xgboost as xgb
        from catboost import CatBoostRanker, Pool

        n_train_groups = len(y_train) // train_group_size
        n_val_groups = len(y_val) // val_group_size
        train_groups = np.full(n_train_groups, train_group_size, dtype=np.int32)
        val_groups = np.full(n_val_groups, val_group_size, dtype=np.int32)
        train_qids = np.repeat(np.arange(n_train_groups, dtype=np.int32), train_group_size)
        val_qids = np.repeat(np.arange(n_val_groups, dtype=np.int32), val_group_size)

        val_preds_2d: Dict[str, np.ndarray] = {}
        val_metrics_summary: Dict[str, float] = {}

        # 1. LightGBM LambdaRank (leaf-wise trees)
        t0 = time.perf_counter()
        print("\n[GBDT 1/4] Training LightGBM LGBMRanker (lambdarank, num_leaves=63)...")
        lgb_lr = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=63,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_lr.fit(
            X_train,
            y_train,
            group=train_groups,
            eval_set=[(X_val, y_val)],
            eval_group=[val_groups],
            eval_at=[20],
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(100),
            ],
        )
        self.models["lgb_lambdarank"] = lgb_lr
        val_preds_2d["lgb_lambdarank"] = (
            lgb_lr.predict(X_val).reshape(n_val_groups, val_group_size).astype(np.float32)
        )
        print(f"  LightGBM LambdaRank finished in {time.perf_counter() - t0:.1f}s (best_iter={lgb_lr.best_iteration_})")

        # 2. LightGBM XE-NDCG (cross-entropy listwise NDCG, deeper leaves + feature subsampling)
        t0 = time.perf_counter()
        print("\n[GBDT 2/4] Training LightGBM LGBMRanker (rank_xendcg, num_leaves=95)...")
        lgb_xe = lgb.LGBMRanker(
            objective="rank_xendcg",
            metric="ndcg",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=95,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=8.0,
            random_state=self.seed + 17,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_xe.fit(
            X_train,
            y_train,
            group=train_groups,
            eval_set=[(X_val, y_val)],
            eval_group=[val_groups],
            eval_at=[20],
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(100),
            ],
        )
        self.models["lgb_xendcg"] = lgb_xe
        val_preds_2d["lgb_xendcg"] = (
            lgb_xe.predict(X_val).reshape(n_val_groups, val_group_size).astype(np.float32)
        )
        print(f"  LightGBM XE-NDCG finished in {time.perf_counter() - t0:.1f}s (best_iter={lgb_xe.best_iteration_})")

        # 3. CatBoost QuerySoftMax (symmetric oblivious trees, listwise softmax)
        t0 = time.perf_counter()
        cat_depth = 7 if self.use_gpu else 6
        print(f"\n[GBDT 3/4] Training CatBoostRanker (QuerySoftMax, depth={cat_depth}, {'GPU' if self.use_gpu else 'CPU'})...")
        train_pool = Pool(data=X_train, label=y_train.astype(np.float32), group_id=train_qids)
        val_pool = Pool(data=X_val, label=y_val.astype(np.float32), group_id=val_qids)
        cat_model = CatBoostRanker(
            loss_function="QuerySoftMax",
            eval_metric="NDCG:top=20",
            iterations=self.n_estimators,
            learning_rate=self.learning_rate * 1.25,
            depth=cat_depth,
            l2_leaf_reg=4.0,
            random_seed=self.seed,
            task_type="GPU" if self.use_gpu else "CPU",
            early_stopping_rounds=self.early_stopping_rounds,
            verbose=100,
        )
        cat_model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        self.models["catboost"] = cat_model
        val_preds_2d["catboost"] = (
            cat_model.predict(val_pool).reshape(n_val_groups, val_group_size).astype(np.float32)
        )
        print(f"  CatBoost finished in {time.perf_counter() - t0:.1f}s (best_iter={cat_model.get_best_iteration()})")

        # 4. XGBoost rank:ndcg (depth-wise histogram trees)
        t0 = time.perf_counter()
        print(f"\n[GBDT 4/4] Training XGBoost XGBRanker (rank:ndcg, max_depth=7, {'CUDA' if self.use_gpu else 'CPU'})...")
        xgb_model = xgb.XGBRanker(
            objective="rank:ndcg",
            eval_metric="ndcg@20",
            tree_method="hist",
            device="cuda" if self.use_gpu else "cpu",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=7,
            min_child_weight=60,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=self.seed,
            early_stopping_rounds=self.early_stopping_rounds,
            n_jobs=-1,
        )
        xgb_model.fit(
            X_train,
            y_train,
            qid=train_qids,
            eval_set=[(X_val, y_val)],
            eval_qid=[val_qids],
            verbose=100,
        )
        self.models["xgboost"] = xgb_model
        val_preds_2d["xgboost"] = (
            xgb_model.predict(X_val).reshape(n_val_groups, val_group_size).astype(np.float32)
        )
        best_it = getattr(xgb_model, "best_iteration", self.n_estimators)
        print(f"  XGBoost finished in {time.perf_counter() - t0:.1f}s (best_iter={best_it})")

        # 5. Optimize 4-model simplex blending weights on query-standardized Val predictions
        model_names = ["lgb_lambdarank", "lgb_xendcg", "catboost", "xgboost"]
        z_stack = np.stack([_row_zscore_2d(val_preds_2d[m]) for m in model_names], axis=0)  # [4, N, C]
        y_val_2d = y_val.reshape(n_val_groups, val_group_size)

        for name in model_names:
            score = _fast_ndcg_at_k(val_preds_2d[name], y_val_2d, k=20)
            val_metrics_summary[f"{name}_val_cand_ndcg20"] = score
            print(f"  [Val Cand NDCG@20] {name:<16}: {score:.4f}")

        # Coarse 0.10 simplex grid (286 points) + fine local coordinate search (step 0.025)
        best_w = np.full(4, 0.25, dtype=np.float32)
        best_score = _fast_ndcg_at_k(np.tensordot(best_w, z_stack, axes=(0, 0)), y_val_2d, k=20)
        steps = np.linspace(0.0, 1.0, 11)
        for w0 in steps:
            for w1 in steps:
                if w0 + w1 > 1.0 + 1e-9:
                    continue
                for w2 in steps:
                    w3 = 1.0 - w0 - w1 - w2
                    if w3 < -1e-9:
                        continue
                    w = np.array([w0, w1, w2, max(0.0, w3)], dtype=np.float32)
                    sc = _fast_ndcg_at_k(np.tensordot(w, z_stack, axes=(0, 0)), y_val_2d, k=20)
                    if sc > best_score:
                        best_score = sc
                        best_w = w

        # Fine local refinement around coarse winner
        rng = np.random.default_rng(self.seed)
        for _ in range(150):
            cand_w = np.clip(best_w + rng.normal(0.0, 0.03, size=4), 0.0, 1.0)
            s = cand_w.sum()
            if s <= 0:
                continue
            cand_w = (cand_w / s).astype(np.float32)
            sc = _fast_ndcg_at_k(np.tensordot(cand_w, z_stack, axes=(0, 0)), y_val_2d, k=20)
            if sc > best_score:
                best_score = sc
                best_w = cand_w

        self.weights = {name: float(w) for name, w in zip(model_names, best_w)}
        val_metrics_summary["ensemble_val_cand_ndcg20"] = best_score
        w_str = ", ".join(f"{k}={v:.3f}" for k, v in self.weights.items())
        print(f"\nOptimal Ensemble Weights -> {w_str} | Val Cand NDCG@20={best_score:.4f}")

        if val_user_ids is not None and val_cand_items is not None and val_ground_truth is not None:
            ens_scores = np.tensordot(best_w, z_stack, axes=(0, 0))
            order = np.argsort(-ens_scores, axis=1)
            ranked_items = np.take_along_axis(val_cand_items, order, axis=1)
            full_m = evaluate_topk_arrays(
                val_user_ids, ranked_items, val_ground_truth, catalog_size=catalog_size, ks=[10, 20, 50]
            )
            val_metrics_summary.update({f"val_full_{k}": v for k, v in full_m.items()})

        return val_metrics_summary

    def predict_2d(
        self, X: np.ndarray, n_users: int, cand_width: int
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Scores `[n_users * cand_width, F]` and returns `(blended_2d, per_model_2d)`."""
        per_model: Dict[str, np.ndarray] = {}
        blended = np.zeros((n_users, cand_width), dtype=np.float32)

        for name, model in self.models.items():
            raw = np.asarray(model.predict(X), dtype=np.float32).reshape(n_users, cand_width)
            per_model[name] = raw
            w = self.weights.get(name, 0.0)
            if w > 0.0:
                blended += w * _row_zscore_2d(raw)
        return blended, per_model

    def rerank_users_chunked(
        self,
        retriever: ClassicalRetrieverSuite,
        feature_builder: TabularFeatureBuilder,
        user_ids: np.ndarray,
        seen_items: Dict[int, Set[int]],
        cand_top_k: int = 150,
        out_top_k: int = 100,
        user_chunk_size: int = 15000,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        """
        Memory-safe end-to-end Stage-1 + Stage-2 chunked inference for all evaluation users.
        Returns:
            ensemble_topk: int32[N_users, out_top_k]
            per_model_topk: dict of int32[N_users, out_top_k] for 'stage1', 'lightgbm', 'catboost', 'xgboost'
            stage1_cands_topk: int32[N_users, cand_top_k] (for checking Stage-1 Recall@cand_top_k ceiling)
        """
        user_ids = np.asarray(user_ids, dtype=np.int32)
        n_users = len(user_ids)
        k_out = min(int(out_top_k), int(cand_top_k))

        ens_topk = np.empty((n_users, k_out), dtype=np.int32)
        per_model_topk: Dict[str, np.ndarray] = {
            "stage1": np.empty((n_users, k_out), dtype=np.int32),
            **{name: np.empty((n_users, k_out), dtype=np.int32) for name in self.models},
        }
        all_cands = np.empty((n_users, cand_top_k), dtype=np.int32)

        for start in range(0, n_users, user_chunk_size):
            end = min(start + user_chunk_size, n_users)
            bu = user_ids[start:end]
            b = end - start

            cands, s1_scores = retriever.generate_candidates(bu, seen_items=seen_items, top_k=cand_top_k)
            all_cands[start:end] = cands
            per_model_topk["stage1"][start:end] = cands[:, :k_out]

            X_chunk = feature_builder.build_features(bu, cands, s1_scores, batch_size=2048)
            blended_2d, per_m_2d = self.predict_2d(X_chunk, n_users=b, cand_width=cand_top_k)

            ens_order = np.argsort(-blended_2d, axis=1)[:, :k_out]
            ens_topk[start:end] = np.take_along_axis(cands, ens_order, axis=1)

            for name, p2d in per_m_2d.items():
                m_order = np.argsort(-p2d, axis=1)[:, :k_out]
                per_model_topk[name][start:end] = np.take_along_axis(cands, m_order, axis=1)

        return ens_topk, per_model_topk, all_cands

    def get_feature_importance_df(self) -> pl.DataFrame:
        """Returns a Polars DataFrame of normalized feature importances across all 3 tree families."""
        rows: Dict[str, np.ndarray] = {}
        for name, model in self.models.items():
            if name == "catboost":
                imp = np.asarray(
                    model.get_feature_importance(type="PredictionValuesChange"),
                    dtype=np.float64,
                )
            else:
                imp = np.asarray(model.feature_importances_, dtype=np.float64)
            total = imp.sum()
            rows[f"{name}_imp_pct"] = (100.0 * imp / total) if total > 0 else imp

        avg_imp = sum(rows.values()) / max(len(rows), 1)
        return pl.DataFrame({
            "feature": FEATURE_NAMES,
            **{k: v.tolist() for k, v in rows.items()},
            "mean_imp_pct": avg_imp.tolist(),
        }).sort("mean_imp_pct", descending=True)
