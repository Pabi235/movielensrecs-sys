"""ModelTrainer and controlled ablation utilities (Fixes B1, B5, B7, Phase 4)."""

import copy
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from recommender.config import set_seed
from recommender.data.datasets import MovieLensDataset
from recommender.data.sampling import (
    KnownPositiveLookup,
    NegativeSampler,
    build_known_positive_mask,
)
from recommender.evaluation.retrieval import evaluate_full_catalog
from recommender.losses.contrastive import InBatchRetrievalLoss, MultiPositiveInBatchLoss
from recommender.losses.mixed_negative import MixedNegativeRetrievalLoss
from recommender.losses.sampled_softmax import SampledSoftmaxLoss
from recommender.models.two_tower import build_model_from_config

try:
    import wandb
except ImportError:
    wandb = None


def _serialize_config_for_wandb(config: Dict) -> Dict:
    """Converts Path and non-JSON-primitive values in config to strings for W&B."""
    serialized = {}
    for k, v in config.items():
        if isinstance(v, Path):
            serialized[k] = str(v)
        elif isinstance(v, (int, float, str, bool, list, tuple)) or v is None:
            serialized[k] = v
        else:
            serialized[k] = str(v)
    return serialized


def log_metrics_to_wandb(
    config: Dict,
    metrics: Dict[str, float],
    run_name: Optional[str] = None,
    prefix: str = "",
    tables: Optional[Dict[str, pl.DataFrame]] = None,
) -> None:
    """
    Logs standalone evaluation metrics (e.g., PopularityBaseline or final test metrics)
    and optional Polars DataFrames as W&B Tables. No-op if W&B is disabled or unavailable.
    """
    if not config.get("wandb_enabled", False) or wandb is None:
        return
    if config.get("wandb_mode", "online") == "disabled":
        return

    owns_run = wandb.run is None
    if owns_run:
        wandb.init(
            project=config.get("wandb_project", "movielens-two-tower"),
            entity=config.get("wandb_entity"),
            group=config.get("wandb_group"),
            name=run_name or config.get("experiment_name"),
            tags=list(config.get("wandb_tags") or []),
            mode=config.get("wandb_mode", "online"),
            config=_serialize_config_for_wandb(config),
            reinit="finish_previous",
        )
    try:
        payload = {f"{prefix}{k}": v for k, v in metrics.items()}
        if tables:
            for t_name, df in tables.items():
                if df is not None and len(df) > 0:
                    payload[t_name] = wandb.Table(
                        columns=df.columns,
                        data=[list(row) for row in df.iter_rows()],
                    )
        wandb.log(payload)
        for k, v in metrics.items():
            wandb.run.summary[f"{prefix}{k}"] = v
    finally:
        if owns_run:
            wandb.finish()


class ModelTrainer:
    """
    Trainer implementing:
      - InBatchRetrievalLoss (with duplicate & known-positive masking) or SampledSoftmaxLoss
      - Sample-weighted epoch loss aggregation (Fixes B7)
      - Simultaneous reporting of Log-Q corrected and raw validation losses (Fixes B1)
      - Full-catalog validation ranking evaluation (Recall@K, Precision@K, NDCG@K, Coverage@K)
      - Cosine learning-rate scheduling, gradient clipping/norm logging, and early stopping
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        device: torch.device,
        train_user_positives: Dict[int, Set[int]],
        val_ground_truth: Dict[int, Set[int]],
        candidate_item_ids: torch.Tensor,
        negative_sampler: Optional[NegativeSampler] = None,
        known_positive_lookup: Optional[KnownPositiveLookup] = None,
        eval_seen_items: Optional[Dict[int, Set[int]]] = None,
        user_disliked_padded: Optional[torch.Tensor] = None,
        user_disliked_counts: Optional[torch.Tensor] = None,
        empirical_item_probs: Optional[torch.Tensor] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.train_user_positives = train_user_positives
        self.eval_seen_items = (
            eval_seen_items if eval_seen_items is not None else train_user_positives
        )
        self.val_ground_truth = val_ground_truth
        self.candidate_item_ids = candidate_item_ids
        self.negative_sampler = negative_sampler
        self.known_positive_lookup = (
            known_positive_lookup
            if known_positive_lookup is not None
            else KnownPositiveLookup(train_user_positives, device=device)
        )
        self.val_user_ids = torch.tensor(
            sorted(val_ground_truth.keys()), dtype=torch.long
        )

        # Tier 2 #2B: Optional per-user watched-but-disliked hard negatives
        self.num_hard_negatives = int(config.get("num_hard_negatives", 0))
        self.hard_neg_weight = float(config.get("hard_neg_weight", 1.0))
        if (
            user_disliked_padded is not None
            and user_disliked_counts is not None
            and self.num_hard_negatives > 0
            and self.hard_neg_weight > 0.0
        ):
            self.user_disliked_padded: Optional[torch.Tensor] = user_disliked_padded.to(
                device=device, dtype=torch.long
            )
            self.user_disliked_counts: Optional[torch.Tensor] = user_disliked_counts.to(
                device=device, dtype=torch.long
            )
        else:
            self.user_disliked_padded = None
            self.user_disliked_counts = None

        # Empirical item probabilities Q_batch(i) for Mixed Negative Sampling
        if empirical_item_probs is not None:
            emp = empirical_item_probs.detach().clone().to(device=device, dtype=torch.float32)
            self.empirical_item_probs: Optional[torch.Tensor] = emp / emp.sum().clamp_min(1e-12)
        else:
            self.empirical_item_probs = None

        # Tier 2 #7: Optional inverse-power user loss weights (1 / count^alpha)
        user_weight_alpha = float(config.get("user_weight_alpha", 0.0))
        if user_weight_alpha > 0.0:
            max_u = max(
                max(train_user_positives.keys(), default=0),
                max(val_ground_truth.keys(), default=0),
            )
            counts = torch.ones(max_u + 1, dtype=torch.float32)
            for u_idx, items in train_user_positives.items():
                counts[int(u_idx)] = float(max(len(items), 1))
            raw_w = counts.pow(-user_weight_alpha)
            mean_w = (raw_w * counts).sum() / counts.sum().clamp_min(1.0)
            self.user_loss_weights: Optional[torch.Tensor] = (raw_w / mean_w).to(device)
        else:
            self.user_loss_weights = None

        # Tier 2 #13 (revised): Optional separate AdamW param group with zero WD on embeddings & biases
        self.optimizer = self._build_optimizer(config)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(config.get("epochs", 10), 1), eta_min=1e-6
        )

        normalize_in_loss = config.get("model_type") != "matrix_factorization" or config.get(
            "normalize_embeddings", False
        )
        loss_type = config.get("loss_type", "in_batch_contrastive")

        if loss_type == "sampled_softmax":
            self.loss_fn: nn.Module = SampledSoftmaxLoss(
                temperature=config.get("temperature", 0.10),
                use_logq=config.get("use_logq", True),
                normalize_embeddings=normalize_in_loss,
            )
        elif loss_type == "mixed_negative_sampling":
            self.loss_fn = MixedNegativeRetrievalLoss(
                temperature=config.get("temperature", 0.10),
                use_logq=config.get("use_logq", True),
                mask_duplicates=config.get("mask_duplicates", True),
                mask_known_positives=config.get("mask_known_positives", True),
                normalize_embeddings=normalize_in_loss,
            )
            if self.empirical_item_probs is None:
                # Fallback: compute empirical Q_batch(i) directly from train_user_positives
                num_items = int(candidate_item_ids.max().item()) + 1
                item_counts = torch.zeros(num_items, dtype=torch.float32)
                for items in train_user_positives.values():
                    for mid in items:
                        if 0 <= mid < num_items:
                            item_counts[mid] += 1.0
                item_counts = item_counts.clamp_min(1.0)
                self.empirical_item_probs = (item_counts / item_counts.sum()).to(device)
        elif loss_type == "multi_positive":
            self.loss_fn = MultiPositiveInBatchLoss(
                temperature=config.get("temperature", 0.10),
                use_logq=config.get("use_logq", False),
                normalize_embeddings=normalize_in_loss,
            )
        else:
            self.loss_fn = InBatchRetrievalLoss(
                temperature=config.get("temperature", 0.10),
                use_logq=config.get("use_logq", True),
                mask_duplicates=config.get("mask_duplicates", True),
                mask_known_positives=config.get("mask_known_positives", True),
                normalize_embeddings=normalize_in_loss,
            )

        self.loss_type = loss_type
        self.history: List[Dict[str, float]] = []
        self.best_metric: float = -1.0
        self.best_state_dict: Optional[Dict] = None

    def _build_optimizer(self, config: Dict) -> torch.optim.Optimizer:
        lr = float(config.get("learning_rate", 0.001))
        weight_decay = float(config.get("weight_decay", 1e-5))
        use_separate = bool(config.get("separate_embedding_optimizer_group", False)) or (
            "embedding_weight_decay" in config
        )
        if not use_separate:
            return torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )

        emb_lr = float(config.get("embedding_lr", lr))
        emb_wd = float(config.get("embedding_weight_decay", 0.0))

        emb_param_ids: Set[int] = set()
        for mod in self.model.modules():
            if isinstance(mod, nn.Embedding):
                for p in mod.parameters(recurse=False):
                    emb_param_ids.add(id(p))

        emb_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        decay_params: List[nn.Parameter] = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in emb_param_ids or name == "item_bias":
                emb_params.append(param)
            elif param.ndim <= 1 or name.endswith(".bias"):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        param_groups = []
        if emb_params:
            param_groups.append({"params": emb_params, "lr": emb_lr, "weight_decay": emb_wd})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})
        if decay_params:
            param_groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay})

        return torch.optim.AdamW(param_groups)

    def _encode_pair(
        self,
        user_indices: torch.Tensor,
        movie_indices: torch.Tensor,
        history_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            history_positions is not None
            and getattr(self.model, "causal_history_items", None) is not None
        ):
            return self.model(user_indices, movie_indices, history_positions=history_positions)
        return self.model(user_indices, movie_indices)

    def _encode_movies(self, movie_indices: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "encode_movie"):
            return self.model.encode_movie(movie_indices)
        if hasattr(self.model, "movie_tower"):
            return self.model.movie_tower(movie_indices)
        return self.model.movie_embedding(movie_indices)

    def _get_item_biases(self, movie_indices: torch.Tensor) -> Optional[torch.Tensor]:
        if getattr(self.model, "use_item_bias", False) and hasattr(self.model, "get_item_bias"):
            return self.model.get_item_bias(movie_indices)
        return None

    def _sample_hard_negatives(
        self,
        user_indices: torch.Tensor,
        movie_indices: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Vectorized sampling of up to `num_hard_negatives` unique disliked items per user.
        Returns `(hard_neg_embeddings [B, K, D], hard_neg_mask [B, K], hard_neg_biases [B, K])`.
        """
        if (
            self.user_disliked_padded is None
            or self.user_disliked_counts is None
            or self.num_hard_negatives <= 0
            or self.hard_neg_weight <= 0.0
        ):
            return None, None, None

        batch_size = user_indices.size(0)
        k_hard = self.num_hard_negatives
        counts = self.user_disliked_counts[user_indices]  # [B]
        safe_counts = counts.clamp_min(1)

        # Cyclic random offset guarantees zero duplicate hard negatives per row
        offsets = (torch.rand((batch_size, 1), device=self.device) * safe_counts.unsqueeze(1)).long()
        k_arange = torch.arange(k_hard, device=self.device).unsqueeze(0)
        slots = (offsets + k_arange) % safe_counts.unsqueeze(1)
        hard_ids = self.user_disliked_padded[user_indices.unsqueeze(1), slots]  # [B, K]
        invalid = (k_arange >= counts.unsqueeze(1)) | (hard_ids < 0) | (
            hard_ids == movie_indices.unsqueeze(1)
        )

        if invalid.all():
            return None, None, None

        safe_ids = hard_ids.masked_fill(invalid, 0)
        unique_ids, inv_idx = torch.unique(safe_ids, return_inverse=True)
        unique_embeds = self._encode_movies(unique_ids)
        hard_embeds = unique_embeds[inv_idx]

        hard_biases = None
        unique_biases = self._get_item_biases(unique_ids)
        if unique_biases is not None:
            hard_biases = unique_biases[inv_idx]

        return hard_embeds, invalid, hard_biases

    def _step_batch(
        self, batch: Dict[str, torch.Tensor], is_training: bool = True
    ) -> Tuple[torch.Tensor, Dict[str, float], int]:
        user_indices = batch["userId"].to(self.device)
        movie_indices = batch["movieId"].to(self.device)
        movie_probs = batch["movie_prob"].to(self.device)
        hist_pos = batch.get("hist_pos")
        if hist_pos is not None and is_training:
            hist_pos = hist_pos.to(self.device)
        else:
            hist_pos = None
        batch_size = user_indices.size(0)

        sample_weights = (
            self.user_loss_weights[user_indices]
            if (is_training and self.user_loss_weights is not None)
            else None
        )

        if self.loss_type == "sampled_softmax":
            if self.negative_sampler is None:
                raise ValueError("negative_sampler is required when loss_type == 'sampled_softmax'")
            num_negs = self.config.get("num_explicit_negatives", 64)
            neg_ids, neg_probs = self.negative_sampler.sample(
                batch_size=batch_size,
                num_negatives=num_negs,
                device=self.device,
            )
            pos_probs = self.negative_sampler.get_item_probs(movie_indices)
            user_embeds, pos_embeds = self._encode_pair(user_indices, movie_indices, hist_pos)
            # Deduplicate sampled negative IDs before encoding (avoids redundant MLP work
            # when B*M >> catalog size, while preserving exact gradients via gather).
            unique_neg_ids, inv_idx = torch.unique(neg_ids, return_inverse=True)
            unique_neg_embeds = self._encode_movies(unique_neg_ids)

            pre_norm = bool(getattr(self.loss_fn, "normalize_embeddings", False))
            if pre_norm:
                user_embeds = nn.functional.normalize(user_embeds, dim=-1)
                pos_embeds = nn.functional.normalize(pos_embeds, dim=-1)
                unique_neg_embeds = nn.functional.normalize(unique_neg_embeds, dim=-1)
            neg_embeds = unique_neg_embeds[inv_idx]

            pos_biases = self._get_item_biases(movie_indices)
            unique_neg_biases = self._get_item_biases(unique_neg_ids)
            neg_biases = unique_neg_biases[inv_idx] if unique_neg_biases is not None else None

            loss, diagnostics = self.loss_fn(
                user_embeddings=user_embeds,
                pos_item_embeddings=pos_embeds,
                neg_item_embeddings=neg_embeds,
                pos_item_ids=movie_indices,
                neg_item_ids=neg_ids,
                pos_item_probs=pos_probs,
                neg_item_probs=neg_probs,
                user_ids=user_indices,
                user_positives=self.train_user_positives,
                known_positive_lookup=self.known_positive_lookup,
                pre_normalized=pre_norm,
                pos_item_biases=pos_biases,
                neg_item_biases=neg_biases,
                sample_weights=sample_weights,
            )
            return loss, diagnostics, batch_size

        if self.loss_type == "mixed_negative_sampling":
            if self.negative_sampler is None:
                raise ValueError(
                    "negative_sampler is required when loss_type == 'mixed_negative_sampling'"
                )
            num_exp = int(self.config.get("num_explicit_negatives", 1024))
            exp_neg_ids_2d, exp_neg_exp_probs_2d = self.negative_sampler.sample(
                batch_size=1, num_negatives=num_exp, device=self.device
            )
            exp_neg_ids = exp_neg_ids_2d.squeeze(0)
            exp_neg_exp_probs = exp_neg_exp_probs_2d.squeeze(0)
            batch_exp_probs = self.negative_sampler.get_item_probs(movie_indices)
            batch_emp_probs = self.empirical_item_probs[movie_indices]
            exp_neg_emp_probs = self.empirical_item_probs[exp_neg_ids]

            known_pos_mask = None
            exp_known_pos_mask = None
            if self.config.get("mask_known_positives", True):
                known_pos_mask = build_known_positive_mask(
                    user_indices,
                    movie_indices,
                    self.train_user_positives,
                    self.device,
                    lookup=self.known_positive_lookup,
                )
                exp_known_pos_mask = build_known_positive_mask(
                    user_indices,
                    exp_neg_ids,
                    self.train_user_positives,
                    self.device,
                    lookup=self.known_positive_lookup,
                )

            user_embeds, movie_embeds = self._encode_pair(user_indices, movie_indices, hist_pos)
            exp_neg_embeds = self._encode_movies(exp_neg_ids)

            batch_biases = self._get_item_biases(movie_indices)
            exp_biases = self._get_item_biases(exp_neg_ids)

            hard_embeds, hard_mask, hard_biases = (
                self._sample_hard_negatives(user_indices, movie_indices)
                if is_training
                else (None, None, None)
            )

            loss, diagnostics = self.loss_fn(
                user_embeddings=user_embeds,
                batch_item_embeddings=movie_embeds,
                batch_item_ids=movie_indices,
                exp_neg_embeddings=exp_neg_embeds,
                exp_neg_ids=exp_neg_ids,
                batch_item_emp_probs=batch_emp_probs,
                batch_item_exp_probs=batch_exp_probs,
                exp_neg_emp_probs=exp_neg_emp_probs,
                exp_neg_exp_probs=exp_neg_exp_probs,
                known_positive_mask=known_pos_mask,
                exp_known_positive_mask=exp_known_pos_mask,
                batch_item_biases=batch_biases,
                exp_neg_biases=exp_biases,
                sample_weights=sample_weights,
                hard_neg_embeddings=hard_embeds,
                hard_neg_mask=hard_mask,
                hard_neg_biases=hard_biases,
                hard_neg_weight=self.hard_neg_weight,
            )
            return loss, diagnostics, batch_size

        known_pos_mask = None
        if self.config.get("mask_known_positives", True):
            known_pos_mask = build_known_positive_mask(
                user_indices,
                movie_indices,
                self.train_user_positives,
                self.device,
                lookup=self.known_positive_lookup,
            )

        user_embeds, movie_embeds = self._encode_pair(user_indices, movie_indices, hist_pos)
        if self.loss_type == "multi_positive":
            loss, diagnostics = self.loss_fn(
                user_embeddings=user_embeds,
                item_embeddings=movie_embeds,
                item_ids=movie_indices,
                item_probs=movie_probs,
                known_positive_mask=known_pos_mask,
            )
            return loss, diagnostics, batch_size

        item_biases = self._get_item_biases(movie_indices)
        hard_embeds, hard_mask, hard_biases = (
            self._sample_hard_negatives(user_indices, movie_indices)
            if is_training
            else (None, None, None)
        )
        loss, diagnostics = self.loss_fn(
            user_embeddings=user_embeds,
            item_embeddings=movie_embeds,
            item_ids=movie_indices,
            item_probs=movie_probs,
            known_positive_mask=known_pos_mask,
            item_biases=item_biases,
            sample_weights=sample_weights,
            hard_neg_embeddings=hard_embeds,
            hard_neg_mask=hard_mask,
            hard_neg_biases=hard_biases,
            hard_neg_weight=self.hard_neg_weight,
        )
        return loss, diagnostics, batch_size

    def _iter_batches(self, loader: DataLoader, shuffle: bool):
        """
        Fast vectorized batch iterator for MovieLensDataset (avoids millions of per-row
        Python __getitem__ calls), falling back to standard DataLoader iteration otherwise.
        Honors `config['batch_size']` overrides over the shared DataLoader batch size.
        """
        dataset = loader.dataset
        batch_size = int(self.config.get("batch_size") or loader.batch_size or 1024)
        if isinstance(dataset, MovieLensDataset):
            n = len(dataset)
            indices = torch.randperm(n) if shuffle else torch.arange(n, dtype=torch.long)
            total_batches = (n + batch_size - 1) // batch_size

            def _gen():
                for start in range(0, n, batch_size):
                    yield dataset.get_batch(indices[start : start + batch_size])

            return _gen(), total_batches

        return loader, len(loader)

    def _train_epoch(self) -> Dict[str, float]:
        self.model.train()
        total_samples = 0
        weighted_corrected_loss = 0.0
        weighted_raw_loss = 0.0
        weighted_masked_ratio = 0.0
        total_grad_norm = 0.0
        num_steps = 0

        batch_iter, total_batches = self._iter_batches(self.train_loader, shuffle=True)
        pbar = tqdm(
            batch_iter,
            total=total_batches,
            desc=f"Epoch {self.epoch + 1}/{self.config['epochs']} [Train]",
        )
        skipped_non_finite = 0
        for batch in pbar:
            loss, diag, b_size = self._step_batch(batch)
            if not torch.isfinite(loss):
                skipped_non_finite += 1
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.get("max_grad_norm", 5.0)
            )
            if not torch.isfinite(grad_norm):
                skipped_non_finite += 1
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.optimizer.step()

            total_samples += b_size
            weighted_corrected_loss += diag["corrected_loss"] * b_size
            weighted_raw_loss += diag["raw_loss"] * b_size
            weighted_masked_ratio += diag["masked_negatives_ratio"] * b_size
            total_grad_norm += float(grad_norm.item())
            num_steps += 1

            if num_steps % 50 == 0 or num_steps == total_batches:
                pbar.set_postfix({
                    "loss": f"{diag['loss']:.4f}",
                    "raw": f"{diag['raw_loss']:.4f}",
                })

        if skipped_non_finite > 0:
            print(
                f"  Warning: skipped {skipped_non_finite} batch(es) with non-finite loss/grad "
                f"in Epoch {self.epoch + 1}."
            )

        return {
            "train_loss": weighted_corrected_loss / max(total_samples, 1),
            "train_raw_loss": weighted_raw_loss / max(total_samples, 1),
            "train_masked_ratio": weighted_masked_ratio / max(total_samples, 1),
            "avg_grad_norm": total_grad_norm / max(num_steps, 1),
        }

    @torch.inference_mode()
    def _evaluate_validation_loss(self) -> Dict[str, float]:
        if self.val_loader is None or len(self.val_loader.dataset) == 0:
            return {"val_loss": float("nan"), "val_raw_loss": float("nan")}
        self.model.eval()
        total_samples = 0
        weighted_corrected_loss = 0.0
        weighted_raw_loss = 0.0

        batch_iter, _ = self._iter_batches(self.val_loader, shuffle=False)
        for batch in batch_iter:
            _, diag, b_size = self._step_batch(batch, is_training=False)
            total_samples += b_size
            weighted_corrected_loss += diag["corrected_loss"] * b_size
            weighted_raw_loss += diag["raw_loss"] * b_size

        return {
            "val_loss": weighted_corrected_loss / max(total_samples, 1),
            "val_raw_loss": weighted_raw_loss / max(total_samples, 1),
        }

    def _start_wandb_if_enabled(self) -> Tuple[bool, bool]:
        """Returns (use_wandb, owns_run)."""
        enabled = bool(self.config.get("wandb_enabled", False))
        mode = self.config.get("wandb_mode", "online")
        if not enabled or mode == "disabled":
            return False, False
        if wandb is None:
            print("Warning: wandb_enabled=True, but `wandb` is not installed. Skipping W&B logging.")
            return False, False

        owns_run = wandb.run is None
        if owns_run:
            tags = list(self.config.get("wandb_tags") or [])
            model_type = self.config.get("model_type")
            if model_type and model_type not in tags:
                tags.append(model_type)
            wandb.init(
                project=self.config.get("wandb_project", "movielens-two-tower"),
                entity=self.config.get("wandb_entity"),
                group=self.config.get("wandb_group"),
                name=self.config.get("experiment_name"),
                tags=tags,
                mode=mode,
                config=_serialize_config_for_wandb(self.config),
                reinit="finish_previous",
            )
        return True, owns_run

    def train(self) -> List[Dict[str, float]]:
        primary_metric = self.config.get("primary_metric", "NDCG@20")
        patience = self.config.get("early_stopping_patience", 5)
        eval_ks = self.config.get("eval_ks", [1, 5, 10, 20, 50, 100])
        epochs_without_improvement = 0

        artifacts_dir = Path(self.config.get("artifacts_dir", "./artifacts"))
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        best_ckpt_path = artifacts_dir / "best_model.pt"

        use_wandb, owns_wandb_run = self._start_wandb_if_enabled()

        try:
            for epoch in range(self.config.get("epochs", 10)):
                self.epoch = epoch
                train_stats = self._train_epoch()
                val_loss_stats = self._evaluate_validation_loss()
                self.scheduler.step()

                epoch_record = {
                    "epoch": epoch + 1,
                    **train_stats,
                    **val_loss_stats,
                    "lr": self.optimizer.param_groups[0]["lr"],
                }

                if (
                    len(self.val_user_ids) > 0
                    and (epoch + 1) % self.config.get("eval_every_n_epochs", 1) == 0
                ):
                    catalog_metrics = evaluate_full_catalog(
                        model=self.model,
                        user_ids=self.val_user_ids,
                        candidate_item_ids=self.candidate_item_ids,
                        ground_truth=self.val_ground_truth,
                        seen_items=self.eval_seen_items,
                        ks=eval_ks,
                        batch_size=self.config.get("eval_user_batch_size", 512),
                        device=str(self.device),
                    )
                    epoch_record.update(catalog_metrics)

                    current_score = catalog_metrics.get(primary_metric, 0.0)
                    if current_score > self.best_metric:
                        self.best_metric = current_score
                        self.best_state_dict = copy.deepcopy(self.model.state_dict())
                        epochs_without_improvement = 0
                        torch.save(self.best_state_dict, best_ckpt_path)
                    else:
                        epochs_without_improvement += 1

                self.history.append(epoch_record)

                if use_wandb:
                    wandb.log(epoch_record, step=epoch + 1)

                print(f"\nEpoch {epoch + 1}/{self.config['epochs']} Summary:")
                print(
                    f"  Objective Loss (LogQ={self.config.get('use_logq', True)}) -> "
                    f"Train: {epoch_record['train_loss']:.4f} | Val: {epoch_record['val_loss']:.4f}"
                )
                print(
                    f"  Uncorrected Loss (Raw)         -> "
                    f"Train: {epoch_record['train_raw_loss']:.4f} | Val: {epoch_record['val_raw_loss']:.4f} "
                    f"| Masked Negs: {epoch_record['train_masked_ratio']*100:.2f}% | GradNorm: {epoch_record['avg_grad_norm']:.3f}"
                )
                for k in eval_ks:
                    if f"Recall@{k}" in epoch_record:
                        print(
                            f"  Full-Catalog @{k:<3} -> Recall: {epoch_record[f'Recall@{k}']:.4f}, "
                            f"Precision: {epoch_record[f'Precision@{k}']:.4f}, "
                            f"NDCG: {epoch_record[f'NDCG@{k}']:.4f}, "
                            f"Coverage: {epoch_record[f'Coverage@{k}']:.4f}"
                        )
                print("-" * 76)

                if epochs_without_improvement >= patience:
                    print(
                        f"Early stopping triggered after {epoch + 1} epochs "
                        f"(best {primary_metric}: {self.best_metric:.4f})."
                    )
                    break

            if self.best_state_dict is not None:
                self.model.load_state_dict(self.best_state_dict)
                print(f"Restored best model checkpoint ({primary_metric} = {self.best_metric:.4f}).")
            else:
                torch.save(self.model.state_dict(), best_ckpt_path)

            if use_wandb:
                wandb.run.summary[f"best_{primary_metric}"] = self.best_metric
                if self.config.get("wandb_log_model", False) and best_ckpt_path.exists():
                    artifact_name = f"{self.config.get('experiment_name', 'model')}-best"
                    artifact = wandb.Artifact(name=artifact_name, type="model")
                    artifact.add_file(str(best_ckpt_path))
                    wandb.log_artifact(artifact)
        finally:
            if use_wandb and owns_wandb_run:
                wandb.finish()

        return self.history


_UNSUPPORTED_STATIC_OVERRIDE_KEYS = frozenset({
    "max_history_len",
    "smoothing_alpha",
    "sampling_smoothing_alpha",
})


def run_ablation_experiments(
    base_config: Dict,
    ablation_configs: Dict[str, Dict],
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_users: int,
    num_movies: int,
    device: torch.device,
    train_user_positives: Dict[int, Set[int]],
    val_ground_truth: Dict[int, Set[int]],
    candidate_item_ids: torch.Tensor,
    movie_genre_features: Optional[torch.Tensor] = None,
    movie_year_features: Optional[torch.Tensor] = None,
    user_history_padded: Optional[torch.Tensor] = None,
    negative_sampler: Optional[NegativeSampler] = None,
    epochs_per_run: int = 5,
    causal_history_items: Optional[torch.Tensor] = None,
    causal_user_offsets: Optional[torch.Tensor] = None,
    eval_seen_items: Optional[Dict[int, Set[int]]] = None,
    user_disliked_padded: Optional[torch.Tensor] = None,
    user_disliked_counts: Optional[torch.Tensor] = None,
    empirical_item_probs: Optional[torch.Tensor] = None,
) -> pl.DataFrame:
    """
    Runs controlled ablations / sweeps (Review Section C2, E & Tier 1 #1 fix)
    using identical seeds, splits, and full-catalog evaluation metrics.
    Honors `batch_size` and sampler overrides per run, and raises ValueError
    on override keys that would otherwise be silently ignored.
    """
    rows = []
    base_artifacts = Path(base_config.get("artifacts_dir", "./artifacts"))
    default_group = base_config.get("wandb_group") or base_config.get("experiment_name") or "ablations"
    shared_lookup = KnownPositiveLookup(train_user_positives, device=device)
    seen_for_eval = eval_seen_items if eval_seen_items is not None else train_user_positives

    for exp_name, overrides in ablation_configs.items():
        # Guard against silent no-op overrides (Tier 1 #1)
        bad_keys = sorted(set(overrides.keys()) & _UNSUPPORTED_STATIC_OVERRIDE_KEYS)
        if bad_keys:
            raise ValueError(
                f"Ablation '{exp_name}' overrides {bad_keys}, which require rebuilding "
                f"datasets/history outside run_ablation_experiments and would otherwise be silently ignored."
            )

        print(f"\n{'=' * 70}\nRunning Ablation: {exp_name}\n{'=' * 70}")
        exp_cfg = {
            **base_config,
            "experiment_name": exp_name,
            "wandb_group": default_group,
            "artifacts_dir": base_artifacts / exp_name,
            "epochs": epochs_per_run,
            **overrides,
        }

        # Rebuild per-run NegativeSampler whenever sampler overrides are specified
        sampler_override_keys = {"sampler_strategy", "sampler_smoothing_alpha", "uniform_mix_ratio"}
        if set(overrides.keys()) & sampler_override_keys:
            s_strategy = exp_cfg.get("sampler_strategy", "uniform")
            s_alpha = float(exp_cfg.get("sampler_smoothing_alpha", 0.75))
            s_mix = float(exp_cfg.get("uniform_mix_ratio", 0.25))
            if s_strategy != "uniform" and empirical_item_probs is None:
                raise ValueError(
                    f"Ablation '{exp_name}' overrides sampler_strategy='{s_strategy}', "
                    f"which requires passing `empirical_item_probs` to run_ablation_experiments."
                )
            run_sampler: Optional[NegativeSampler] = NegativeSampler(
                num_items=num_movies,
                empirical_probs=empirical_item_probs,
                strategy=s_strategy,
                smoothing_alpha=s_alpha,
                uniform_mix_ratio=s_mix,
            )
            exp_cfg["strategy"] = s_strategy
        else:
            run_sampler = negative_sampler

        set_seed(exp_cfg.get("seed", 42))

        exp_model = build_model_from_config(
            config=exp_cfg,
            num_users=num_users,
            num_movies=num_movies,
            device=device,
            movie_genre_features=movie_genre_features,
            movie_year_features=movie_year_features,
            user_history_padded=user_history_padded,
            causal_history_items=causal_history_items,
            causal_user_offsets=causal_user_offsets,
        )
        exp_trainer = ModelTrainer(
            model=exp_model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=exp_cfg,
            device=device,
            train_user_positives=train_user_positives,
            val_ground_truth=val_ground_truth,
            candidate_item_ids=candidate_item_ids,
            negative_sampler=run_sampler,
            known_positive_lookup=shared_lookup,
            eval_seen_items=seen_for_eval,
            user_disliked_padded=user_disliked_padded,
            user_disliked_counts=user_disliked_counts,
            empirical_item_probs=empirical_item_probs,
        )
        history = exp_trainer.train()

        # Identify best epoch for downstream train+val retraining
        primary_metric = exp_cfg.get("primary_metric", "NDCG@20")
        best_epoch = len(history)
        best_score = -1.0
        for rec in history:
            if primary_metric in rec and rec[primary_metric] > best_score:
                best_score = rec[primary_metric]
                best_epoch = int(rec["epoch"])

        val_metrics = evaluate_full_catalog(
            model=exp_model,
            user_ids=exp_trainer.val_user_ids,
            candidate_item_ids=candidate_item_ids,
            ground_truth=val_ground_truth,
            seen_items=seen_for_eval,
            ks=[10, 20, 50],
            batch_size=exp_cfg.get("eval_user_batch_size", 512),
            device=str(device),
        )
        rows.append({
            "experiment": exp_name,
            "model_type": exp_cfg.get("model_type", "mlp_two_tower"),
            "loss_type": exp_cfg.get("loss_type", "in_batch_contrastive"),
            "mask_duplicates": exp_cfg.get("mask_duplicates", True),
            "mask_known_positives": exp_cfg.get("mask_known_positives", True),
            "use_logq": exp_cfg.get("use_logq", True),
            "batch_size": int(exp_cfg.get("batch_size", train_loader.batch_size or 1024)),
            "best_epoch": best_epoch,
            "Val_Recall@10": val_metrics["Recall@10"],
            "Val_Recall@20": val_metrics["Recall@20"],
            "Val_NDCG@20": val_metrics["NDCG@20"],
            "Val_Coverage@20": val_metrics["Coverage@20"],
        })

    return pl.DataFrame(rows)
