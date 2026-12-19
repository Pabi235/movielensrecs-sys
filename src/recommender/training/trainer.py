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
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.train_user_positives = train_user_positives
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

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.get("learning_rate", 0.001),
            weight_decay=config.get("weight_decay", 1e-5),
        )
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

    def _step_batch(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float], int]:
        user_indices = batch["userId"].to(self.device)
        movie_indices = batch["movieId"].to(self.device)
        movie_probs = batch["movie_prob"].to(self.device)
        batch_size = user_indices.size(0)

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
            user_embeds, pos_embeds = self.model(user_indices, movie_indices)
            # Deduplicate sampled negative IDs before encoding (avoids redundant MLP work
            # when B*M >> catalog size, while preserving exact gradients via gather).
            unique_neg_ids, inv_idx = torch.unique(neg_ids, return_inverse=True)
            if hasattr(self.model, "encode_movie"):
                unique_neg_embeds = self.model.encode_movie(unique_neg_ids)
            elif hasattr(self.model, "movie_tower"):
                unique_neg_embeds = self.model.movie_tower(unique_neg_ids)
            else:
                unique_neg_embeds = self.model.movie_embedding(unique_neg_ids)

            pre_norm = bool(getattr(self.loss_fn, "normalize_embeddings", False))
            if pre_norm:
                user_embeds = nn.functional.normalize(user_embeds, dim=-1)
                pos_embeds = nn.functional.normalize(pos_embeds, dim=-1)
                unique_neg_embeds = nn.functional.normalize(unique_neg_embeds, dim=-1)
            neg_embeds = unique_neg_embeds[inv_idx]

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

        user_embeds, movie_embeds = self.model(user_indices, movie_indices)
        loss, diagnostics = self.loss_fn(
            user_embeddings=user_embeds,
            item_embeddings=movie_embeds,
            item_ids=movie_indices,
            item_probs=movie_probs,
            known_positive_mask=known_pos_mask,
        )
        return loss, diagnostics, batch_size

    def _iter_batches(self, loader: DataLoader, shuffle: bool):
        """
        Fast vectorized batch iterator for MovieLensDataset (avoids millions of per-row
        Python __getitem__ calls), falling back to standard DataLoader iteration otherwise.
        """
        dataset = loader.dataset
        batch_size = loader.batch_size or self.config.get("batch_size", 1024)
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
        self.model.eval()
        total_samples = 0
        weighted_corrected_loss = 0.0
        weighted_raw_loss = 0.0

        batch_iter, _ = self._iter_batches(self.val_loader, shuffle=False)
        for batch in batch_iter:
            _, diag, b_size = self._step_batch(batch)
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

                if (epoch + 1) % self.config.get("eval_every_n_epochs", 1) == 0:
                    catalog_metrics = evaluate_full_catalog(
                        model=self.model,
                        user_ids=self.val_user_ids,
                        candidate_item_ids=self.candidate_item_ids,
                        ground_truth=self.val_ground_truth,
                        seen_items=self.train_user_positives,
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
) -> pl.DataFrame:
    """
    Runs controlled single-variable ablations (Review Section C2 & Section E)
    using identical seeds, splits, and full-catalog evaluation metrics.
    """
    rows = []
    base_artifacts = Path(base_config.get("artifacts_dir", "./artifacts"))
    default_group = base_config.get("wandb_group") or base_config.get("experiment_name") or "ablations"
    shared_lookup = KnownPositiveLookup(train_user_positives, device=device)
    for exp_name, overrides in ablation_configs.items():
        print(f"\n{'=' * 70}\nRunning Ablation: {exp_name}\n{'=' * 70}")
        exp_cfg = {
            **base_config,
            "experiment_name": exp_name,
            "wandb_group": default_group,
            "artifacts_dir": base_artifacts / exp_name,
            "epochs": epochs_per_run,
            **overrides,
        }
        set_seed(exp_cfg.get("seed", 42))

        exp_model = build_model_from_config(
            config=exp_cfg,
            num_users=num_users,
            num_movies=num_movies,
            device=device,
            movie_genre_features=movie_genre_features,
            movie_year_features=movie_year_features,
            user_history_padded=user_history_padded,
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
            negative_sampler=negative_sampler,
            known_positive_lookup=shared_lookup,
        )
        exp_trainer.train()

        val_metrics = evaluate_full_catalog(
            model=exp_model,
            user_ids=exp_trainer.val_user_ids,
            candidate_item_ids=candidate_item_ids,
            ground_truth=val_ground_truth,
            seen_items=train_user_positives,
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
            "Val_Recall@10": val_metrics["Recall@10"],
            "Val_Recall@20": val_metrics["Recall@20"],
            "Val_NDCG@20": val_metrics["NDCG@20"],
            "Val_Coverage@20": val_metrics["Coverage@20"],
        })

    return pl.DataFrame(rows)
