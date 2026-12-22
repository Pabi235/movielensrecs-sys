"""Decoupled-AdamW + Linear-Warmup Cosine trainer for Stage-2 CrossAttentionReranker."""

import copy
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import torch
import torch.nn as nn

from recommender.reranking.candidate_cache import Stage1CandidateCache
from recommender.reranking.cross_attention_model import CrossAttentionReranker
from recommender.reranking.evaluator import evaluate_two_stage_reranker
from recommender.reranking.losses import HybridListwiseRankingLoss
from recommender.reranking.sequence_store import CSRBehavioralTimeline, PrecomputedSequenceBank
from recommender.reranking.slate_dataset import StratifiedSlateDataset


def build_decoupled_reranker_optimizer(
    model: CrossAttentionReranker,
    lr: float = 5e-4,
    emb_lr: float = 2e-4,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    """
    Creates a 3-group AdamW optimizer:
      1. Warm-started `item_spine.movie_embedding`: gentle `emb_lr`, `weight_decay = 0.0`
         (prevents dense AdamW weight decay from shrinking unvisited item rows!)
      2. Other embeddings (`rating`, `lag`), `LayerNorm`, 1D biases, `stage1_gamma`:
         `lr`, `weight_decay = 0.0`
      3. 2D attention & MLP projection matrices: `lr`, `weight_decay = weight_decay`
    """
    movie_emb_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    decay_params: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "item_spine.movie_embedding" in name:
            movie_emb_params.append(param)
        elif (
            param.ndim < 2
            or "embedding" in name
            or "ln" in name.lower()
            or "norm" in name.lower()
            or name.endswith(".bias")
            or "gamma" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = []
    if movie_emb_params:
        groups.append({"params": movie_emb_params, "lr": float(emb_lr), "weight_decay": 0.0})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": float(lr), "weight_decay": 0.0})
    if decay_params:
        groups.append(
            {"params": decay_params, "lr": float(lr), "weight_decay": float(weight_decay)}
        )
    return torch.optim.AdamW(groups)


class CrossAttentionTrainer:
    """
    Trains `CrossAttentionReranker` with step-wise linear warmup + cosine annealing,
    CUDA mixed precision (BF16/FP16) or MPS/CPU FP32, and full-shortlist `NDCG@20`
    validation early stopping.
    """

    def __init__(
        self,
        model: CrossAttentionReranker,
        train_dataset: StratifiedSlateDataset,
        config: Dict[str, Any],
        device: torch.device,
        val_cache: Optional[Stage1CandidateCache] = None,
        val_user_ids: Optional[np.ndarray] = None,
        val_ground_truth: Optional[Dict[int, Set[int]]] = None,
        val_seq_bank: Optional[PrecomputedSequenceBank] = None,
        val_timeline: Optional[CSRBehavioralTimeline] = None,
        val_cutoff_timestamps: Optional[np.ndarray] = None,
        catalog_size: Optional[int] = None,
        run_name: Optional[str] = None,
    ) -> None:
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.config = config
        self.device = device
        self.val_cache = val_cache
        self.val_user_ids = val_user_ids
        self.val_ground_truth = val_ground_truth
        self.val_seq_bank = val_seq_bank
        self.val_timeline = val_timeline
        self.val_cutoff_timestamps = val_cutoff_timestamps
        self.catalog_size = int(catalog_size or model.num_movies)
        self.run_name = run_name or str(config.get("experiment_name", "Exp8_CrossAttn"))

        self.batch_size = int(config.get("rerank_batch_size", 512))
        self.epochs = int(config.get("rerank_epochs", 8))
        self.patience = int(config.get("rerank_patience", 3))
        self.max_grad_norm = float(config.get("rerank_max_grad_norm", 1.0))
        self.eval_batch_size = int(config.get("rerank_eval_batch_size", 512))
        self.primary_metric = str(config.get("primary_metric", "NDCG@20"))

        lr = float(config.get("rerank_lr", 5e-4))
        emb_lr = float(
            config.get("rerank_emb_lr", 2e-4)
            if config.get("rerank_warm_start_stage1", True)
            else lr
        )
        wd = float(config.get("rerank_weight_decay", 1e-2))

        self.criterion = HybridListwiseRankingLoss(
            pairwise_weight=float(config.get("rerank_pairwise_weight", 0.25)),
            margin=float(config.get("rerank_margin", 0.50)),
        )
        self.optimizer = build_decoupled_reranker_optimizer(
            self.model, lr=lr, emb_lr=emb_lr, weight_decay=wd
        )

        steps_per_epoch = max(1, (len(self.train_dataset) + self.batch_size - 1) // self.batch_size)
        total_steps = max(2, steps_per_epoch * self.epochs)
        warmup_ratio = float(config.get("rerank_warmup_ratio", 0.05))
        warmup_steps = max(1, min(total_steps - 1, int(round(total_steps * warmup_ratio))))

        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            self.optimizer, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-6
        )
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_steps],
        )

        self.use_cuda_amp = self.device.type == "cuda"
        self.use_bf16 = self.use_cuda_amp and torch.cuda.is_bf16_supported()
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_cuda_amp and not self.use_bf16))

        self.best_score = float("-inf")
        self.best_epoch = 1
        self.best_state_dict: Optional[Dict[str, torch.Tensor]] = None

    def _init_wandb(self) -> Any:
        if not self.config.get("wandb_enabled", False):
            return None
        mode = str(self.config.get("wandb_mode", "online"))
        if mode == "disabled":
            return None
        try:
            import wandb

            return wandb.init(
                project=self.config.get("wandb_project", "movielens-two-tower"),
                entity=self.config.get("wandb_entity"),
                group=self.config.get("wandb_group", "exp8_cross_attention_reranker"),
                name=self.run_name,
                tags=self.config.get("wandb_tags", ["exp8", "cross-attention"]),
                config={k: str(v) if isinstance(v, Path) else v for k, v in self.config.items()},
                mode=mode,
                reinit=True,
            )
        except Exception as exc:
            print(f"W&B init skipped ({exc}); continuing training locally.")
            return None

    def train_one_epoch(self, rng: np.random.Generator, log_every: int = 200) -> Dict[str, float]:
        self.model.train()
        n_queries = len(self.train_dataset)
        if n_queries == 0:
            return {"train_loss": 0.0, "grad_norm": 0.0, "steps": 0.0}

        perm = rng.permutation(n_queries)
        total_loss = 0.0
        total_samples = 0
        total_grad_norm = 0.0
        num_steps = 0
        skipped = 0

        total_batches = (n_queries + self.batch_size - 1) // self.batch_size
        t0 = time.perf_counter()

        for step_idx, start in enumerate(range(0, n_queries, self.batch_size), start=1):
            end = min(start + self.batch_size, n_queries)
            batch_q_idx = perm[start:end]
            batch = self.train_dataset.get_batch(batch_q_idx)
            bsz = end - start

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_cuda_amp
            ):
                logits = self.model(
                    hist_items=batch["hist_items"].to(self.device),
                    hist_ratings=batch["hist_ratings"].to(self.device),
                    hist_lags=batch["hist_lags"].to(self.device),
                    hist_log_dt=batch["hist_log_dt"].to(self.device),
                    hist_valid_mask=batch["hist_valid_mask"].to(self.device),
                    cand_items=batch["cand_items"].to(self.device),
                    cand_s1_cos=batch["cand_s1_cos"].to(self.device),
                    cand_s1_rank_feat=batch["cand_s1_rank_feat"].to(self.device),
                )
                loss = self.criterion(logits.float())

            if not torch.isfinite(loss):
                skipped += 1
                self.optimizer.zero_grad(set_to_none=True)
                continue

            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                if not torch.isfinite(grad_norm):
                    skipped += 1
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                    continue
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.max_grad_norm
                )
                if not torch.isfinite(grad_norm):
                    skipped += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    continue
                self.optimizer.step()

            self.scheduler.step()

            loss_val = float(loss.item())
            total_loss += loss_val * bsz
            total_samples += bsz
            total_grad_norm += float(grad_norm.item())
            num_steps += 1

            if log_every > 0 and (step_idx % log_every == 0 or step_idx == total_batches):
                elapsed = time.perf_counter() - t0
                it_s = step_idx / max(elapsed, 1e-6)
                print(
                    f"    Step {step_idx:4d}/{total_batches} | "
                    f"loss={total_loss / max(total_samples, 1):.4f} | "
                    f"gamma={float(self.model.stage1_gamma.item()):.3f} | "
                    f"{it_s:.1f} it/s"
                )

        return {
            "train_loss": total_loss / max(total_samples, 1),
            "grad_norm": total_grad_norm / max(num_steps, 1),
            "skipped_batches": float(skipped),
            "stage1_gamma": float(self.model.stage1_gamma.item()),
            "lr": float(self.optimizer.param_groups[-1]["lr"]),
        }

    def train(self, log_every: int = 250) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
        """Runs full training loop with validation early stopping & best-weight restoration."""
        run = self._init_wandb()
        rng = np.random.default_rng(int(self.config.get("seed", 42)))
        history: List[Dict[str, float]] = []
        epochs_no_improve = 0
        best_val_metrics: Dict[str, float] = {}

        has_val = (
            self.val_cache is not None
            and self.val_user_ids is not None
            and self.val_ground_truth is not None
        )

        for epoch in range(1, self.epochs + 1):
            t_ep = time.perf_counter()
            print(f"\n[{self.run_name}] Epoch {epoch}/{self.epochs}")
            train_stats = self.train_one_epoch(rng=rng, log_every=log_every)
            train_sec = time.perf_counter() - t_ep

            record: Dict[str, float] = {
                "epoch": float(epoch),
                "train_sec": train_sec,
                **train_stats,
            }

            if has_val:
                t_val = time.perf_counter()
                assert (
                    self.val_cache is not None
                    and self.val_user_ids is not None
                    and self.val_ground_truth is not None
                )
                val_metrics, _ = evaluate_two_stage_reranker(
                    model=self.model,
                    cache=self.val_cache,
                    eval_user_ids=self.val_user_ids,
                    ground_truth=self.val_ground_truth,
                    catalog_size=self.catalog_size,
                    timeline=self.val_timeline,
                    user_cutoff_timestamps=self.val_cutoff_timestamps,
                    seq_bank=self.val_seq_bank,
                    ks=self.config.get("eval_ks", [1, 5, 10, 20, 50, 100]),
                    batch_size=self.eval_batch_size,
                    device=str(self.device),
                )
                val_sec = time.perf_counter() - t_val
                record["val_sec"] = val_sec
                record.update(val_metrics)

                score = float(val_metrics.get(self.primary_metric, 0.0))
                r_key = "Recall@20" if "Recall@20" in val_metrics else f"Recall@{self.config.get('eval_ks', [5])[-1]}"
                c_key = "Coverage@20" if "Coverage@20" in val_metrics else f"Coverage@{self.config.get('eval_ks', [5])[-1]}"
                print(
                    f"  -> Epoch {epoch} Summary | train_loss={train_stats['train_loss']:.4f} "
                    f"({train_sec:.1f}s) | Val {self.primary_metric}={score:.4f} | "
                    f"Val {r_key}={val_metrics.get(r_key, 0.0):.4f} | "
                    f"Val {c_key}={val_metrics.get(c_key, 0.0):.3f} ({val_sec:.1f}s)"
                )

                if score > self.best_score:
                    self.best_score = score
                    self.best_epoch = epoch
                    self.best_state_dict = {
                        k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                    }
                    best_val_metrics = copy.deepcopy(val_metrics)
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
            else:
                print(
                    f"  -> Epoch {epoch} Summary | train_loss={train_stats['train_loss']:.4f} "
                    f"({train_sec:.1f}s)"
                )

            history.append(record)

            if run is not None:
                wandb_payload = {
                    "epoch": epoch,
                    "train/loss": train_stats["train_loss"],
                    "train/grad_norm": train_stats["grad_norm"],
                    "train/stage1_gamma": train_stats["stage1_gamma"],
                    "train/lr": train_stats["lr"],
                    "train/epoch_sec": train_sec,
                }
                if has_val:
                    for mk, mv in val_metrics.items():
                        wandb_payload[f"val/{mk}"] = mv
                run.log(wandb_payload)

            if has_val and epochs_no_improve >= self.patience:
                print(
                    f"  Early stopping triggered after {epoch} epochs "
                    f"(best Epoch {self.best_epoch}: {self.primary_metric}={self.best_score:.4f})."
                )
                break

        if self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
            if "artifacts_dir" in self.config and self.config["artifacts_dir"] is not None:
                art_dir = Path(self.config["artifacts_dir"])
                art_dir.mkdir(parents=True, exist_ok=True)
                torch.save(self.best_state_dict, art_dir / f"{self.run_name}_best.pt")

        if run is not None:
            if best_val_metrics:
                run.summary["best_epoch"] = self.best_epoch
                for mk, mv in best_val_metrics.items():
                    run.summary[f"best_val/{mk}"] = mv
            run.finish()

        return history, best_val_metrics
