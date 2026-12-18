"""Model training, checkpointing, early stopping, and controlled ablation runner."""

from recommender.training.trainer import (
    ModelTrainer,
    log_metrics_to_wandb,
    run_ablation_experiments,
)

__all__ = ["ModelTrainer", "log_metrics_to_wandb", "run_ablation_experiments"]
