# MovieLens 20M Recommendation System (`recommender`)

Modular PyTorch + Polars implementation of the Two-Tower Recommendation System with Log-$Q$ Correction, False-Negative Masking, and Full-Catalog Retrieval Evaluation, structured according to `MovieLens_Two_Tower_Review.md`.

## Directory Structure

```text
recommendation_system/
├── pyproject.toml
├── README.md
├── configs/
│   ├── baseline.yaml
│   └── two_tower.yaml
├── src/
│   └── recommender/
│       ├── config.py
│       ├── data/
│       │   ├── preprocessing.py
│       │   ├── datasets.py
│       │   └── sampling.py
│       ├── models/
│       │   ├── matrix_factorization.py
│       │   └── two_tower.py
│       ├── losses/
│       │   ├── contrastive.py
│       │   └── sampled_softmax.py
│       ├── evaluation/
│       │   ├── retrieval.py
│       │   └── metrics.py
│       └── training/
│           └── trainer.py
├── tests/
│   ├── test_sampling.py
│   ├── test_false_negative_masking.py
│   ├── test_losses.py
│   └── test_retrieval_metrics.py
└── notebooks/
    ├── experiments.ipynb
    ├── exp1_evaluation_and_baselines.ipynb
    ├── exp2_false_negative_masking_ablation.ipynb
    ├── exp3_logq_and_sampled_softmax.ipynb
    ├── exp4_hyperparameter_optimization.ipynb
    └── exp5_feature_history_and_error_analysis.ipynb
```

## Quickstart

### 1. Install in Editable Mode & Run Unit Tests
```bash
pip install -e ".[dev]"
pytest
```

### 2. Experiment Notebooks
All notebooks in `notebooks/` automatically add `src/` to `sys.path` and import directly from `recommender.*`:
- **`experiments.ipynb`**: Master end-to-end training, evaluation, and error-analysis notebook.
- **`exp1_evaluation_and_baselines.ipynb`**: Full-catalog evaluation (`evaluate_full_catalog`) comparing `PopularityBaseline`, `MatrixFactorizationModel` (B1), `SimpleTwoTower` (B2), and `RetrievalModel` (B3).
- **`exp2_false_negative_masking_ablation.ipynb`**: Contrastive objective ablations (`L0` Unmasked, `L1` Duplicate-Item Masked, `L2` Duplicate + Known-Positive Masked, and `MultiPositiveInBatchLoss`).
- **`exp3_logq_and_sampled_softmax.ipynb`**: Log-$Q$ sampling-bias correction (`E1` vs. `E2`) and explicit negative sampling (`E3`: `SampledSoftmaxLoss` + `NegativeSampler`).
- **`exp4_hyperparameter_optimization.ipynb`**: Learning rate $\times$ temperature grid and embedding/hidden dimension sweeps.
- **`exp5_feature_history_and_error_analysis.ipynb`**: `FeatureEnrichedRetrievalModel` (leak-free user interaction history + movie genres & release year) and segmented error analysis across user activity and item popularity buckets.
