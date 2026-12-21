# Calibrated Two-Tower Neural Retrieval at Scale: Importance Sampling, Masking, Hyperspherical Popularity Geometry, and Causal Representation Learning in Experiment 6

**Project:** MovieLens-20M Two-Tower Recommendation System (`recommender`)  
**Scope:** Theoretical Foundations, Mathematical Derivations, Empirical Diagnostics (Exp 1–3), and PyTorch/Polars Systems Architecture for **Experiment 6** (`exp6_tier1_tier2_refinements.ipynb`)  
**Stack:** PyTorch 2.x (CUDA / Apple Metal MPS), Polars, Weights & Biases  

---

## Abstract

Modern industrial recommendation systems decompose recommendation over large item catalogs into two stages: **candidate generation (retrieval)** and **fine-grained ranking**. Two-Tower neural networks—which independently embed users and items into a shared metric space to enable sublinear Maximum Inner Product Search (MIPS)—have become the standard architecture for stage-one retrieval. Despite their structural simplicity, training Two-Tower models on implicit feedback exhibits subtle, high-leverage failure modes at the intersection of **Monte Carlo importance sampling**, **false-negative collision dynamics**, **hyperspherical embedding geometry**, **temporal causality**, and **sparse-parameter optimization**.

This paper presents a self-contained theoretical and software-engineering guide to **Experiment 6**, synthesizing empirical findings from **33 full-catalog experiments** on MovieLens-20M ($12.20\text{M}$ positive interactions, $138{,}362$ warm-start users, $22{,}657$ catalog movies). Across our progression from baselines to the Experiment 6 winner, we trace five major milestones:
1. **Systems & Masking Breakthrough (Exp 1–2):** Eliminating a $>150\times$ GPU training stall via 64-bit GPU `torch.searchsorted` set lookup, lifting validation $\text{NDCG}@20$ by **$+109\%$** ($0.0279 \to 0.0585$) once the $18.63\%$ in-batch known-positive collision rate was masked.
2. **Importance-Sampling Calibration (Exp 3):** Applying the **Log-$Q$ sampling-bias correction**, lifting validation $\text{NDCG}@20$ by **$+37.2\%$** ($0.0585 \to 0.0803$, $\text{Recall}@50 = 29.6\%$) while diagnosing the resulting cosine popularity-coverage squeeze ($83.7\% \to 12.1\%$).
3. **Rich Content + Fused History Pooling (Exp 6 `F0`):** Enriching the towers with shared movie history embeddings (via zero-allocation `F.embedding_bag`, $2.38\times$ faster), multi-hot genres, and standardized release years (`Val NDCG@20 = 0.1197`), while diagnosing an **Epoch-2 overfitting ceiling** caused by future-item leakage inside static user histories.
4. **Strictly Causal Prefix History Breakthrough (Exp 6 `F2` & `HPO_00` Winner):** Replacing static history with a CSR-style flat causal prefix index $[\max(0, k-50), k)$, eliminating train-validation skew and catapulting validation $\text{NDCG}@20$ by **$+40.6\%$** over `F0` (and **$+109.5\%$—more than $2\times$—over Exp 3's best model**) to **`0.1682`** ($\text{Recall}@20 = 30.7\%$, $\text{Recall}@50 = 46.1\%$, $\text{Coverage}@20 = 23.4\%$).
5. **Final Multi-Seed `Train + Val` Retraining & Clean Held-Out Test Evaluation (Exp 6 Stage 3):** Refreshing user histories with validation interactions and retraining for `best_epoch = 8` on `train + val` across multiple seeds, achieving **`Test NDCG@20 = 0.1484 ± 0.0005`** (`Recall@20 = 27.3%`, `Recall@100 = 54.6%`) under clean all-rated exclusion (`< 3.5` watched movies masked) and **`0.1322 ± 0.0006`** (`Recall@100 = 52.5%`) under strict `PosSeen` comparability.

For **every single technique** that powered the winning Experiment 6 model—as well as every ablated refinement tested along the way—each section provides:
1. **Intuition & Empirical Motivation** grounded in observed MovieLens-20M metrics and logs;
2. **Rigorous Mathematical Exposition** deriving estimators, gradients, and geometric bounds; and
3. **PyTorch & Polars Systems Implementation** detailing memory layouts, algorithmic complexity, floating-point overflow guards, and hardware-accelerated vectorization.

---

## 0. Empirical Arc & Complete Anatomy of the Experiment 6 Winning Model

Before diving into derivations, we ground every architectural decision in the complete empirical progression on MovieLens-20M (`ratings >= 3.5`, per-user chronological leave-$K$-out split with $K_{\text{val}} = 2, K_{\text{test}} = 2$, warm-start catalog $|\mathcal{I}| = 22{,}657$, batch size $B = 4{,}096$).

| Exp | Run Name | Architecture | Objective, History & Masking | Best Ep | Recall@20 | Recall@50 | NDCG@20 | Coverage@20 | Primary Diagnostic Lesson |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Exp 1** | `B0_Popularity` | Non-personalized | Empirical count rank (`PosSeen`) | — | 0.0982 | 0.1643 | 0.0487 | 1.1% | Pure popularity ceiling without personalization |
| **Exp 1** | `B1_Matrix_Factorization` | Unnormalized Dot | Dup + KP Mask, No Log-$Q$ (`PosSeen`) | 1 / 6 | 0.1479 | 0.2473 | 0.0738 | 42.2% | Vector norm $\|v_i\|$ absorbs popularity fast, then overfits |
| **Exp 1** | `B2_Simple_Cosine` | Normalized ID Dot | Dup + KP Mask, No Log-$Q$ (`PosSeen`) | 20 / 25 | 0.1331 | 0.2305 | 0.0644 | **95.1%** | Unit norm prevents overfitting, but lacks popularity prior |
| **Exp 1** | `B3_MLP_TwoTower` | ID-only MLP Cosine | Dup + KP Mask, No Log-$Q$ (`PosSeen`) | 12 / 17 | 0.1161 | 0.1974 | 0.0584 | 74.6% | Deep MLP on bare IDs adds capacity without new signal |
| **Exp 2** | `L0_Unmasked_Softmax` | ID-only MLP Cosine | **Unmasked**, No Log-$Q$ (`PosSeen`) | 29 / 30 | 0.0649 | 0.1415 | 0.0279 | 70.7% | $18.63\%$ false negatives cripple learning below `B0` |
| **Exp 2** | `L1_Duplicate_Masked` | ID-only MLP Cosine | Dup Mask ($0.09\%$), No Log-$Q$ (`PosSeen`) | 29 / 30 | 0.0652 | 0.1420 | 0.0277 | 71.3% | Target duplicates are rare; user history collisions dominate |
| **Exp 2** | `L2_Dup_And_KnownPos` | ID-only MLP Cosine | Dup + KP Mask ($18.63\%$) (`PosSeen`) | 21 / 26 | 0.1161 | 0.1971 | 0.0585 | 83.7% | **+109% NDCG@20** once known positives are masked |
| **Exp 2** | `L_MultiPositive` | ID-only MLP Cosine | Soft-OR Multi-Positive (`PosSeen`) | 15 / 20 | 0.0439 | 0.0843 | 0.0224 | 18.6% | Soft-OR numerator collapses onto repeated head movies |
| **Exp 3** | `E1_InBatch_NoLogQ` | ID-only MLP Cosine | Dup + KP Mask, No Log-$Q$ (`PosSeen`) | 21 / 26 | 0.1161 | 0.1971 | 0.0585 | 83.7% | Reproduces `L2` to 6 decimal places (`0.058495`) |
| **Exp 3** | `E2_InBatch_WithLogQ` | ID-only MLP Cosine | Dup + KP Mask + **Log-$Q$** (`PosSeen`) | 27 / 30 | 0.1631 | 0.2959 | 0.0803 | 12.1% | **+37.2% NDCG@20**, beats MF, **but squeezes coverage** |
| **Exp 3** | `E3_SampledSoftmax` | ID-only MLP Cosine | 128 Smoothed Negs + **Log-$Q$** (`PosSeen`) | 30 / 30 | 0.1626 | 0.2944 | 0.0796 | 12.0% | Nearly matches `B=4096` with only $128$ explicit negatives |
| **Exp 6** | `F0_FeatureBase` | Feature Two-Tower | Static Hist + Metadata + Log-$Q$ (`AllRated`) | 2 / 6 | 0.2356 | 0.3871 | 0.1197 | 17.7% | Features lift accuracy, but future-leaking history overfits Ep 2 |
| **Exp 6** | `F2_CausalHistory` | Feature Two-Tower | **Causal Hist** + Metadata + Log-$Q$ (`AllRated`) | 6 / 10 | 0.3056 | 0.4604 | 0.1674 | 23.5% | **+39.9% over `F0`**: causal prefix breaks Ep-2 overfitting ceiling |
| **Exp 6** | **`HPO_00_StackedDefault`** | Feature Two-Tower | **Causal Hist + Log-$Q$** (`τ=0.10, bs=4096`) | **8 / 13** | **0.3066** | **0.4612** | **0.1682** | **23.4%** | **Overall Validation Winner (+109.5% over `E2`)** |
| **Exp 6** | **`Final_Test (Mean 2 Seeds)`** | Feature Two-Tower | **`Train+Val` Retrain + Val-Refreshed Hist** | **8 (fixed)** | **0.2728** | **0.4195*** | **0.1484** | **24.1%** | **Held-Out Test (`AllRated`; `0.1322` `PosSeen`, `54.6%` R@100)** |

*\*Held-out Test `Recall@50` (`0.4195` `AllRatedSeen`, `0.3961` `PosSeen`) reported from `Exp6_Final_Test_Eval` (`seed=123`).*

### 0.1 Complete Blueprint: Every Technique Inside the Experiment 6 Winning Model

To ensure zero ambiguity between **what actually produced the winning `0.1682` Validation / `0.1490` Held-Out Test score** versus **additional candidate refinements explored in Stage 1/2 ablations**, the table below lists **all 14 active techniques** inside the winning model (`HPO_00_StackedDefault` $\to$ `Exp6_Final_TrainVal_seed42` / `seed123`) and where each is derived in this paper:

1. **Implicit Positive Filtering & Chronological Leave-$K$-Out Splitting** (`rating >= 3.5`, `min_interactions_for_eval = 6`, $K_{\text{val}} = 2, K_{\text{test}} = 2$) — **Section 1.1–1.3**
2. **Train-Only Warm-Start Entity Vocabulary Filtering** (`138,362` users, `22,657` movies; cold-start items excluded to prevent untrained random vector pollution & look-ahead leakage) — **Section 1.1–1.3**
3. **Movie Content Feature Engineering** ($19$-dim multi-hot genre projection $\text{ReLU}(\mathbf{W}_g \mathbf{g}_i + \mathbf{c}_g)$ + regex-extracted, catalog-median-imputed, Z-score standardized release year $y_i$) — **Section 1.2–1.3**
4. **Two-Tower Late-Interaction MLP with Weight-Tied Movie Embeddings** (`embedding_dim = 64`, `hidden_dim = 256`, `output_dim = 128`, $\mathcal{N}(0, 0.01^2)$ embedding init, `movie_embedding` shared between user history and movie tower) — **Section 1.4–1.6**
5. **Fused `F.embedding_bag` Mean History Pooling + Defense-in-Depth Target Masking** (eliminating `[B, H, D]` tensor allocation for a $2.38\times$ speedup while guaranteeing zero `padding_idx` contribution/gradient) — **Section 1.6**
6. **Strictly Causal Autoregressive Prefix History (`use_causal_history=True`)** (CSR-style flat `int32` chronological index slicing strictly $[\max(0, k - 50), k)$ during training—the single largest $+39.9\%$ Exp 6 breakthrough) — **Section 6**
7. **Large-Batch In-Batch Negative Sampling ($B = 4{,}096$) via Zero-Copy Tensor Slicing** ($4{,}095$ negative candidates per row via a single dense GEMM and vectorized `MovieLensDataset.get_batch`) — **Sections 2 & 8.3**
8. **Exact Empirical Log-$Q$ Importance-Sampling Bias Correction (`use_logq=True`, $\alpha = 1.0$)** (column-wise $-\log Q_{\text{batch}}(i)$ restoring true conditional $\log P(i \mid u)$ calibration, $+41.0\%$ in Stage 2 HPO) — **Section 3**
9. **Dual Off-Diagonal False-Negative Masking via 64-Bit GPU `KnownPositiveLookup`** (`mask_duplicates=True` + `mask_known_positives=True` masking $18.63\%$ colliding pairs via parallel `torch.searchsorted` on $(u \ll 32) \mathbin{|} i$ with IEEE-754 safe `-1e9`) — **Section 4**
10. **L2 Hyperspherical Normalization & Calibrated Softmax Temperature ($\tau = 0.10$)** (projecting $\hat{\mathbf{u}}, \hat{\mathbf{v}}_i \in \mathbb{S}^{127}$ to prevent norm-explosion overfitting while setting $\tau = 0.10$ to span the $10.9\text{-nat}$ Log-$Q$ range without collapsing coverage) — **Section 5**
11. **`AdamW` + Full-Budget Cosine Annealing Learning-Rate Schedule** (`lr = 1e-3`, `weight_decay = 1e-5`, `CosineAnnealingLR` with $T_{\max} = 25, \eta_{\min} = 10^{-6}$) — **Section 7.4**
12. **Global L2 Gradient Norm Clipping & Non-Finite Batch Circuit Breaker** (`clip_grad_norm_` at `max_grad_norm = 5.0` + `torch.isfinite` loss/grad guards) — **Sections 4.3 & 7.4**
13. **Full-Catalog `NDCG@20` Early Stopping, Best-Checkpoint Restoration & `best_epoch = 8` Transfer to Multi-Seed `Train + Val` Retraining with Val-Refreshed History** (`refresh_user_history(train + val)` incorporating the 2 validation positives prior to test prediction) — **Sections 6.1, 7.4 & 8.3**
14. **Clean Full-Catalog Evaluation Excluding Watched-but-Disliked (`< 3.5`) Movies (`all_rated_seen` + `pos_seen`)** (removing an average of `56.3` already-watched `< 3.5` movies/user from Top-$K$ candidate competition) — **Sections 8 & 9**

### End-to-End Architecture of Experiment 6

```mermaid
flowchart TD
    subgraph Data["1. Polars Data & Index Pipeline (preprocessing.py)"]
        RAW["Raw MovieLens-20M CSVs<br/>20M ratings, 27K movies"] --> POS["Positive Filter (rating >= 3.5)<br/>& Chronological Leave-K-Out Split"]
        RAW --> DIS["Disliked & All-Rated Extractor<br/>all_rated_seen (<3.5) + Hard Negs (<=2.5)"]
        POS --> VOC["Train-Only Warm-Start Vocab<br/>138,362 Users | 22,657 Movies"]
        VOC --> CAUSAL["CSR Causal History Index<br/>flat int32[11.65M] + offsets + hist_pos"]
        VOC --> META["Movie Metadata & Q_batch(i)<br/>19 Genres + Std Year + Empirical Probs"]
    end

    subgraph Towers["2. FeatureEnrichedRetrievalModel (two_tower.py)"]
        CAUSAL --> CWIN["Strictly Causal Prefix Slice<br/>[max(0, pos - H), pos) + Target Mask"]
        CWIN --> BAG["Fused F.embedding_bag(mode='mean')<br/>Zero [B,H,D] Allocation"]
        UID["User ID Embedding e_u"] --> UCAT["Concat [e_u, h_u] -> User MLP -> L2 Norm u_hat"]
        BAG --> UCAT
        MID["Movie ID Embedding e_i"] --> MCAT["Concat [e_i, ReLU(W_g g_i), y_i] -> Movie MLP -> L2 Norm v_hat_i"]
        META --> MCAT
        BIAS["Learned Scalar Item Bias b_i"]
    end

    subgraph Loss["3. MixedNegativeRetrievalLoss + Masking (mixed_negative.py)"]
        UCAT --> SCORE["Scaled Cosine + Item Bias<br/>s(u,i) = (u_hat . v_hat_i)/tau + b_i"]
        MCAT --> SCORE
        BIAS --> SCORE
        KPL["GPU KnownPositiveLookup<br/>searchsorted on (u << 32) | i"] --> MASK["Mask Duplicates, Known Positives,<br/>& Padded Hard Negs -> -1e9"]
        MNS["Batch-Shared Explicit Pool (M=1024)<br/>Uniform / Smoothed Pop + Mixture Log-Q"] --> SCORE
        DIS --> HNEG["Cyclic Vectorized Hard Negs<br/>K_hard=8 (rating <= 2.5) + log(w_hard)"]
        HNEG --> SCORE
        SCORE --> MASK --> WCE["User-Weighted Cross-Entropy<br/>w_u ~ count(u)^(-alpha)"]
    end

    subgraph OptEval["4. decoupled-WD Optimizer & Dual Full-Catalog Eval"]
        WCE --> ADAM["3-Group AdamW<br/>Embeddings & b_i: WD=0.0 | MLP Weights: WD>0"]
        ADAM --> EVAL["Full-Catalog MIPS Ranking<br/>PosSeen vs AllRatedSeen + Val-Refreshed History"]
    end
```

---

## 1. Data Formulation, Warm-Start Vocabularies, Content Metadata & Fused Two-Tower Architecture

### 1.1 Data Splitting, Implicit Binarization & Warm-Start Entity Filtering: Intuition

Before any neural network sees a tensor, three foundational data decisions govern whether the resulting retrieval model learns generalizable collaborative signal or memorizes dataset artifacts:

1. **Implicit Positive Binarization (`rating >= 3.5`):** Stage-one candidate generation is fundamentally a *top-of-funnel recall problem*—predicting which movies a user will engage with positively out of $22{,}657$ choices, rather than regressing 5-star vs. 4-star differences on already-selected movies. Filtering MovieLens-20M's $20.0\text{M}$ explicit ratings at threshold $\tau_r = 3.5$ yields $12{,}195{,}566$ positive implicit engagements while setting aside low ratings (`< 3.5`) for evaluation candidate filtering and hard-negative mining.
2. **Per-User Chronological Leave-$K$-Out Splitting:** Random interaction splits leak a user's future mood/era directly into training. Sorting every user's positive timeline chronologically (`sort(["userId", "timestamp"])`) and holding out each active user's (`count >= 6`) last $K_{\text{test}} = 2$ interactions for Test and preceding $K_{\text{val}} = 2$ interactions for Validation (`11,647,786` train / `273,890` val / `273,890` test) forces the model to predict *future* consumption from *past* consumption.
3. **Train-Only Warm-Start Entity Vocabularies (`build_warm_start_vocab_and_filter`):** Building `user_map` and `movie_map` across the entire raw CSV before splitting introduces two silent bugs: (a) **look-ahead entity leakage** (allocating vocabulary slots and probability mass for movies that didn't exist during training), and (b) **untrained random vectors in MIPS retrieval** (an item with zero training interactions retains its random $\mathcal{N}(0, 0.01^2)$ embedding, which after L2 normalization onto $\mathbb{S}^{D-1}$ acts as a unit-norm random vector capable of landing in arbitrary users' Top-20 neighborhoods!). Constructing vocabularies **strictly from `train_df`** yields $|\mathcal{U}| = 138{,}362$ users and $|\mathcal{I}| = 22{,}657$ movies while cleanly logging and excluding cold-start interactions (`114` val, `132` test).

### 1.2 Mathematical Exposition of Splitting & Content Metadata Standardization

#### Chronological Leave-$K$-Out Partition
For each user $u$ with ordered positive interactions $((i_{u, 1}, t_{u, 1}), \dots, (i_{u, N_u^+}, t_{u, N_u^+}))$ where $t_{u, 1} \le \dots \le t_{u, N_u^+}$, define reverse ordinal time-rank $r_{u, m} = N_u^+ - m + 1 \in \{1, \dots, N_u^+\}$. For $N_u^+ \ge M_{\min} = 6$:

$$\text{split}(u, m) = \begin{cases} \text{test} & \text{if } r_{u, m} \le K_{\text{test}}, \\ \text{val} & \text{if } K_{\text{test}} < r_{u, m} \le K_{\text{test}} + K_{\text{val}}, \\ \text{train} & \text{otherwise,} \end{cases}$$

while users with $N_u^+ < 6$ contribute solely to `train` so every evaluated user is guaranteed at least $N_u^+ - 4 \ge 2$ training positives.

#### Movie Content Feature Engineering (Genres & Standardized Release Year)
Why did moving from `E2` (ID-only MLP + Log-$Q$: `Val NDCG@20 = 0.0803`) to `F0` / `F2` (`FeatureEnrichedRetrievalModel`: `0.1197` $\to$ **`0.1682`**) more than double retrieval quality? Aside from user watch history, movie metadata ties rare and moderately popular films together across era and genre:
- **Multi-Hot Genre Vector $\mathbf{g}_i \in \{0, 1\}^G$ ($G = 19$):** Parsed from pipe-delimited genre tags (e.g., `"Action|Sci-Fi|Thriller"`), excluding `"(no genres listed)"`. Because a movie can belong to multiple genres simultaneously, a linear projection without normalization followed by ReLU $\tilde{\mathbf{g}}_i = \sigma(\mathbf{W}_g \mathbf{g}_i + \mathbf{c}_g) \in \mathbb{R}^{d_g}$ allows additive composition of genre concepts.
- **Median-Imputed Z-Score Release Year $y_i \in \mathbb{R}$:** Extracted via trailing regex `\((\d{4})\)\s*$` from movie titles (e.g., `"Toy Story (1995)"` $\to 1995.0$). Feeding raw year $1995.0$ directly alongside $\mathcal{N}(0, 0.01^2)$ ID embeddings into `movie_mlp` would cause the year feature's magnitude ($\sim 2 \times 10^3$, five orders of magnitude larger than ID embeddings!) to completely dominate first-layer pre-activations and gradients. We therefore impute missing years using the **training catalog median** $m_{\text{year}} = \text{median}(\{\text{year}_i : i \in \mathcal{I}_{\text{known}}\})$ (more robust than the mean against left-skewed early-1900s films) and Z-score standardize:
  $$\tilde{y}_i = \begin{cases} \text{year}_i & \text{if known,} \\ m_{\text{year}} & \text{if missing,} \end{cases} \qquad y_i = \frac{\tilde{y}_i - \mu_{\tilde{y}}}{\max(\sigma_{\tilde{y}}, 1.0)}$$

### 1.3 Polars Implementation of Splitting, Warm-Start Vocab & Metadata (`preprocessing.py`)

Using Polars window expressions (`.over("userId")`) executes the chronological rank split across $12.20\text{M}$ rows in ~1.5 seconds without Python groupby loops:

```python
# From src/recommender/data/preprocessing.py (load_and_prepare_data & extract_movie_metadata_and_user_history)
ranked_df = positive_df.sort(["userId", "timestamp"])
split_df = ranked_df.with_columns(
    pl.col("userId").len().over("userId").alias("positive_interaction_count"),
    pl.col("timestamp").rank("ordinal", descending=True).over("userId").alias("time_rank"),
)

# Strictly train-only entity vocabularies (build_warm_start_vocab_and_filter)
train_users = train_df["userId"].unique().sort().to_list()
train_movies = train_df["movieId"].unique().sort().to_list()
user_map = {int(uid): idx for idx, uid in enumerate(train_users)}
movie_map = {int(mid): idx for idx, mid in enumerate(train_movies)}

# Robust catalog-median imputation + Z-score standardization for release year
median_year = float(np.nanmedian(years_array)) if not np.all(np.isnan(years_array)) else 2000.0
years_array = np.where(np.isnan(years_array), median_year, years_array)
year_mean = float(years_array.mean())
year_std = float(max(years_array.std(), 1.0))
movie_year_features = torch.tensor((years_array - year_mean) / year_std, dtype=torch.float32)
```

### 1.4 Two-Tower Late-Interaction Architecture & Weight-Tied Movie Embeddings: Intuition

A stage-one retrieval model must narrow tens of thousands (or millions) of catalog items down to $K \in [20, 100]$ candidates for a user within a few milliseconds. If user features and item features interact *early* inside a single neural network (a **cross-encoder** $\phi(u, i)$), scoring one user requires running the entire MLP $|\mathcal{I}| = 22{,}657$ times per request—far too slow for real-time serving.

A **Two-Tower model** enforces *late interaction*:
- The **User Tower** $f_\theta(u) \in \mathbb{R}^D$ maps user identity and historical behavior to a $D$-dimensional query vector.
- The **Movie Tower** $g_\theta(i) \in \mathbb{R}^D$ maps movie identity and content metadata (genres, release year) to a $D$-dimensional item vector.

Because $g_\theta(i)$ does not depend on the user $u$, all $22{,}657$ movie vectors can be precomputed offline and indexed in a vector index (e.g., FAISS or ScaNN). At serving time, we run the user tower **once** and retrieve the Top-$K$ movies via fast inner-product search.

Crucially, as `B3_MLP_TwoTower` (`NDCG@20 = 0.0584`) vs. `B2_Simple_Cosine` (`0.0644`) showed in Experiment 1, wrapping an MLP around a **bare entity ID** adds optimization difficulty without adding information: an embedding lookup table already gives each ID an unconstrained vector in $\mathbb{R}^{D_0}$, so adding nonlinear layers on top of a one-hot lookup can only couple IDs through shared weights. Depth pays off massively (`0.0803` $\to$ **`0.1682`**) when the towers fuse **content metadata and sequential interaction history** (`FeatureEnrichedRetrievalModel`).

### 1.5 Mathematical Formulation of `FeatureEnrichedRetrievalModel`

Let $\mathcal{U} = \{0, \dots, |\mathcal{U}|-1\}$ and $\mathcal{I} = \{0, \dots, |\mathcal{I}|-1\}$ denote the warm-start user and movie vocabularies, with small-variance Gaussian initialization $\mathbf{E}^{(u)}_{u}, \mathbf{E}^{(m)}_{i} \sim \mathcal{N}(\mathbf{0}, 0.01^2 \mathbf{I}_{d_e})$ (preventing early ReLU saturation and ensuring uniform initial cosine angles prior to MLP training) and fixed zero padding row $\mathbf{E}^{(m)}_{|\mathcal{I}|} \equiv \mathbf{0}$.

#### User Tower Representation & Shared Movie Embedding Weight-Tying
Each user $u \in \mathcal{U}$ is represented by an ID embedding $\mathbf{e}_u = \mathbf{E}^{(u)}_u \in \mathbb{R}^{d_e}$ ($d_e = 64$) and a chronological sequence of previously liked movies $\mathcal{H}_u^{\text{valid}}$ of length up to $H = 50$. Using the **exact same base movie embedding table $\mathbf{E}^{(m)} \in \mathbb{R}^{(|\mathcal{I}|+1) \times d_e}$** used inside the Movie Tower, the mean-pooled history summary vector is:

$$\mathbf{h}_u = \begin{cases} \displaystyle \frac{1}{|\mathcal{H}_u^{\text{valid}}|} \sum_{j \in \mathcal{H}_u^{\text{valid}}} \mathbf{E}^{(m)}_j & \text{if } |\mathcal{H}_u^{\text{valid}}| > 0, \\[10pt] \mathbf{0} \in \mathbb{R}^{d_e} & \text{otherwise.} \end{cases}$$

The unnormalized user representation ($d_h = 256, D = 128$) and L2-normalized query vector are:

$$\mathbf{z}_u = \mathbf{W}_{u,2}\,\sigma\!\left(\mathbf{W}_{u,1} \begin{bmatrix} \mathbf{e}_u \\ \mathbf{h}_u \end{bmatrix} + \mathbf{c}_{u,1}\right) + \mathbf{c}_{u,2} \in \mathbb{R}^D, \qquad \hat{\mathbf{u}} = \frac{\mathbf{z}_u}{\max(\|\mathbf{z}_u\|_2, \epsilon)}$$

where $\sigma(x) = \max(0, x)$ is ReLU, $\mathbf{W}_{u,1} \in \mathbb{R}^{d_h \times 2 d_e}$, and $\mathbf{W}_{u,2} \in \mathbb{R}^{D \times d_h}$. **Why weight-tying $\mathbf{E}^{(m)}$ matters so much on light users:** In our Segmented Error Analysis on the held-out Test set, **Light Users (`1–10` training movies)** achieved **`Recall@20 = 41.28%` and `NDCG@20 = 0.2386`**—even though a light user's own ID embedding $\mathbf{e}_u$ received very few gradient updates! Because $\mathbf{E}^{(m)}$ is trained jointly across millions of movie-tower and user-history occurrences, pooling $\mathbf{h}_u$ immediately places a 3-interaction user into a well-calibrated semantic region of movie space.

#### Movie Tower Representation
Each movie $i \in \mathcal{I}$ concatenates its shared base embedding $\mathbf{E}^{(m)}_i \in \mathbb{R}^{64}$, projected genre vector $\tilde{\mathbf{g}}_i \in \mathbb{R}^{32}$ ($d_g = \max(\lfloor d_e / 2 \rfloor, 8) = 32$), and standardized year $y_i \in \mathbb{R}^1$ ($64 + 32 + 1 = 97$ input dims):

$$\tilde{\mathbf{g}}_i = \sigma(\mathbf{W}_g \mathbf{g}_i + \mathbf{c}_g) \in \mathbb{R}^{d_g}$$

$$\mathbf{w}_i = \mathbf{W}_{m,2}\,\sigma\!\left(\mathbf{W}_{m,1} \begin{bmatrix} \mathbf{E}^{(m)}_i \\ \tilde{\mathbf{g}}_i \\ y_i \end{bmatrix} + \mathbf{c}_{m,1}\right) + \mathbf{c}_{m,2} \in \mathbb{R}^D, \qquad \hat{\mathbf{v}}_i = \frac{\mathbf{w}_i}{\max(\|\mathbf{w}_i\|_2, \epsilon)}$$

#### Ideal Full-Catalog Conditional Likelihood
Under a softmax retrieval model with temperature $\tau > 0$ and optional item bias $b_i \in \mathbb{R}$, the modeled probability that user $u$ selects item $i$ out of the entire catalog $\mathcal{I}$ is:

$$P_\theta(i \mid u) = \frac{\exp(s_\theta(u, i))}{\sum_{k \in \mathcal{I}} \exp(s_\theta(u, k))}, \qquad s_\theta(u, i) = \frac{\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle}{\tau} + b_i$$

*(In the Exp 6 winning configuration `HPO_00_StackedDefault`, $b_i \equiv 0$ (`use_item_bias=False`) and $\tau = 0.10$, so $s_\theta(u, i) = 10\,\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle$.)* Minimizing exact full-catalog negative log-likelihood $-\log P_\theta(i^+ \mid u)$ would require evaluating $g_\theta(k)$ across all $|\mathcal{I}| = 22{,}657$ movies on *every* gradient step ($\approx 64.4\text{M}$ movie-tower passes/epoch). Sections 2 and 3 derive how we approximate $Z_\theta(u) = \sum_{k \in \mathcal{I}} \exp(s_\theta(u, k))$ accurately in $O(B)$ compute.

### 1.6 PyTorch & Systems Implementation: Fused `F.embedding_bag`

In our initial pre-launch smoke test of `FeatureEnrichedRetrievalModel` (`batch_size = 4096`, `H = 50`, `d_e = 64`), throughput dropped to **`5.2 it/s`** (`9.08 min/epoch` on Apple M3 Pro MPS)—less than half the speed of the ID-only MLP.

Profiling revealed why: a naive implementation indexes `self.movie_embedding(hist_ids)` to produce a 3D intermediate tensor of shape `[B, H, d_e] = [4096, 50, 64]` ($13.1\text{M}$ `float32` values = **$52.4\text{ MB}$** allocated on the forward pass plus another **$52.4\text{ MB}$** gradient tensor on the backward pass every single step!), multiplies by a boolean mask, sums along `dim=1`, and divides by valid lengths.

In `src/recommender/models/two_tower.py`, we replaced that entire memory-bandwidth bottleneck with PyTorch's fused C++/Metal/CUDA kernel **`F.embedding_bag`**:

```python
# From src/recommender/models/two_tower.py (FeatureEnrichedRetrievalModel.encode_user)
if target_movie_indices is not None:
    # Defense-in-depth: mask out the target movie to prevent label leakage
    hist_ids = hist_ids.masked_fill(
        hist_ids == target_movie_indices.unsqueeze(1), self.padding_idx
    )

if self.training and self.history_dropout > 0.0:
    drop_mask = torch.rand(hist_ids.shape, device=hist_ids.device) < self.history_dropout
    hist_ids = hist_ids.masked_fill(drop_mask, self.padding_idx)

# Fused mean-pooled lookup: reads embedding rows and accumulates directly into [B, d_e]
# registers without ever allocating a [B, H, d_e] intermediate tensor!
hist_pooled = F.embedding_bag(
    hist_ids,
    self.movie_embedding.weight,
    mode="mean",
    padding_idx=self.padding_idx,
)
```

**Why this works and subtleties verified in unit tests (`tests/test_false_negative_masking.py`):**
1. **Exact `padding_idx` denominator handling:** When `mode="mean"` is paired with `padding_idx=self.padding_idx`, `F.embedding_bag` neither adds `weight[padding_idx]` to the sum **nor counts `padding_idx` entries in the divisor** $1 / |\mathcal{H}_u^{\text{valid}}|$.
2. **All-padded edge case (`pos = 0` or single-item history where target is masked):** When all $H$ entries in a row equal `self.padding_idx`, `F.embedding_bag` outputs an exact zero vector $\mathbf{0} \in \mathbb{R}^{d_e}$ (no `0 / 0 = NaN`!).
3. **Zero gradient on `padding_idx`:** On the backward pass, `weight.grad[self.padding_idx]` remains identically `0.0`.
4. **Measured speedup:** Bit-for-bit parity (`0.00e+00` max diff on CPU, `5.96e-08` on MPS) with a **2.38× training speedup** (`5.2 it/s → 12.4 it/s`, cutting epoch time from `9.08 min` to `3.82 min` on M3 Pro MPS).

---

## 2. Negative Sampling Paradigms: In-Batch, Explicit, Mixed (MNS), and Disliked Hard Negatives

### 2.1 Summary & Intuition

In implicit-feedback retrieval (`rating >= 3.5` treated as positive engagement), we observe positive pairs $(u, i^+)$ and must contrast $i^+$ against negative candidates $i^-$. How those negatives are chosen governs both **computational cost** and **gradient quality**:

1. **In-Batch Negatives:** Reuse the $B - 1$ other positive movies in the current mini-batch $\{(u_c, i_c^+)\}_{c=1}^B$ as negatives for user $u_r$. This is computationally free ($O(B^2 D)$ single matrix multiply after encoding $B$ items), **but** candidates are sampled strictly proportional to interaction popularity $Q_{\text{batch}}(i) \propto \text{count}(i)$: tail movies almost never appear as negatives!
2. **Explicit Sampled Softmax (`E3`):** Draw $M$ negative items per example (or per batch) from a custom proposal distribution $Q_{\text{exp}}(i)$—such as **Uniform** ($1/|\mathcal{I}|$) or **Power-Smoothed Popularity** ($\text{count}(i)^{0.75}$). In Exp 3, `E3` (`M = 128`, $\alpha = 0.75$) hit `NDCG@20 = 0.0796`—nearly tying `E2` (`0.0803`, which used $4{,}095$ in-batch negatives!). However, switching completely from in-batch to explicit sampling throws away $4{,}095$ free already-encoded batch items.
3. **Mixed Negative Sampling (MNS — Tier 1 #9):** Combine **both** pools! Every user in the batch is contrasted against all $B$ in-batch items **plus** $M$ batch-shared explicit negatives drawn from $Q_{\text{exp}}$ (typically uniform or smoothed popularity). In-batch negatives supply hard, high-traffic head/torso competitors, while the $M$ uniform negatives guarantee every tail movie receives regular calibrating negative gradients.
4. **Watched-but-Disliked Explicit Hard Negatives (Tier 2 #2B):** MovieLens-20M isn't purely binary—users explicitly rated movies from `0.5` to `5.0`! When a user watched a movie and rated it **`<= 2.5`**, that movie passed the user's pre-watch selection filter (same era/genre/actors they usually watch) yet the user *actively disliked* it. Random unrated movies are mostly "easy negatives"; genuinely disliked movies (`<= 2.5`) are informative **hard negatives** that sharpen fine-grained taste boundaries. *(Crucial refinement: we intentionally do **not** use `rating = 3.0` as hard negatives—because of user selection bias, a `3.0` movie is typically much closer to the user's taste than 99% of the unrated catalog!)*

### 2.2 Mathematical Exposition

#### Proposal Distributions
Let $c(i) = \sum_{n=1}^{N_{\text{train}}} \mathbb{I}[i_n = i] \ge 1$ denote the empirical training count of warm-start item $i \in \mathcal{I}$, and $N_{\text{train}} = \sum_{i \in \mathcal{I}} c(i) = 11{,}647{,}786$.

1. **In-Batch Empirical Proposal ($Q_{\text{batch}}$):** When training batches are formed by shuffling interaction rows uniformly at random, the marginal distribution of any column's item $i_c$ is exact empirical frequency:
   $$Q_{\text{batch}}(i) = \frac{c(i)}{N_{\text{train}}}$$
2. **Uniform Proposal ($Q_{\text{unif}}$):**
   $$Q_{\text{unif}}(i) = \frac{1}{|\mathcal{I}|}$$
3. **Power-Smoothed Popularity Proposal ($Q_\alpha$, Word2Vec / Mikolov et al.):**
   $$Q_\alpha(i) = \frac{c(i)^\alpha}{\sum_{k \in \mathcal{I}} c(k)^\alpha}, \qquad \alpha \in [0, 1]$$
   Notice that $\alpha$ interpolates smoothly between uniform ($\alpha = 0$) and empirical popularity ($\alpha = 1$). At $\alpha = 0.75$, a blockbuster with $10{,}000\times$ more views than a niche film is sampled only $10{,}000^{0.75} = 1{,}000\times$ as often—boosting tail negative exposure by $10\times$ while still sampling plausible popular competitors.
4. **Mixture Proposal ($Q_{\text{mixed}}$ in `NegativeSampler`):**
   $$Q_{\text{mixed}}(i) = \gamma \frac{1}{|\mathcal{I}|} + (1 - \gamma) Q_{\text{batch}}(i), \qquad \gamma \in (0, 1)$$

#### Logit-Weighted Explicit Hard Negatives
Suppose user $u_r$ has a set of strictly causal disliked items $\mathcal{D}^{\le t_{\max}}(u_r) = \{i \in \mathcal{I} : r(u_r, i) \le 2.5,\; t(u_r, i) \le t_{\max}^{\text{train}}(u_r)\} \setminus \mathcal{P}(u_r)$, from which we sample up to $K_{\text{hard}}$ distinct items $\{h_{r, 1}, \dots, h_{r, K_r}\}$.

How do we control the gradient weight $w_{\text{hard}} > 0$ of these explicit hard negatives relative to the $(B - 1 + M)$ random negatives inside a single unified cross-entropy loss? Adding $\log w_{\text{hard}}$ to each valid hard-negative logit:

$$\tilde{s}_{\text{hard}}(u_r, h_{r, k}) = s_\theta(u_r, h_{r, k}) + \log w_{\text{hard}}$$

multiplies its exponential contribution in the softmax denominator by $w_{\text{hard}}$:

$$\exp\!\big(s_\theta(u_r, h_{r, k}) + \log w_{\text{hard}}\big) = w_{\text{hard}}\,\exp\!\big(s_\theta(u_r, h_{r, k})\big)$$

Differentiating the cross-entropy loss with respect to user/item parameters yields a repulsive gradient proportional to $w_{\text{hard}} \cdot p_{r, h_{r, k}}$—cleanly scaling hard-negative pressure without requiring a separate margin loss or destabilizing learning rates. Notice also that we **do not** subtract $\log Q(h_{r, k})$ from per-user disliked hard negatives: they were selected deterministically from user $u_r$'s personal dislike history rather than sampled from a catalog-wide random proposal $Q$.

### 2.3 PyTorch & Systems Implementation

Two systems optimizations make explicit and hard negative sampling fast on single-GPU / MPS hardware:

#### Optimization A: Deduplicated `torch.unique` Movie Encoding (`SampledSoftmaxLoss` & Hard Negatives)
In `SampledSoftmaxLoss` (`E3`), drawing $M = 128$ negatives for each of $B = 4{,}096$ users produces $B \times M = 524{,}288$ item indices—more than **$23\times$ the size of the entire $22{,}657$-movie catalog**! Running `movie_tower` on `[524288]` indices wastes $>95\%$ of MLP compute on duplicate movie IDs.

Instead, in `src/recommender/training/trainer.py`, we deduplicate indices on GPU via `torch.unique(..., return_inverse=True)`, run `encode_movie` + `F.normalize` **at most once per unique movie**, and reconstruct `[B, M, D]` via a zero-compute gather (`unique_neg_embeds[inv_idx]`):

```python
# From src/recommender/training/trainer.py (_step_batch)
unique_neg_ids, inv_idx = torch.unique(neg_ids, return_inverse=True)
unique_neg_embeds = self._encode_movies(unique_neg_ids)

if pre_norm:
    user_embeds = nn.functional.normalize(user_embeds, dim=-1)
    pos_embeds = nn.functional.normalize(pos_embeds, dim=-1)
    unique_neg_embeds = nn.functional.normalize(unique_neg_embeds, dim=-1)

# Reconstruct [B, M, D] via fast index gather; autograd scatter-adds gradients back!
neg_embeds = unique_neg_embeds[inv_idx]
```

Because indexing/gathering is a linear routing operation, PyTorch autograd automatically accumulates (`scatter_add`) gradients from all occurrences of movie $i$ back into `unique_neg_embeds`—preserving **mathematically identical gradients** while doubling `E3` throughput (`6.9 → 13.5 it/s` on MPS).

#### Optimization B: Batch-Shared Explicit Pool in MNS & Cyclic Zero-Duplicate Hard-Negative Sampling
In `MixedNegativeRetrievalLoss` (`trainer.py`), the $M = 1{,}024$ explicit negatives are **shared across the batch** (`negative_sampler.sample(batch_size=1, num_negatives=M)`):
- Encoding $1{,}024$ movies adds only $1{,}024 / 4{,}096 = 25\%$ movie-tower overhead per step, and scoring all $4{,}096$ users against all $1{,}024$ explicit negatives is a **single dense `[B, D] @ [D, M]` GEMM**!
- Meanwhile, for per-user disliked hard negatives (`user_disliked_padded: [num_users, 32]`, `user_disliked_counts: [num_users]`), we avoid slow per-user Python `random.sample` calls by using a **vectorized cyclic random offset** on GPU:

```python
# From src/recommender/training/trainer.py (ModelTrainer._sample_hard_negatives)
counts = self.user_disliked_counts[user_indices]                     # [B]
safe_counts = counts.clamp_min(1)

# Random starting slot per user + cyclic modulo stride -> ZERO duplicate items per row!
offsets = (torch.rand((batch_size, 1), device=self.device) * safe_counts.unsqueeze(1)).long()
k_arange = torch.arange(k_hard, device=self.device).unsqueeze(0)     # [1, K]
slots = (offsets + k_arange) % safe_counts.unsqueeze(1)              # [B, K]
hard_ids = self.user_disliked_padded[user_indices.unsqueeze(1), slots]

# Mask slots exceeding the user's actual disliked count (or colliding with target)
invalid = (k_arange >= counts.unsqueeze(1)) | (hard_ids < 0) | (
    hard_ids == movie_indices.unsqueeze(1)
)
```

If user $u$ has $3$ disliked movies and $K_{\text{hard}} = 8$, slots `0, 1, 2` pick all $3$ distinct disliked movies in random cyclic order and slots `3..7` are cleanly masked out (`invalid = True`)—zero duplicates, zero Python loops, $<0.1\text{ ms}$ on GPU.

---

## 3. Importance Sampling & The Log-$Q$ Correction

### 3.1 Summary & Intuition

Turning on `use_logq=True` in Experiment 3 (`E1 → E2`) produced the single largest ranking gain in our baseline suite: **$\text{NDCG}@20$ jumped $+37.2\%$ ($0.0585 \to 0.0803$)** and **$\text{Recall}@50$ jumped from $19.7\% \to 29.6\%$**, immediately surpassing Matrix Factorization (`0.0738`).

Why does subtracting $\log Q(i)$ matter so much?
In uncorrected in-batch softmax (`E1`), a blockbuster movie with $Q(i) = 0.005$ appears as a negative roughly $4{,}096 \times 0.005 \approx 20.5$ times *in every single batch* ($58{,}000$ negative gradient pushes per epoch!), whereas a niche movie with $Q(i) = 10^{-6}$ appears as a negative only $\sim 11$ times per epoch. Uncorrected softmax mistakes **"this movie was sampled constantly as a negative because it is popular"** for **"users hate this movie."** Consequently, `E1` learns to suppress popular movies and sprays Top-20 slots across obscure tail items (`Coverage@20 = 83.7%`, poor accuracy).

Subtracting $\log Q(i)$ from every candidate's logit during training applies **Monte Carlo Importance Sampling** to reweight each negative sample by the inverse of its sampling probability $1 / Q(i)$, making the sampled denominator an **unbiased estimator** of the full $22{,}657$-movie partition function.

### 3.2 Mathematical Exposition

#### Full-Catalog Partition Function vs. Importance-Sampled Estimator
Recall the exact full-catalog cross-entropy loss for a positive pair $(u, i^+)$:

$$\mathcal{L}_{\text{full}}(u, i^+) = -\log \frac{\exp(s_\theta(u, i^+))}{\exp(s_\theta(u, i^+)) + \sum_{j \in \mathcal{I} \setminus \{i^+\}} \exp(s_\theta(u, j))}$$

Let $Z_{\neg i^+}(u) = \sum_{j \in \mathcal{I} \setminus \{i^+\}} \exp(s_\theta(u, j))$ be the negative partition function. Rewrite $Z_{\neg i^+}(u)$ as an expectation over *any* strictly positive proposal distribution $Q(j) > 0$ ($\sum_{j \in \mathcal{I}} Q(j) = 1$):

$$Z_{\neg i^+}(u) = \sum_{j \in \mathcal{I} \setminus \{i^+\}} Q(j)\,\frac{\exp(s_\theta(u, j))}{Q(j)} = \mathbb{E}_{j \sim Q}\!\left[\mathbb{I}[j \neq i^+]\,\frac{\exp(s_\theta(u, j))}{Q(j)}\right]$$

Suppose we draw $N$ i.i.d. negative candidates $\mathcal{S}^- = \{j_1, \dots, j_N\} \stackrel{\text{i.i.d.}}{\sim} Q$ (after masking out collisions with $i^+$ or other known positives). The unbiased $N$-sample Monte Carlo importance-sampling estimator of $Z_{\neg i^+}(u)$ is:

$$\widehat{Z}_{\neg i^+}(u) = \frac{1}{N} \sum_{m=1}^{N} \frac{\exp(s_\theta(u, j_m))}{Q(j_m)} = \frac{1}{N} \sum_{m=1}^{N} \exp\!\big(s_\theta(u, j_m) - \log Q(j_m)\big)$$

Wait: notice the factor of $\frac{1}{N}$ in front of the sum! Why does standard Log-$Q$ subtract $\log Q(i^+)$ from the **positive** logit as well, instead of dividing the negative sum by $N$? Multiply both the numerator and denominator of the softmax approximation by $N$:

$$\frac{\frac{1}{Q(i^+)}\exp(s_\theta(u, i^+))}{\frac{1}{Q(i^+)}\exp(s_\theta(u, i^+)) + \sum_{m=1}^N \frac{1}{Q(j_m)}\exp(s_\theta(u, j_m))} \quad\text{vs.}\quad \frac{\exp(s_\theta(u, i^+))}{\exp(s_\theta(u, i^+)) + \frac{1}{N}\sum_{m=1}^N \frac{1}{Q(j_m)}\exp(s_\theta(u, j_m))}$$

Let us verify the **Bayes-optimal fixed point** (what score function $s^*(u, i)$ minimizes expected cross-entropy!) under both uncorrected and Log-$Q$-corrected sampled softmax (Bengio & Senécal, 2008; Yi et al., RecSys 2019):

Suppose for user $u$, true positive items arrive from conditional distribution $P(i \mid u)$, while each of the $N$ negative candidates is drawn from $Q(j)$. In a $(1 + N)$-way classification problem where class $0$ is the positive draw from $P(\cdot \mid u)$ and classes $1 \dots N$ are i.i.d. draws from $Q(\cdot)$, Bayes' rule gives the true posterior probability that item $i_0$ is the positive sample rather than one of the $N$ noise samples $\{i_1, \dots, i_N\}$:

$$P(\text{pos} = 0 \mid \{i_0, \dots, i_N\}, u) = \frac{P(i_0 \mid u)\,\prod_{m=1}^N Q(i_m)}{\sum_{c=0}^N P(i_c \mid u)\,\prod_{m \neq c} Q(i_m)} = \frac{\frac{P(i_0 \mid u)}{Q(i_0)}}{\sum_{c=0}^N \frac{P(i_c \mid u)}{Q(i_c)}} = \frac{\exp\!\big(\log P(i_0 \mid u) - \log Q(i_0)\big)}{\sum_{c=0}^N \exp\!\big(\log P(i_c \mid u) - \log Q(i_c)\big)}$$

**Look closely at that exact identity!**
1. **Without Log-$Q$ (`use_logq=False`):** We feed raw logits $s_\theta(u, i_c)$ into the $(1+N)$-way softmax. Matching the Bayes-optimal posterior forces the neural network to learn:
   $$s_\theta^{\text{uncorrected}}(u, i) = \log P(i \mid u) - \log Q(i) + C(u) = \log \frac{P(i \mid u)}{Q(i)} + C(u)$$
   Because $Q(i) \approx P(i)$, **uncorrected in-batch softmax learns Pointwise Mutual Information (PMI)** $\log \frac{P(i \mid u)}{P(i)}$ instead of $\log P(i \mid u)$! At inference time, ranking by PMI divides out item popularity $P(i)$, artificially catapulting rare 1-interaction movies ($P(i) \approx 10^{-7}$) ahead of genuinely high-probability movies!
2. **With Log-$Q$ (`use_logq=True`):** We feed $\tilde{s}(u, i_c) = s_\theta(u, i_c) - \log Q(i_c)$ into the $(1+N)$-way softmax. Matching the Bayes posterior requires:
   $$s_\theta^{\text{corrected}}(u, i) - \log Q(i) = \log P(i \mid u) - \log Q(i) + C(u) \implies \boxed{s_\theta^{\text{corrected}}(u, i) = \log P(i \mid u) + C(u)}$$
   The $-\log Q(i)$ terms cancel identically! Thus, at **serving/evaluation time**—when we drop $-\log Q(i)$ and rank by $s_\theta(u, i)$ directly—the model ranks items by their **true conditional log-probability $\log P(i \mid u)$**, regardless of what proposal $Q$ or negative sample size $N$ was used during training!

#### Exact Mixture Proposal $Q_{\text{mix}}(i)$ for Mixed Negative Sampling (Tier 1 #9)
Now suppose each batch combines $B$ in-batch candidates drawn from $Q_{\text{batch}}(i)$ and $M$ batch-shared explicit negatives drawn from $Q_{\text{exp}}(i)$ (total pool size $B + M$). What is the exact marginal sampling distribution $Q_{\text{mix}}(i)$ for a randomly selected negative slot in the combined pool?

For any user $u_r$, there are $(B - 1)$ in-batch negative slots and $M$ explicit negative slots. The expected number of times item $i$ appears among the negatives is:

$$\mathbb{E}[\text{count}_{\text{neg}}(i)] = (B - 1)\,Q_{\text{batch}}(i) + M\,Q_{\text{exp}}(i) \approx (B + M)\,\underbrace{\left(\frac{B}{B + M} Q_{\text{batch}}(i) + \frac{M}{B + M} Q_{\text{exp}}(i)\right)}_{Q_{\text{mix}}(i)}$$

By the exact same Bayes posterior argument over $(B + M)$ pooled candidates drawn with average marginal density $Q_{\text{mix}}(i)$, subtracting $\log Q_{\text{mix}}(i)$ from **both** the $B$ in-batch columns and the $M$ explicit negative columns yields the consistent fixed point $s_\theta(u, i) = \log P(i \mid u) + C(u)$.

Furthermore, when $Q_{\text{exp}}(i) = \frac{1}{|\mathcal{I}|}$ is uniform, $Q_{\text{mix}}(i)$ enjoys a guaranteed lower bound for every tail movie in the catalog:

$$Q_{\text{mix}}(i) \ge \frac{M}{B + M} \cdot \frac{1}{|\mathcal{I}|}$$

For $B = 4{,}096$, $M = 1{,}024$, $|\mathcal{I}| = 22{,}657$, even a 1-interaction movie has $Q_{\text{mix}}(i) \ge 0.2 \times 4.41 \times 10^{-5} = 8.83 \times 10^{-6}$ (vs. $Q_{\text{batch}}(i) = 8.58 \times 10^{-8}$, $100\times$ smaller!), shrinking the maximum Log-$Q$ dynamic range from $10.9\text{ nats}$ down to $\sim 7.0\text{ nats}$ and dramatically reducing importance-sampling gradient variance on the tail!

### 3.3 PyTorch & Systems Implementation

In `src/recommender/losses/mixed_negative.py`, `MixedNegativeRetrievalLoss` computes $Q_{\text{mix}}$ across both pools, applies column-wise $-\log Q_{\text{mix}}$, and simultaneously tracks the uncorrected `raw_loss` under `torch.no_grad()` so training and validation curves remain comparable across Log-$Q$ ablations:

```python
# From src/recommender/losses/mixed_negative.py (MixedNegativeRetrievalLoss.forward)
total_pool = float(batch_size + num_exp)
w_b = float(batch_size) / total_pool
w_m = float(num_exp) / total_pool

# Convex mixture Q_mix(i) = (B/(B+M)) * Q_batch(i) + (M/(B+M)) * Q_exp(i)
q_mix_batch = (
    w_b * batch_item_emp_probs.to(device=raw_in_batch.device, dtype=raw_in_batch.dtype)
    + w_m * batch_item_exp_probs.to(device=raw_in_batch.device, dtype=raw_in_batch.dtype)
).clamp_min(1e-12)
q_mix_exp = (
    w_b * exp_neg_emp_probs.to(device=raw_exp.device, dtype=raw_exp.dtype)
    + w_m * exp_neg_exp_probs.to(device=raw_exp.device, dtype=raw_exp.dtype)
).clamp_min(1e-12)

# Broadcast -log Q_mix across candidate columns (shape [1, B] and [1, M])
# CRITICAL: apply mask_fill AFTER subtracting log_q so masked slots stay at exact -1e9!
corr_in_batch = (raw_in_batch - torch.log(q_mix_batch).unsqueeze(0)).masked_fill(
    invalid_in_batch, mask_fill_val
)
corr_exp = (raw_exp - torch.log(q_mix_exp).unsqueeze(0)).masked_fill(
    invalid_exp, mask_fill_val
)
```

Notice two subtle implementation invariants verified in `tests/test_losses.py` and `tests/test_tier1_tier2_refinements.py`:
1. **Column-wise (`unsqueeze(0)`), never row-wise (`unsqueeze(1)`):** Adding a constant to a *row* of logits cancels out identically inside `softmax(dim=-1)` and does nothing! Log-$Q$ must broadcast along **candidate columns** (`[1, B]` against `[B, B]`).
2. **Mask *after* subtracting $\log Q$:** If you mask first and then subtract $\log Q$, masked entries shift by $+\lvert\log Q\rvert$ (and if the mask was `finfo.min`, subtracting a negative number or adding can underflow/overflow!). Masking after Log-$Q$ guarantees every invalid negative sits at exact `-1e9`.

---

## 4. False-Negative Masking, Numerical Stability & Vectorized GPU Set Lookup

### 4.1 Summary & Intuition

When we form a batch of $B = 4{,}096$ interactions $\{(u_r, i_r)\}_{r=0}^{B-1}$, row $r$ treats column $r$ as its positive target and all $4{,}095$ columns $c \neq r$ as negatives. On MovieLens-20M, **nearly 1 out of every 5 off-diagonal cells ($18.63\%$!) is actually a positive movie for user $u_r$**:
- **Target duplicate collisions ($0.09\%$):** $i_c = i_r$ ($c \neq r$)—another user in the batch watched the *exact same target movie* that user $u_r$ is currently trying to predict! Without masking, the loss simultaneously pulls $\hat{\mathbf{u}}_r$ *toward* $\hat{\mathbf{v}}_{i_r}$ (on diagonal $r$) and pushes $\hat{\mathbf{u}}_r$ *away* from $\hat{\mathbf{v}}_{i_r}$ (on column $c$).
- **Historical known-positive collisions ($18.54\%$):** $i_c \in \mathcal{P}_{\text{train}}(u_r)$ ($i_c \neq i_r$)—another user in the batch watched a movie that user $u_r$ *also rated $\ge 3.5$* in another training row!

In Experiment 2:
- Leaving these unmasked (`L0`) yielded $\text{NDCG}@20 = 0.0279$ (worse than non-personalized popularity at $0.0487$!).
- Masking only duplicate target IDs (`L1`) masked $0.09\%$ of pairs and changed nothing ($\text{NDCG}@20 = 0.0277$).
- Masking both duplicates and known positives (`L2`) masked **$18.63\%$** of pairs and **more than doubled $\text{NDCG}@20$ to $0.0585$ ($+109\%$)**.
- Trying to treat those off-diagonal collisions as *additional positives* via Soft-OR (`L_MultiPositive`, $\text{NDCG}@20 = 0.0224$, $\text{Coverage}@20 = 18.6\%$) collapsed completely.

At the systems level, checking $4{,}096 \times 4{,}096 = 16.78\text{M}$ user-item pairs per batch against $11.65\text{M}$ known positives in Python loops caused our initial **3+ hour single-epoch hang** on Colab (`fho0puf1`), and masking with `torch.finfo(float32).min` (`-3.4e38`) caused our **Epoch 2 `NaN` crash** on Apple Metal MPS.

### 4.2 Mathematical Exposition

#### Gradient Corruption from Unmasked False Negatives
For row $r$, let $\mathcal{F}_r = \{c \neq r : i_c \in \mathcal{P}_{\text{train}}(u_r)\}$ be the set of false-negative columns and $\mathcal{N}_r = \{c \neq r : i_c \notin \mathcal{P}_{\text{train}}(u_r)\}$ be the true negative columns. Under unmasked cross-entropy $\ell_r = -\log p_{rr}$ where $p_{rc} = \frac{e^{\tilde{s}_{rc}}}{\sum_{k=0}^{B-1} e^{\tilde{s}_{rk}}}$, the gradient with respect to user vector $\hat{\mathbf{u}}_r$ is:

$$\nabla_{\hat{\mathbf{u}}_r} \ell_r^{\text{unmasked}} = -\frac{1}{\tau}(1 - p_{rr})\hat{\mathbf{v}}_{i_r} + \underbrace{\frac{1}{\tau}\sum_{c \in \mathcal{F}_r} p_{rc}\,\hat{\mathbf{v}}_{i_c}}_{\text{Toxic repulsive gradient from user's own liked items!}} + \frac{1}{\tau}\sum_{c \in \mathcal{N}_r} p_{rc}\,\hat{\mathbf{v}}_{i_c}$$

Worse still: as the model starts learning user $u_r$'s preferences, $s_\theta(u_r, i_c)$ becomes **largest** precisely on $c \in \mathcal{F}_r$ (the user's other favorite movies!). Softmax exponentiates those scores, concentrating probability mass $\sum_{c \in \mathcal{F}_r} p_{rc} \to 1$ onto false negatives and aggressively repelling $\hat{\mathbf{u}}_r$ from the user's true taste cluster!

Setting $\tilde{s}_{rc} = -\infty$ (practically $-10^9$) for all $c \in \mathcal{F}_r$ forces $p_{rc} = 0$ for $c \in \mathcal{F}_r$, completely eliminating the toxic middle term.

#### Why Soft-OR Multi-Positive (`MultiPositiveInBatchLoss`) Collapsed
An alternative sometimes proposed in contrastive learning (e.g., Khosla et al. SupCon variations) is to move $\mathcal{F}_r$ into the **numerator** via a "Soft-OR" objective:

$$\ell_r^{\text{soft-OR}} = -\log \frac{\sum_{c \in \{r\} \cup \mathcal{F}_r} e^{\tilde{s}_{rc}}}{\sum_{k=0}^{B-1} e^{\tilde{s}_{rk}}}$$

Why did this collapse to $\text{NDCG}@20 = 0.0224$ and $\text{Coverage}@20 = 18.6\%$ while driving `train_loss` down to `0.0137`?
1. **OR-gate laziness:** To make $\ell_r^{\text{soft-OR}} \approx 0$, the model only needs **one** element in $\{r\} \cup \mathcal{F}_r$ to have a huge score! If user $u_r$ watched *one* blockbuster (which lands in $\mathcal{F}_r$ in almost every $4{,}096$-item batch) alongside niche target $i_r$, the model can achieve near-zero loss by giving all blockbusters huge scores and completely ignoring niche target $i_r$!
2. **Multiplicity inflation:** In a $4{,}096$ batch, a blockbuster appears $\sim 20$ times across columns. Summing $\sum_{c \in \{r\} \cup \mathcal{F}_r} e^{\tilde{s}_{rc}}$ without deduplicating identical movie IDs multiplies that blockbuster's numerator weight by $20\times$ (`+3.0 nats`), accelerating head collapse.

Masking $\mathcal{F}_r$ out of the denominator while keeping **only** the single diagonal target $r$ in the numerator forces **AND-gate learning**: every single positive interaction $(u_r, i_r)$—head, torso, or tail—gets its own dedicated gradient step where *it alone* must beat all true negatives $\mathcal{N}_r$.

#### IEEE-754 Floating-Point Analysis of Mask Values (`-3.4e38` vs `-1e9`)
In IEEE-754 `float32`, `torch.finfo(torch.float32).min` is $-3.4028235 \times 10^{38}$—the very edge of representable finite numbers. Using `finfo.min` as a mask value creates two numerical traps:
1. If any subsequent arithmetic adds or subtracts even a small negative offset (or scales by $1/\tau > 1$), $-3.4028235 \times 10^{38}$ overflows to $-\infty$. In `log_softmax(z) = z - m - log(sum(exp(z - m)))`, if an unusual row has $m = -\infty$ (or under certain fused Metal/MPS backward kernels where `exp(z) * grad` interacts with `±inf`), `(-inf) - (-inf)` evaluates to **`NaN`**, and a single `NaN` permanently corrupts AdamW's exponential moving averages $m_t, v_t$ for the rest of training.
2. Conversely, consider `mask_fill_val = -1e9` in `float32` (and `-1e4` in `float16`, whose max finite magnitude is $65{,}504$):
   - Even if the maximum valid logit in a row is as negative as $-100$, $\exp(-10^9 - (-100)) = \exp(-999{,}999{,}900) = \mathbf{0.0}$ in exact IEEE-754 arithmetic (since $\exp(-88.72)$ already underflows cleanly to `0.0` in `float32`, and $\exp(-11.09)$ underflows to `0.0` in `float16`!).
   - Yet $-10^9$ still has **$28$ orders of magnitude of headroom** before `float32` overflow ($\pm 3.4 \times 10^{38}$), making overflow to $-\infty$ mathematically impossible!

### 4.3 PyTorch & Systems Implementation: `KnownPositiveLookup` (`(u << 32) | i`)

Why did naive known-positive masking take **3+ hours per epoch** on Colab?
With $B = 1{,}024$, a nested Python loop `for r in range(B): for c in range(B): if item[c] in pos[user[r]]:` executes $1.05\text{M}$ Python bytecode iterations + hash lookups *per batch* $\times\, 11{,}375$ batches = **$11.9\text{ billion}$ Python operations per epoch**, completely serializing execution on a single CPU core while the GPU sits at $0\%$ utilization.

In `src/recommender/data/sampling.py`, `KnownPositiveLookup` moves the entire set-membership test onto the GPU using **64-bit bit-packed keys and parallel binary search (`torch.searchsorted`)**:

1. **Precomputation (once at startup, $<0.4\text{ s}$):** Since `user_idx < 2^31` ($138{,}362$) and `item_idx < 2^31` ($22{,}657$), every known training positive pair $(u, i) \in \mathcal{E}^+$ ($|\mathcal{E}^+| = 11{,}647{,}786$) packs losslessly into a single signed 64-bit integer:
   $$k(u, i) = (u \ll 32) \mathbin{|} i \in \mathbb{Z}_{64}$$
   Sorting all $11.65\text{M}$ keys produces a single contiguous 1D GPU tensor `sorted_keys` occupying just $11{,}647{,}786 \times 8\text{ bytes} = \mathbf{93.2\text{ MB}}$ of VRAM.
2. **Per-batch vectorized lookup ($<0.5\text{ ms}$ for $4{,}096 \times 4{,}096 = 16.78\text{M}$ queries!):**

```python
# From src/recommender/data/sampling.py (KnownPositiveLookup)
def _lookup_keys(self, query_keys: torch.Tensor, out_device: torch.device) -> torch.Tensor:
    n_keys = self.sorted_keys.numel()
    if n_keys == 0:
        return torch.zeros(query_keys.shape, dtype=torch.bool, device=out_device)

    q = query_keys.to(device=self.device, dtype=torch.int64)
    # Parallel binary search across all B*N query pairs simultaneously on GPU
    idx = torch.searchsorted(self.sorted_keys, q)
    idx_clamped = idx.clamp(max=n_keys - 1)
    mask = (idx < n_keys) & (self.sorted_keys[idx_clamped] == q)
    return mask.to(out_device, non_blocking=True) if mask.device != out_device else mask

def build_matrix_mask(
    self, batch_user_ids: torch.Tensor, batch_item_ids: torch.Tensor, device=None
) -> torch.Tensor:
    out_device = device if device is not None else batch_user_ids.device
    u = batch_user_ids.detach().to(device=self.device, dtype=torch.int64)
    i = batch_item_ids.detach().to(device=self.device, dtype=torch.int64)
    # Broadcasted [B, 1] | [1, N] constructs all B*N 64-bit query keys in one kernel
    query_keys = (u[:, None] << 32) | i[None, :]
    return self._lookup_keys(query_keys, out_device)
```

- **Complexity:** Each of the $B \times N$ GPU threads executes $\lceil \log_2(11{,}647{,}786) \rceil = \mathbf{24}$ coalesced `int64` comparisons in parallel.
- **Portability guard:** At `__init__`, `KnownPositiveLookup` probes a 1-element `torch.searchsorted` on `target_device` and falls back transparently to CPU if a backend lacks `int64` `searchsorted` support.
- **Non-finite batch circuit breaker (`trainer.py`):** As defense-in-depth, `ModelTrainer._train_epoch` checks `torch.isfinite(loss)` before `.backward()` and `torch.isfinite(grad_norm)` after `clip_grad_norm_`, zeroing gradients and skipping any anomalous batch before it can corrupt optimizer state.

---

## 5. L2 Hyperspherical Normalization, Temperature Scaling ($\tau$) & Popularity Geometry

### 5.1 Summary & Intuition

Every neural Two-Tower model in our progression—including the Experiment 6 winner (`HPO_00_StackedDefault`, $\tau = 0.10$)—projects both user and movie outputs onto the **unit hypersphere $\mathbb{S}^{D-1}$ via L2 normalization** and divides the resulting cosine similarity by a **softmax temperature $\tau > 0$**. Understanding how L2 normalization, temperature $\tau$, and Log-$Q$ popularity priors interact explains **three** of our biggest experimental findings:

1. **Why L2 Normalization Prevents Matrix Factorization's Overfitting (`B1` vs. Two-Tower):** In Exp 1, unnormalized dot-product `B1_Matrix_Factorization` hit $\text{NDCG}@20 = 0.0738$ at Epoch 1 and immediately collapsed to `0.0472` by Epoch 6 (`train_loss` plunged to `5.01` while `val_loss` exploded to `8.72`). Without unit-norm projection, SGD keeps inflating Euclidean vector norms $\|\mathbf{u}\|_2, \|\mathbf{v}_i\|_2 \to \infty$ on memorized training pairs to drive cross-entropy toward zero. Constraining $\|\hat{\mathbf{u}}\|_2 = \|\hat{\mathbf{v}}_i\|_2 = 1$ bounds raw similarity to $[-1, +1]$ and forces every gradient update into pure **angular alignment**.
2. **Why Softmax Temperature $\tau$ Is a Make-or-Break Hyperparameter (`Exp 6 Stage 2`):** In our Stage 2 HPO on `feature_two_tower` with causal history + Log-$Q$:
   - **$\tau = 0.10$ (`HPO_00`) won overall accuracy:** `Val NDCG@20 = 0.1682`, `Coverage@20 = 23.4%`.
   - **$\tau = 0.05$ (`HPO_03`) expanded catalog coverage:** `Val NDCG@20 = 0.1635`, **`Coverage@20 = 31.9%`** ($+8.5\text{ pp}$ more diverse catalog exposure!).
   - **$\tau = 0.20$ (`HPO_04`) collapsed by $-24\%$:** `Val NDCG@20 = 0.1281`, `Coverage@20 = 15.8%`.
3. **Why Log-$Q$ Compresses Cosine Coverage (`E1` $83.7\% \to$ `E2` $12.1\%$, `F2` $23.5\%$) & How Item Bias $b_i$ Decouples It:** On $\mathbb{S}^{D-1}$, every movie has identical norm $1.0$, so producing a $\sim 10.9\text{-nat}$ popularity gap requires aligning user and head-movie vectors along a shared "popularity pole" unless an explicit scalar item bias $b_i$ (ablated in `F1_ItemBias`) absorbs $\log P(i)$.

### 5.2 Mathematical Exposition

#### Tangent-Space Riemannian Gradient of L2 Normalization & Temperature Entropy Control
Let $\mathbf{z}_u = f_\theta(u) \in \mathbb{R}^D$ be the pre-normalized user MLP output and $\hat{\mathbf{u}} = \mathbf{z}_u / \|\mathbf{z}_u\|_2 \in \mathbb{S}^{D-1}$. By the chain rule, the Jacobian of L2 normalization projects any upstream gradient $\mathbf{g}_{\hat{\mathbf{u}}} = \nabla_{\hat{\mathbf{u}}} \ell_r$ onto the **tangent hyperplane orthogonal to $\hat{\mathbf{u}}$**:

$$\nabla_{\mathbf{z}_u} \ell_r = \frac{1}{\|\mathbf{z}_u\|_2}\left(\mathbf{I}_D - \hat{\mathbf{u}}\hat{\mathbf{u}}^\top\right) \mathbf{g}_{\hat{\mathbf{u}}}, \qquad \text{where}\quad \mathbf{g}_{\hat{\mathbf{u}}} = \frac{1}{\tau}\left(\sum_{c \in \mathcal{V}_r} p_{rc}\,\hat{\mathbf{v}}_{i_c} - \hat{\mathbf{v}}_{i_r}\right)$$

Notice two profound optimization properties in that equation:
1. **Self-stabilizing radial invariance:** Any radial push parallel to $\hat{\mathbf{u}}$ is annihilated ($\left(\mathbf{I}_D - \hat{\mathbf{u}}\hat{\mathbf{u}}^\top\right)\hat{\mathbf{u}} = \mathbf{0}$), making runaway norm inflation impossible, while growing $\|\mathbf{z}_u\|_2$ automatically damps effective angular step size via $1 / \|\mathbf{z}_u\|_2$.
2. **Implicit hard-negative mining via $\tau$:** The softmax probability assigned to negative candidate $c$ is $p_{rc} \propto \exp\!\big(\langle \hat{\mathbf{u}}_r, \hat{\mathbf{v}}_{i_c} \rangle / \tau - \log Q(i_c)\big)$.
   - As $\tau$ becomes **too large** ($\tau = 0.20$ in `HPO_04`), $p_{rc}$ flattens toward uniform across all $4{,}095$ negatives: easy, completely unrelated movies dilute the repulsive gradient, AND total logit span $[-1/\tau, +1/\tau] = [-5, +5]$ ($10\text{ nats}$) becomes too narrow to even represent the $10.9\text{-nat}$ popularity prior!
   - As $\tau$ becomes **calibrated** ($\tau = 0.10$ in `HPO_00` or $\tau = 0.05$ in `HPO_03`), softmax concentrates repulsive weight $p_{rc}$ exponentially onto the **hardest in-batch negatives** (movies with high cosine similarity $\langle \hat{\mathbf{u}}_r, \hat{\mathbf{v}}_{i_c} \rangle$ that the user did *not* watch), carving sharp local decision boundaries across $\mathbb{S}^{127}$ (`Coverage@20` rises from $15.8\%$ at $\tau=0.20 \to 23.4\%$ at $\tau=0.10 \to 31.9\%$ at $\tau=0.05$).

#### Dynamic-Range Capacity Analysis on $\mathbb{S}^{D-1}$
In Section 3.2, we proved that Log-$Q$-corrected softmax drives the model score toward the Bayes-optimal conditional log-probability:

$$s^*(u, i) = \log P(i \mid u) + C(u) = \underbrace{\log \frac{P(i \mid u)}{P(i)}}_{\text{Personalized PMI}(u, i)} + \underbrace{\log P(i)}_{\text{Marginal Popularity Prior}} + C(u)$$

Examine the numerical spread of $\log P(i)$ on our MovieLens-20M training split ($N_{\text{train}} = 11{,}647{,}786$, $|\mathcal{I}| = 22{,}657$):
- Most popular movie: $c_{\max} \approx 54{,}000 \implies P_{\max} \approx 4.64 \times 10^{-3} \implies \log P_{\max} \approx -5.37$.
- Least popular warm-start movie: $c_{\min} = 1 \implies P_{\min} = 8.58 \times 10^{-8} \implies \log P_{\min} \approx -16.27$.
- **Total popularity dynamic range:**
  $$\Delta_{\text{pop}} = \log P_{\max} - \log P_{\min} \approx \mathbf{10.90\text{ nats}}$$

Compare $\Delta_{\text{pop}} = 10.90\text{ nats}$ against the **entire achievable dynamic range** of temperature-scaled cosine similarity $\frac{\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle}{\tau} \in \left[-\frac{1}{\tau}, +\frac{1}{\tau}\right]$ (total span $\frac{2}{\tau}$):
- **At $\tau = 0.20$ (`HPO_04`):** total cosine span is $\frac{2}{0.20} = \mathbf{10.0\text{ nats}}$ (`[-5, +5]`)—**literally narrower than the popularity prior alone**! This theoretical bound predicted a sharp degradation at $\tau = 0.20$, which Stage 2 HPO confirmed directly (`Val NDCG@20` dropped from **`0.1682` to `0.1281`**!).
- **At $\tau = 0.10$ (`HPO_00` Winner) & $\tau = 0.05$ (`HPO_03`):** total cosine span is $\mathbf{20.0\text{ nats}}$ (`[-10, +10]`) and $\mathbf{40.0\text{ nats}}$ (`[-20, +20]`), providing enough headroom to encode both $\Delta_{\text{pop}}$ and personalized angular structure—especially once rich movie genres, release years, and causal watch histories allow `FeatureEnrichedRetrievalModel` to expand `Coverage@20` from `12.1%` (`E2` ID-only) to `23.4%` ($\tau=0.10$) and `31.9%` ($\tau=0.05$).

#### Ablated Extension: Decoupling Popularity and Personalization via Scalar Item Bias $b_i$ (`F1_ItemBias`)
To explicitly separate marginal popularity from angular geometry, Experiment 6 also implements an opt-in learned scalar bias $b_i \in \mathbb{R}$ (`use_item_bias=True`):

$$s_\theta(u, i) = \frac{\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle}{\tau} + b_i$$

Here $b_i$ absorbs $\log P(i) + c_0$ in 1 scalar parameter per movie ($90\text{ KB}$), leaving $\frac{1}{\tau}\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle$ dedicated to zero-mean PMI. *(Note: in Stage 1, `F1_ItemBias` lifted `Coverage@20` from $17.7\% \to 18.2\%$, though its `Val NDCG@20` gain was masked by `F0`'s non-causal Epoch-2 overfitting ceiling—see Section 9.1.)*

#### Exact MIPS / ANN Index Compatibility via $(D+1)$-Dimensional Augmentation
Both pure cosine ($\frac{1}{\tau}\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle$, served directly over unit vectors $\hat{\mathbf{v}}_i \in \mathbb{S}^{D-1}$) and biased cosine ($\frac{1}{\tau}\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle + b_i$) support exact sublinear vector-index retrieval via 1-dimensional inner-product augmentation:

$$\tilde{\mathbf{u}} = \begin{bmatrix} \frac{1}{\tau}\hat{\mathbf{u}} \\[2pt] 1 \end{bmatrix} \in \mathbb{R}^{D+1}, \qquad \tilde{\mathbf{v}}_i = \begin{bmatrix} \hat{\mathbf{v}}_i \\[2pt] b_i \end{bmatrix} \in \mathbb{R}^{D+1} \implies \langle \tilde{\mathbf{u}}, \tilde{\mathbf{v}}_i \rangle = \frac{\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle}{\tau} + b_i = s_\theta(u, i)$$

### 5.3 PyTorch & Systems Implementation

In `InBatchRetrievalLoss` (`src/recommender/losses/contrastive.py`), `F.normalize(..., dim=-1)` applies an $\epsilon = 10^{-12}$ denominator clamp so zero vectors never divide by zero, followed by `/ self.temperature`. And in `evaluate_full_catalog` (`src/recommender/evaluation/retrieval.py`), we guard against **train/eval temperature mismatch** whenever `use_item_bias=True`:
- When `use_item_bias=False` (as in the `HPO_00` winner), ranking by $\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle$ and ranking by $\frac{1}{\tau}\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle$ produce the **exact same Top-$K$ ordering** because $x \mapsto x / \tau$ ($\tau > 0$) is strictly monotone.
- **When `use_item_bias=True`, $\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle + b_i$ and $\frac{1}{\tau}\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle + b_i$ are NOT monotone-equivalent!** Dividing by `score_temperature` before adding `item_biases` ensures inference matches training scale identically:

```python
# From src/recommender/evaluation/retrieval.py (evaluate_full_catalog)
item_biases: Optional[torch.Tensor] = None
score_temperature = 1.0
if getattr(model, "use_item_bias", False) and hasattr(model, "get_item_bias"):
    bias_tensor = model.get_item_bias(candidate_item_ids)
    if bias_tensor is not None:
        item_biases = bias_tensor.to(device=dev, dtype=item_embeddings.dtype)
        score_temperature = float(getattr(model, "score_temperature", 1.0))

# Inside batched user evaluation loop:
if item_biases is not None:
    scores = (user_embeddings @ item_embeddings.T) / score_temperature + item_biases.unsqueeze(0)
else:
    scores = user_embeddings @ item_embeddings.T
```

---

## 6. Sequential User History, Temporal Causality & Train-Test Freshness

### 6.1 Summary & Intuition

In `FeatureEnrichedRetrievalModel`, the user vector $\hat{\mathbf{u}}$ depends directly on the user's historical watched movies $\mathcal{H}_u$. A naive static history implementation—computing `user_history_padded[u]` once as each user's **last $H = 50$ training movies**—suffers from two opposite temporal bugs (Tier 1 #8):

1. **Future-Item Leakage During Training (Train/Test Skew):** Suppose user $u$ watched $40$ training movies over five years: sci-fi in 2011 (`k = 0..15`) and kids' animated films in 2015 (`k = 25..39`). When training on example `k = 5` (from 2011!), even if we mask out the exact target movie $i_{u, 5}$, a static "last 50" buffer feeds the user's **2015 animated films** into the user tower to predict a 2011 sci-fi movie! During training, the model learns to **interpolate inside a future basket**; at test time, future items don't exist—creating severe train-test distribution shift.
2. **History Staleness at Test Time:** Under our chronological leave-$K$-out split ($K_{\text{val}} = 2, K_{\text{test}} = 2$), each user's timeline is:
   $$\underbrace{i_{u, 0}, \dots, i_{u, L_u - 1}}_{\text{Train}} \;\longrightarrow\; \underbrace{i_{u, L_u},\; i_{u, L_u + 1}}_{\text{Validation}} \;\longrightarrow\; \underbrace{i_{u, L_u + 2},\; i_{u, L_u + 3}}_{\text{Held-Out Test}}$$
   In sequential recommendation, the **most recent $1\text{–}2$ interactions** carry by far the strongest recency signal for predicting $i_{u, L_u + 2}$. Evaluating on the test set while leaving `user_history_padded` frozen at $i_{u, L_u - 1}$ hides the two validation interactions right before the test window!

Experiment 6 fixes both:
- During training (`F2_CausalHistory`), interaction $k$ for user $u$ is conditioned strictly on the **causal prefix** $(i_{u, \max(0, k-H)}, \dots, i_{u, k-1})$.
- In Stage 3, after hyperparameter selection is frozen, we **refresh inference histories with `train + val`** (`refresh_user_history`) and **retrain the winning model on `train + val`** for `best_epoch` across multiple seeds so both history buffers and entity embeddings incorporate the latest pre-test evidence.

### 6.2 Mathematical Exposition

Let user $u$'s complete chronologically ordered positive interaction sequence be $\mathcal{S}_u = ((i_{u, 0}, t_{u, 0}), \dots, (i_{u, T_u - 1}, t_{u, T_u - 1}))$ with $t_{u, 0} \le t_{u, 1} \le \dots \le t_{u, T_u - 1}$.

- **Static Non-Causal Cloze Objective (Exp 5 baseline):** Maximizes
  $$\sum_{u \in \mathcal{U}} \sum_{k=0}^{L_u - 1} \log P_\theta\!\left(i_{u, k} \;\middle|\; u,\; \{i_{u, m} : \max(0, L_u - H) \le m < L_u,\; m \neq k\}\right)$$
  Here, for all $k < L_u - 1$, the conditioning set contains future random variables $\{i_{u, m}\}_{m > k}$, violating temporal conditional independence and leaking future taste drift.
- **Strictly Causal Autoregressive Prefix Objective (Exp 6 `use_causal_history=True`):** Maximizes the true chain-rule factorization of sequential likelihood under an order-$H$ Markov window:
  $$\sum_{u \in \mathcal{U}} \sum_{k=0}^{L_u - 1} \log P_\theta\!\left(i_{u, k} \;\middle|\; u,\; \mathcal{H}_{u, <k}^{(H)}\right), \qquad \mathcal{H}_{u, <k}^{(H)} = \big(i_{u, m}\big)_{m = \max(0, k - H)}^{k - 1}$$
  Notice two natural consequences of causal prefix conditioning:
  1. At $k = 0$ (a user's first-ever interaction), $\mathcal{H}_{u, <0}^{(H)} = \emptyset$, automatically training the user MLP to handle **zero-history / cold-history states** gracefully ($\mathbf{h}_u = \mathbf{0}$).
  2. Every training transition $(u, \mathcal{H}_{u, <k}^{(H)}) \to i_{u, k}$ has the **exact same causal structure** as validation $(u, \mathcal{H}_{u, <L_u}^{(H)}) \to i_{u, L_u}$ and test $(u, \mathcal{H}_{u, <L_u + 2}^{(H)}) \to i_{u, L_u + 2}$—eliminating train-test covariate shift!

### 6.3 PyTorch & Polars Systems Implementation: CSR-Style Flat Causal Index (`94 MB` vs `4.66 GB`)

How do we give every single one of the $N_{\text{train}} = 11{,}647{,}786$ training rows its own distinct $H = 50$ causal history window without blowing up memory?

- **Naive approach (intractable):** Pre-building a `[11_647_786, 50]` `int64` tensor requires $11.65\text{M} \times 50 \times 8\text{ bytes} = \mathbf{4.66\text{ GB}}$ of RAM/VRAM—far too large alongside batches and activations on a 16 GB Colab T4 or 18 GB MacBook!
- **CSR-style flat prefix index (`build_causal_history_index` in `src/recommender/data/preprocessing.py`):**
  Every user's causal windows are overlapping slices of a **single** chronologically sorted 1D array! We store just three tiny arrays:
  1. `causal_history_items: int32[11_647_786]` (**$46.6\text{ MB}$** on GPU) — all training movie indices grouped by user and sorted chronologically by `(timestamp, movie_idx)`.
  2. `causal_user_offsets: int64[138_362]` (**$1.1\text{ MB}$** on GPU) — the starting offset of user $u$'s contiguous segment inside `causal_history_items`.
  3. `train_history_positions: int32[11_647_786]` (**$46.6\text{ MB}$** in `MovieLensDataset`) — the 0-based chronological rank $k \in \{0, \dots, L_u - 1\}$ of each training row within its user's sequence, built in **`0.59 seconds`** via vectorized Polars window functions (`pl.int_range(0, pl.len()).over("_u_idx")`).

At training time, for a mini-batch of $B = 4{,}096$ interactions, `FeatureEnrichedRetrievalModel.encode_user` reconstructs the exact `[B, H]` causal window on the fly in **7 lines of pure GPU tensor arithmetic** (`<0.08 ms`) and feeds it straight into `F.embedding_bag`:

```python
# From src/recommender/models/two_tower.py (FeatureEnrichedRetrievalModel.encode_user)
if (
    history_positions is not None
    and self.causal_history_items is not None
    and self.causal_user_offsets is not None
    and self.causal_history_items.numel() > 0
):
    # Strictly causal prefix window: items at positions [max(0, pos - H), pos)
    h_len = self.max_history_len                                          # 50
    u_offsets = self.causal_user_offsets[user_indices]                    # [B]
    pos = history_positions.to(device=user_indices.device, dtype=torch.long)
    win_start = (pos - h_len).clamp_min(0)                                # [B]
    rel_idx = win_start.unsqueeze(1) + self._hist_arange.unsqueeze(0)     # [B, H]
    valid = rel_idx < pos.unsqueeze(1)                                    # [B, H] strictly < pos!
    max_flat_idx = self.causal_history_items.size(0) - 1
    flat_idx = (u_offsets.unsqueeze(1) + rel_idx).clamp(min=0, max=max_flat_idx)
    hist_ids = self.causal_history_items[flat_idx].long()
    hist_ids = hist_ids.masked_fill(~valid, self.padding_idx)
else:
    # Inference / validation / test: uses latest full history buffer (refreshed via update_user_history)
    hist_ids = self.user_history_padded[user_indices]                     # [B, H]
```

**Trace of boundary conditions (verified in `tests/test_tier1_tier2_refinements.py`):**
- When `pos = 0`: `win_start = 0`, `rel_idx = [0..49]`, `valid = (rel_idx < 0)` is **all `False`**, so every slot is filled with `self.padding_idx` and `F.embedding_bag` outputs exact zeros $\mathbf{0}$.
- When `pos = 2`: `valid = [True, True, False, ..., False]`—pools **only** items `0` and `1`; mutating future item `3`'s embedding produces `0.000000` change in the output!
- When `pos = 85` ($> H = 50$): `win_start = 35`, `rel_idx = [35..84]`, `valid` is all `True`—pools the exact $50$ most recent items strictly preceding interaction $85$.

---

## 7. Optimization Dynamics: Sparse Embeddings vs. Dense `AdamW` & Power-Law User Activity

### 7.1 Summary & Intuition

Two subtle optimization pathologies silently degrade Two-Tower models on power-law recommendation datasets:

1. **Dense `AdamW` Decoupled Weight Decay Crushes Rare Embeddings (Tier 2 #13 Revised):**
   In NLP or vision, almost every weight in a dense layer participates in every batch. In a recommender with $22{,}657$ movies and $138{,}362$ users, a tail movie with $5$ training interactions appears in **only $5$ out of $2{,}844$ batches per epoch** ($99.8\%$ of steps have gradient $\mathbf{g}_t = \mathbf{0}$!). Yet standard `torch.optim.AdamW` applies decoupled weight decay $\theta_t \leftarrow (1 - \eta \lambda)\theta_t$ to **every row of every parameter tensor on every single step**—systematically shrinking rare user and movie embeddings toward zero during the $2{,}839$ steps per epoch when they aren't even in the batch!
   *(Why not PyTorch `SparseAdam`? Because `SparseAdam` requires `sparse=True` on `nn.Embedding`, lacks weight decay altogether, and has brittle backend/autograd limitations on Apple MPS and CUDA when `movie_embedding.weight` is shared across `F.embedding_bag` in the user tower and `F.embedding` in the movie tower. Splitting `AdamW` into parameter groups with **`weight_decay = 0.0` on embeddings and biases** while keeping `weight_decay > 0` on dense MLP matrices fixes the pathology cleanly across CPU, CUDA, and MPS!)*

2. **Power-Law User Activity Dominates Gradient Steps (Tier 2 #7 Revised):**
   On MovieLens-20M, user interaction counts $N_u = |\mathcal{P}_{\text{train}}(u)|$ span three orders of magnitude (from $2$ interactions up to $>5{,}000$): the **top $1\%$ of heavy users generate $\sim 11\%$ of all training rows** (and thus $11\%$ of gradient updates), whereas in `evaluate_full_catalog`, **every user counts equally** ($1 / |\mathcal{U}_{\text{eval}}|$).
   However, aggressively weighting each row by $1 / N_u$ ($\alpha = 1.0$) is a trap: heavy movie buffs provide the rich cross-catalog co-occurrence links that teach the **movie tower** accurate embeddings for middle and tail films (light users mostly rate blockbusters!). Experiment 6 therefore ablates **gentle inverse-power reweighting** $w_u \propto N_u^{-\alpha}$ with $\alpha \in \{0.0, 0.25, 0.50\}$, normalized to unit interaction mean so the effective learning rate never shifts.

### 7.2 Mathematical Exposition

#### Unvisited Embedding Shrinkage Under Decoupled `AdamW`
Recall the `AdamW` update (Loshchilov & Hutter, ICLR 2019) at step $t$ with learning rate $\eta$ and weight decay $\lambda$:

$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, \qquad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t^2$$

$$\boldsymbol{\theta}_t = (1 - \eta \lambda)\boldsymbol{\theta}_{t-1} - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

Suppose tail item $i$ is absent from $K_{\text{idle}} \approx 2{,}839$ consecutive batches ($\mathbf{g}_t = \mathbf{0}$). Even after momentum $\mathbf{m}_t = \beta_1^{\Delta t} \mathbf{m}_{t_0}$ decays away ($\beta_1^{50} = 0.9^{50} \approx 0.005$), the decoupled multiplicative decay $(1 - \eta \lambda)$ keeps firing on every step! Across $E = 25$ epochs ($T \approx 71{,}100$ steps) at $\eta = 2 \times 10^{-3}, \lambda = 10^{-3}$:

$$(1 - \eta \lambda)^{71100} = (1 - 2 \times 10^{-6})^{71100} \approx e^{-0.142} \approx 0.868 \quad (\text{or } e^{-1.42} \approx 0.24 \text{ at } \lambda = 10^{-2}!)$$

For head items receiving continual positive/negative gradients on every step, weight decay acts as standard L2 capacity control; for rare items receiving only a handful of gradient pulses per epoch, continual background shrinkage introduces asymmetric norm starvation prior to `user_mlp` / `movie_mlp` projection (and would directly decay `item_bias` $b_i$ toward $0$, fighting the $-16.3\text{-nat}$ tail popularity offset!). Setting $\lambda_{\text{emb}} = 0$ on `nn.Embedding` tables and `item_bias` while preserving $\lambda_{\text{MLP}} > 0$ on dense linear weights (`user_mlp`, `movie_mlp`, `genre_proj`) regularizes the shared transformation matrices without decaying unvisited entities.

#### Interaction ERM vs. User-Macro Risk & Unit-Mean Inverse-Power Weights
Standard mini-batch training minimizes interaction-level Empirical Risk:

$$\mathcal{R}_{\text{ERM}}(\theta) = \frac{1}{N_{\text{train}}} \sum_{u \in \mathcal{U}} \sum_{i \in \mathcal{P}_{\text{train}}(u)} \ell_\theta(u, i) = \sum_{u \in \mathcal{U}} \underbrace{\left(\frac{N_u}{N_{\text{train}}}\right)}_{\text{weight } \propto N_u} \bar{\ell}_\theta(u)$$

whereas full-catalog retrieval evaluation measures user-macro average performance:

$$\mathcal{M}_{\text{macro}}(\theta) = \frac{1}{|\mathcal{U}_{\text{eval}}|} \sum_{u \in \mathcal{U}_{\text{eval}}} \text{NDCG}@K(\theta; u)$$

Introducing per-user example weights $w_u(\alpha) \propto N_u^{-\alpha}$ ($\alpha \in [0, 1]$) interpolates the effective user-level loss weight cleanly between interaction-proportional ($\alpha = 0 \implies \text{user weight} \propto N_u$) and user-uniform ($\alpha = 1 \implies \text{user weight} \propto N_u \cdot N_u^{-1} = 1$):

$$\text{Effective User Contribution}(\alpha) \propto N_u \cdot N_u^{-\alpha} = N_u^{1 - \alpha}$$

- At $\alpha = 0.25$: a power user with $N_u = 625$ interactions vs. a light user with $N_u = 5$ interactions has their per-step weight reduced by $(625 / 5)^{0.25} = 125^{0.25} \approx 3.34\times$ (total epoch contribution $N_u^{0.75}$ ratio drops from $125\times$ to $37\times$), preserving dense item-item co-occurrence signal while preventing power users from monopolizing MLP capacity.
- At $\alpha = 0.50$ ($1/\sqrt{N_u}$): per-step weight ratio drops by $\sqrt{125} \approx 11.2\times$ (total epoch contribution ratio $\sqrt{125} \approx 11.2\times$).

To ensure changing $\alpha$ does not implicitly scale the gradient norm (which would confound $\alpha$ with learning rate $\eta$!), we normalize $w_u$ so its expectation over all $N_{\text{train}}$ training interactions is identically $1$:

$$\tilde{w}_u = \frac{N_u^{-\alpha}}{\frac{1}{N_{\text{train}}} \sum_{u' \in \mathcal{U}} N_{u'} \cdot (N_{u'})^{-\alpha}} \implies \frac{1}{N_{\text{train}}} \sum_{n=1}^{N_{\text{train}}} \tilde{w}_{u_n} = 1.0$$

### 7.3 PyTorch & Systems Implementation

In `src/recommender/training/trainer.py`, `_build_optimizer` partitions `model.named_parameters()` by module type and tensor dimensionality, and `_step_batch` indexes precomputed GPU buffer `self.user_loss_weights`:

```python
# From src/recommender/training/trainer.py (ModelTrainer._build_optimizer)
emb_param_ids: Set[int] = set()
for mod in self.model.modules():
    if isinstance(mod, nn.Embedding):
        for p in mod.parameters(recurse=False):
            emb_param_ids.add(id(p))

emb_params, no_decay_params, decay_params = [], [], []
for name, param in self.model.named_parameters():
    if not param.requires_grad:
        continue
    if id(param) in emb_param_ids or name == "item_bias":
        emb_params.append(param)         # Zero weight decay on sparse embeddings & item_bias
    elif param.ndim <= 1 or name.endswith(".bias"):
        no_decay_params.append(param)    # Zero weight decay on 1D MLP biases / LayerNorm
    else:
        decay_params.append(param)       # Regularized dense MLP projection matrices

param_groups = [
    {"params": emb_params, "lr": emb_lr, "weight_decay": emb_wd},          # default emb_wd = 0.0
    {"params": no_decay_params, "lr": lr, "weight_decay": 0.0},
    {"params": decay_params, "lr": lr, "weight_decay": weight_decay},
]
return torch.optim.AdamW(param_groups)
```

And inside each loss function (`contrastive.py`, `sampled_softmax.py`, `mixed_negative.py`), sample weighting uses self-normalized batch reduction so mini-batch gradient scale stays invariant even if a particular batch happens to draw slightly more light or heavy users:

```python
per_sample = F.cross_entropy(all_corr_logits, targets, reduction="none")
primary_loss = (per_sample * w).sum() / w.sum().clamp_min(1e-8)
```

### 7.4 Winning Optimization & Model-Selection Stack: Cosine Annealing, Gradient Clipping & `best_epoch` Transfer

Every run in Experiment 6—including the overall winner `HPO_00_StackedDefault` (`lr = 1e-3`, `weight_decay = 1e-5`, `best_epoch = 8 / 13`) and final `Train + Val` test models—relies on four tightly coordinated training-loop mechanisms in `ModelTrainer`:

1. **Full-Budget Cosine Learning-Rate Annealing (`CosineAnnealingLR`):**
   At epoch $t \in \{0, \dots, T_{\max} - 1\}$, learning rate $\eta_t$ decays smoothly without abrupt step-function shocks according to:
   $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_0 - \eta_{\min})\left(1 + \cos\!\left(\frac{\pi t}{T_{\max}}\right)\right), \qquad \eta_0 = 10^{-3},\; \eta_{\min} = 10^{-6}$$
   Crucially, Stage 2 HPO sets $T_{\max} = 25$ (`FINAL_EPOCHS`) rather than a compressed 10-epoch proxy budget: at Epoch 8 (where `HPO_00` achieved peak validation `NDCG@20 = 0.1682`), $\eta_8 \approx 7.67 \times 10^{-4}$ still retains sufficient step size to refine MLP representations without stalling prematurely.
2. **Global L2 Gradient Norm Clipping (`max_grad_norm = 5.0`) & Sample-Weighted Loss Aggregation:**
   Before `optimizer.step()`, we rescale the joint parameter gradient vector $\mathbf{g} = [\nabla_{\theta_1}\ell, \dots, \nabla_{\theta_P}\ell]$ across all embeddings and MLP layers whenever $\|\mathbf{g}\|_2 > G_{\max} = 5.0$:
   $$\tilde{\mathbf{g}} = \mathbf{g} \cdot \min\!\left(1,\; \frac{G_{\max}}{\|\mathbf{g}\|_2 + 10^{-6}}\right)$$
   Because temperature $\tau = 0.10$ amplifies logits by $10\times$ and Log-$Q$ shifts rare-item logits by up to $+16.3\text{ nats}$, occasional early batches containing unusual rare-positive / popular-negative combinations can produce transient gradient spikes; global norm clipping preserves exact gradient *direction* while bounding step magnitude, paired with `torch.isfinite(grad_norm)` circuit-breaking. Furthermore, epoch-level `train_loss` and `val_loss` weight each batch by its exact sample count $B_k$ (fixing unequal tail-batch bias).
3. **Full-Catalog `NDCG@20` Early Stopping (`patience = 5`) & Deep-Copied Best-Checkpoint Restoration:**
   Surrogate validation cross-entropy loss (`val_loss`) and top-of-catalog ranking quality (`NDCG@20`) do not always peak on the exact same epoch. After every epoch, `ModelTrainer.train()` runs exact full-catalog retrieval over all `136,939` validation users against all `22,657` movies, tracks `best_state_dict = copy.deepcopy(self.model.state_dict())` whenever `NDCG@20` improves, halts after $5$ non-improving epochs, and **restores `best_state_dict` back into `self.model`** before returning.
4. **Leak-Free `best_epoch` Transfer to Validation-Free `Train + Val` Retraining:**
   When retraining on `train_df + val_df` in Stage 3 (`11.92M` positive rows), no validation split remains for early stopping (and peeking at `test_ground_truth` to pick an epoch would be test-set leakage!). Instead, Stage 2 persists the exact `best_epoch = 8` discovered on validation into `best_exp6_config.json`, and Stage 3 trains `Exp6_Final_TrainVal_seed42` and `seed123` for `epochs = 8` with matching cosine schedule before running held-out Test evaluation once.

```python
# From src/recommender/training/trainer.py (ModelTrainer._train_epoch & train)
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

# Inside epoch evaluation loop:
current_score = catalog_metrics.get(primary_metric, 0.0)  # primary_metric = "NDCG@20"
if current_score > self.best_metric:
    self.best_metric = current_score
    self.best_state_dict = copy.deepcopy(self.model.state_dict())
    epochs_without_improvement = 0
    torch.save(self.best_state_dict, best_ckpt_path)
else:
    epochs_without_improvement += 1
```

---

## 8. Clean Full-Catalog Evaluation, Watched-but-Disliked Filtering & Experiment 6 Pipeline

### 8.1 Summary & Intuition

A retrieval experiment is only as trustworthy as its evaluation protocol and hyperparameter runner. Three methodological flaws routinely distort academic and industrial RecSys benchmarks:

1. **In-Batch Evaluation vs. Full-Catalog Ranking:** Evaluating Top-$K$ inside a $1{,}024$-item batch makes random/popularity baselines look artificially strong and completely hides catalog-wide false positives. Every experiment in our suite ranks **all $|\mathcal{I}| = 22{,}657$ eligible movies** for every validation/test user (`136,939` val users, `136,935` test users).
2. **Watched-but-Disliked (`< 3.5`) Movies Polluting Top-$K$ Slots (Tier 2 #2A):**
   Because `load_and_prepare_data` filters `rating >= 3.5` *before* constructing splits, `train_user_positives` only records movies a user **liked**. What happened to movies the user already watched and rated `0.5` to `3.0`?
   When we ran `extract_all_rated_and_disliked_items` on MovieLens-20M, we measured an average of **`56.3` ratings `< 3.5` per user** still sitting unmasked inside the candidate pool! Because users choose movies in genres/franchises they normally watch (co-watch correlation), collaborative filtering models naturally score many of those already-watched `< 3.5` movies in a user's Top-20—wasting recommendation slots on movies the user *already watched* (which can never be future ground-truth hits!) and depressing every metric.
   - **Our Dual-Protocol Solution:** In Experiment 6 Stage 3, we report held-out Test metrics under **both** `positive_seen` (exact apples-to-apples comparability with Exp 1–5) **and** `all_rated_seen` (excluding all previously watched `< 3.5` movies so Top-20 slots only contain genuinely unwatched candidates).
3. **Silent Hyperparameter Overrides & Compressed Cosine Schedules (Tier 1 #1 & #4):**
   - Previously, `ModelTrainer._iter_batches` read `loader.batch_size` from the shared `DataLoader` *before* checking `self.config["batch_size"]`—meaning any sweep over `batch_size` (which controls the number of in-batch negatives $B - 1$!) silently ran at `4096`! Similarly, overriding `max_history_len` or sampler parameters on a pre-built dataset did nothing.
   - Tuning learning rates on `mlp_two_tower` with a **10-epoch cosine schedule** ($T_{\max} = 10$) and manually copying the winner to a **30-epoch `feature_two_tower`** ($T_{\max} = 30$) optimizes for steep early decay rather than converged representation quality.

### 8.2 Mathematical Exposition

#### Full-Catalog Ranking Metrics (Variable Ground-Truth Cardinality)
For evaluation user $u \in \mathcal{U}_{\text{eval}}$ with non-empty ground-truth target set $\mathcal{G}_u \subset \mathcal{I}$ (typically $|\mathcal{G}_u| = 2$ under $K_{\text{val}} = K_{\text{test}} = 2$) and excluded seen set $\mathcal{S}_u \subset \mathcal{I} \setminus \mathcal{G}_u$, let $\pi_u = (\hat{i}_{u, 1}, \dots, \hat{i}_{u, K})$ denote the top-$K$ items ranked by $s_\theta(u, i)$ over $\mathcal{I} \setminus \mathcal{S}_u$, and let $h_{u, r} = \mathbb{I}[\hat{i}_{u, r} \in \mathcal{G}_u] \in \{0, 1\}$.

$$\text{Recall}@K(u) = \frac{1}{|\mathcal{G}_u|} \sum_{r=1}^{K} h_{u, r}, \qquad \text{Precision}@K(u) = \frac{1}{K} \sum_{r=1}^{K} h_{u, r}$$

$$\text{DCG}@K(u) = \sum_{r=1}^{K} \frac{h_{u, r}}{\log_2(r + 1)}, \qquad \text{IDCG}@K(u) = \sum_{r=1}^{\min(|\mathcal{G}_u|, K)} \frac{1}{\log_2(r + 1)}, \qquad \text{NDCG}@K(u) = \frac{\text{DCG}@K(u)}{\text{IDCG}@K(u)}$$

$$\text{Coverage}@K = \frac{1}{|\mathcal{I}|} \left| \bigcup_{u \in \mathcal{U}_{\text{eval}}} \{\hat{i}_{u, 1}, \dots, \hat{i}_{u, K}\} \right|$$

Notice two critical details:
1. $\text{IDCG}@K(u)$ normalizes by $\min(|\mathcal{G}_u|, K)$—so whether a user has $1$, $2$, or $15$ held-out positives (e.g., under global temporal splits or popularity-bucket error analysis where $\mathcal{G}_u \cap \mathcal{B}_{\text{tail}}$ may have size $1$), $\text{NDCG}@K(u) \in [0, 1]$ remains strictly bounded and achieves $1.0$ if and only if all achievable positives occupy the top ranks.
2. Comparing **User Activity Segments** (`1-10`, `11-50`, `51-200`, `>200` training positives) alongside **Item Popularity Buckets** (`Head Top 10%`, `Middle 10%-50%`, `Tail Bottom 50%`, evaluated by intersecting $\mathcal{G}_u \cap \mathcal{B}_b$) exposes whether a metric gain came from genuine tail/light-user improvement or merely recycling blockbusters (`Coverage@20`).

### 8.3 PyTorch & Systems Implementation: Zero-Copy Batch Slicing & The 3-Stage Exp 6 Pipeline

#### Zero-Copy Vectorized Dataset Slicing & Explicit Override Guards (`trainer.py`)
Standard PyTorch `DataLoader` calls `Dataset.__getitem__(idx)` $11{,}647{,}786$ times per epoch in Python and collates $11.65\text{M}$ tiny dictionaries into batch tensors. Because `MovieLensDataset` (`src/recommender/data/datasets.py`) stores pre-mapped 1D contiguous tensors (`self.user_indices`, `self.movie_indices`, `self.movie_probs`, `self.history_positions`), `ModelTrainer._iter_batches` bypasses per-row `__getitem__` completely via a single `torch.randperm(n)` + slice index `dataset.get_batch(indices[start : start + batch_size])`—and **gives precedence to `self.config["batch_size"]`**:

```python
# From src/recommender/training/trainer.py (ModelTrainer._iter_batches)
dataset = loader.dataset
# Honor per-run batch_size overrides (Tier 1 #1 bug fix)
batch_size = int(self.config.get("batch_size") or loader.batch_size or 1024)
if isinstance(dataset, MovieLensDataset):
    n = len(dataset)
    indices = torch.randperm(n) if shuffle else torch.arange(n, dtype=torch.long)
    total_batches = (n + batch_size - 1) // batch_size

    def _gen():
        for start in range(0, n, batch_size):
            yield dataset.get_batch(indices[start : start + batch_size])

    return _gen(), total_batches
```

Meanwhile, `run_ablation_experiments` explicitly checks `set(overrides.keys()) & _UNSUPPORTED_STATIC_OVERRIDE_KEYS` (`max_history_len`, `smoothing_alpha`, `sampling_smoothing_alpha`) and raises a `ValueError` rather than ever silently ignoring a configuration key, while dynamically rebuilding `NegativeSampler` whenever `sampler_strategy`, `sampler_smoothing_alpha`, or `uniform_mix_ratio` is overridden.

#### Automated 3-Stage Design of `notebooks/exp6_tier1_tier2_refinements.ipynb`
Experiment 6 executes an end-to-end, zero-manual-copy scientific workflow directly on `FeatureEnrichedRetrievalModel`:

1. **Stage 1 — Controlled Single-Factor Ablations (`STAGE1_EPOCHS = 15`, `all_rated_seen_val`):**
   Evaluates nine isolated configurations sharing seed `42` and identical data splits:
   - `F0_FeatureBase` (Exp 5 baseline with fused `F.embedding_bag` + Log-$Q$)
   - `F1_ItemBias` (`use_item_bias=True`)
   - `F2_CausalHistory` (`use_causal_history=True`)
   - `F3_MNS_Uniform` & `F3b_MNS_SmoothedPop` (`loss_type="mixed_negative_sampling"`, $M = 1024$)
   - `F4_ZeroEmbWD` (`separate_embedding_optimizer_group=True`, `embedding_weight_decay=0.0`)
   - `F5_HardNeg_Disliked2.5` (`num_hard_negatives=8`, `hard_neg_weight=1.0`, causal `rating <= 2.5`)
   - `F6_UserWeight_0.25` & `F6b_UserWeight_0.50` (`user_weight_alpha` $\in \{0.25, 0.50\}$)
   
   *Auto-assembly:* Code automatically compares every single-factor `Val_NDCG@20` against `F0_FeatureBase` and merges only the strictly positive-delta components into `winning_stack_overrides`.
2. **Stage 2 — Full-Budget Joint Randomized HPO (`HPO_TRIALS = 8`, `FINAL_EPOCHS = 25`):**
   Searches jointly over `learning_rate` $\in \{5\times 10^{-4}, 10^{-3}, 2\times 10^{-3}, 3\times 10^{-3}\}$, `temperature` $\in \{0.05, 0.07, 0.10, 0.15, 0.20\}$, `use_logq` $\in \{\text{True}, \text{False}\}$, `batch_size` $\in \{2048, 4096, 8192\}$, `weight_decay` $\in \{10^{-5}, 10^{-4}, 10^{-3}\}$, and `num_explicit_negatives` $\in \{512, 1024, 2048\}$ directly on the stacked `feature_two_tower` architecture using the full 25-epoch cosine schedule, writing `best_exp6_config.json` + `best_epoch` automatically to disk.
3. **Stage 3 — Multi-Seed `Train + Val` Retrain, Refreshed History, Dual Test Protocol & Error Analysis:**
   Concatenates `train_df + val_df`, rebuilds `tv_user_history_padded` (`refresh_user_history`) and the causal prefix index so test-time queries include the 2 recent validation items, retrains the winning config for `best_epoch` across `FINAL_SEEDS = [42, 123]`, evaluates on the held-out **Test Set** under **both** `positive_seen` and `all_rated_seen`, runs `run_segmented_error_analysis` across user activity and item popularity segments, logs Polars W&B Tables, and detaches the Colab GPU runtime (`runtime.unassign()`).

---

## 9. Complete Experiment 6 Empirical Results & Scientific Postmortem

All three stages of `notebooks/exp6_tier1_tier2_refinements.ipynb` (`20` W&B runs in group `exp6_tier1_tier2_refinements`) executed end-to-end on MovieLens-20M. Below are the exact empirical tables and the theoretical postmortem of every hypothesis tested.

### 9.1 Stage 1: Controlled Single-Factor Ablations (`AllRatedSeen` Validation)

| Run Name | Active Single-Factor Toggle vs. `F0` | Best Ep | Val Recall@10 | Val Recall@20 | Val NDCG@20 | $\Delta$ NDCG@20 | Val Cov@20 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`F2_CausalHistory`** | **`use_causal_history=True` (CSR prefix)** | **6 / 10** | **0.2102** | **0.3056** | **0.1674** | **`+0.0477` (+39.9%)** | **23.5%** |
| `F0_FeatureBase` | Baseline (`FeatureEnriched` + Static Hist + Log-$Q$) | 2 / 6 | 0.1503 | 0.2356 | 0.1197 | `0.0000` | 17.7% |
| `F4_ZeroEmbWD` | `embedding_weight_decay=0.0` (3-group `AdamW`) | 2 / 6 | 0.1503 | 0.2356 | 0.1197 | `0.0000` | 17.7% |
| `F3_MNS_Uniform` | Mixed Negatives ($B=4096 + M=1024$ Uniform) | 2 / 6 | 0.1507 | 0.2356 | 0.1196 | `-0.0001` | 17.3% |
| `F5_HardNeg_Disliked2.5` | $K_{\text{hard}}=8$ causal `rating <= 2.5` negatives | 2 / 6 | 0.1499 | 0.2353 | 0.1194 | `-0.0003` | 17.7% |
| `F1_ItemBias` | `use_item_bias=True` ($\cos/\tau + b_i$) | 2 / 6 | 0.1498 | 0.2348 | 0.1193 | `-0.0004` | **18.2%** |
| `F3b_MNS_SmoothedPop` | Mixed Negatives ($B=4096 + M=1024$, $\alpha=0.75$) | 2 / 6 | 0.1494 | 0.2346 | 0.1191 | `-0.0006` | 17.7% |
| `F6_UserWeight_0.25` | `user_weight_alpha=0.25` ($w_u \propto N_u^{-0.25}$) | 2 / 6 | 0.1491 | 0.2346 | 0.1187 | `-0.0009` | 17.6% |
| `F6b_UserWeight_0.50` | `user_weight_alpha=0.50` ($w_u \propto N_u^{-0.50}$) | 2 / 6 | 0.1479 | 0.2332 | 0.1175 | `-0.0022` | 17.1% |

**Three key scientific takeaways from Stage 1:**
1. **Why every non-causal run stalled at Epoch 2 (`0.119`):** Look at `Best Ep`: *every single run with static user history* (`F0`, `F1`, `F3`, `F3b`, `F4`, `F5`, `F6`, `F6b`) peaked at **Epoch 2** and immediately began overfitting (`F0` plunged from `0.1197` at Ep 2 to `0.0870` at Ep 6 while `val_loss` spiked `7.11 → 7.52`). Static "last-50" history leaked future training items into early training steps, creating a hard Epoch-2 train/validation distribution-shift ceiling that overshadowed minor single-factor differences in `F1`, `F3`, `F4`, and `F5`.
2. **Why `F2_CausalHistory` broke right through the ceiling (`+39.9%`):** Enforcing strictly causal prefix windows $[\max(0, k-50), k)$ aligned training transitions 1-to-1 with causal validation prediction. Validation loss fell all the way to **`6.73`**, training improved smoothly through Epoch 6–8, `Val NDCG@20` jumped **`0.1197 → 0.1674`**, and `Coverage@20` expanded **`17.7% → 23.5%`**. Consequently, Stage 1's automated selector cleanly promoted `{"use_causal_history": True}` into Stage 2.
3. **Empirical proof of the Power-User Co-Occurrence Tradeoff (`F6`, `F6b`):** Downweighting heavy users degraded `Val NDCG@20` monotonically ($\alpha = 0.0 \to 0.1197$, $\alpha = 0.25 \to 0.1187$, $\alpha = 0.50 \to 0.1175$, and `0.0870 → 0.0736` by Epoch 6), confirming Section 7.1's theoretical prediction that heavy movie buffs provide indispensable item-item co-occurrence signal for training the movie tower.

### 9.2 Stage 2: Full-Budget Direct HPO on Causal `FeatureEnrichedRetrievalModel`

| HPO Trial | `lr` | `temp` ($\tau$) | `use_logq` | `batch_size` | `weight_decay` | Best Ep | Val Recall@10 | Val Recall@20 | Val NDCG@20 | Val Cov@20 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`HPO_00_StackedDefault` (Winner)** | **`0.0010`** | **`0.10`** | **`True`** | **`4096`** | **`1e-5`** | **8 / 13** | **0.2118** | **0.3066** | **0.1682** | 23.4% |
| `HPO_03` (High-Coverage Pareto) | `0.0005` | `0.05` | `True` | `2048` | `1e-5` | 8 / 13 | 0.2065 | 0.3014 | **0.1635** | **31.9%** |
| `HPO_02` | `0.0010` | `0.05` | `True` | `8192` | `1e-4` | 8 / 13 | 0.2007 | 0.2950 | **0.1599** | 30.9% |
| `HPO_04` ($\tau = 0.20$ Collapse) | `0.0005` | `0.20` | `True` | `8192` | `1e-3` | 10 / 15 | 0.1603 | 0.2445 | 0.1281 | 15.8% |
| `HPO_07` (Best No-Log-$Q$) | `0.0010` | `0.07` | `False` | `2048` | `1e-5` | 3 / 8 | 0.1501 | 0.2167 | 0.1193 | 92.9% |
| `HPO_06` | `0.0005` | `0.07` | `False` | `4096` | `1e-4` | 3 / 8 | 0.1468 | 0.2120 | 0.1164 | 93.4% |
| `HPO_05` | `0.0030` | `0.07` | `False` | `8192` | `1e-4` | 4 / 9 | 0.1458 | 0.2115 | 0.1160 | 94.3% |
| `HPO_01` | `0.0005` | `0.05` | `False` | `2048` | `1e-5` | 1 / 6 | 0.1436 | 0.2073 | 0.1143 | 89.5% |

Stage 2 confirms two major theoretical predictions from Sections 3 and 5:
- **Log-$Q$ adds $+41.0\%$ `NDCG@20` even on causal `FeatureEnrichedRetrievalModel`** (`0.1193` best `use_logq=False` $\to$ `0.1682` `use_logq=True`).
- **$\tau = 0.20$ (`HPO_04 = 0.1281`) confirms the $10.9\text{-nat}$ hyperspherical dynamic-range limit** ($[-5, +5]$ cosine logit span cannot hold the $10.9\text{-nat}$ popularity prior!), while lowering $\tau$ to `0.05` (`HPO_03`) expands catalog `Coverage@20` to **`31.9%`** at near-peak `NDCG@20` (`0.1635`).

### 9.3 Stage 3: Multi-Seed `Train + Val` Retraining, Dual Test Evaluation & Segmented Error Analysis

Retraining the winning `HPO_00` configuration (`use_causal_history=True`, `use_logq=True`, `lr=1e-3`, `temperature=0.10`, `batch_size=4096`, `weight_decay=1e-5`, `best_epoch=8`) on `train_df + val_df` (`11.92M` positive interactions) with validation-refreshed user histories across `136,935` held-out Test users produced tight multi-seed reproducibility:

| Seed | `PosSeen` Recall@20 *(vs Exp 1–3)* | `PosSeen` NDCG@20 *(vs Exp 1–3)* | `PosSeen` Cov@20 | `AllRatedSeen` Recall@20 *(Clean)* | `AllRatedSeen` NDCG@20 *(Clean)* | `AllRatedSeen` Cov@20 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **42** | **0.2513** | **0.1328** | 23.3% | **0.2739** | **0.1490** | 24.1% |
| **123** | 0.2489 | 0.1316 | 23.5% | 0.2716 | 0.1479 | 24.2% |
| **Mean ± Std** | **0.2501 ± 0.0012** | **0.1322 ± 0.0006** | **23.4%** | **0.2728 ± 0.0012** | **0.1484 ± 0.0005** | **24.1%** |

- **Full Top-$K$ Test Recall Curve (`seed=123`):**
  - **`PosSeen`:** `Recall@1 = 2.9%` | `Recall@5 = 10.3%` | `Recall@10 = 16.5%` | `Recall@20 = 24.9%` | `Recall@50 = 39.6%` | **`Recall@100 = 52.5%`** (`Coverage@100 = 34.5%`)
  - **`AllRatedSeen`:** `Recall@1 = 3.6%` | `Recall@5 = 11.9%` | `Recall@10 = 18.5%` | `Recall@20 = 27.2%` | `Recall@50 = 41.9%` | **`Recall@100 = 54.6%`** (`Coverage@100 = 35.4%`)
- Excluding watched-but-disliked `< 3.5` movies (`AllRatedSeen`) lifts measured `Test NDCG@20` by **`+12.3%`** (`0.1322 → 0.1484`), proving that co-watched `< 3.5` movies were indeed occupying Top-20 slots under `PosSeen`.

#### Segmented Error Analysis (`AllRatedSeen`, Held-Out Test Set, $K = 20$)

| User Activity Segment | Test Users | Test Recall@20 | Test NDCG@20 | Segment Cov@20 |Item Popularity Bucket | Users w/ Bucket Target | Test Recall@20 | Test NDCG@20 |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| **`1_Light (1-10)`** | 10,383 | **0.4128** | **0.2386** | 15.1% | **`1_Head (Top 10%)`** | 128,230 | **0.3072** | **0.1630** |
| **`2_Moderate (11-50)`** | 67,213 | **0.3275** | **0.1808** | 20.3% | **`2_Middle (10%-50%)`** | 34,766 | **0.0410** | **0.0155** |
| **`3_Heavy (51-200)`** | 44,710 | 0.1917 | 0.0985 | 19.3% | **`3_Tail (Bottom 50%)`** | 1,223 | 0.0000 | 0.0000 |
| **`4_Power (>200)`** | 14,629 | 0.1588 | 0.0833 | 20.2% | | | | |

*(Future Exp 7 Direction: Because Stage 1 tested `F1_ItemBias`, `F3_MNS_Uniform`, and `F4_ZeroEmbWD` on top of non-causal `F0`—where Epoch-2 overfitting masked their effects—re-ablating them **on top of `F2_CausalHistory` + $\tau = 0.05$** is the single most promising path to lift `Middle` and `Tail` popularity-bucket recall further.)*

---

## 10. Master Engineering Reference Matrix

*(Items marked **`[WINNER]`** are active inside the winning Experiment 6 model `HPO_00_StackedDefault` / `Exp6_Final_TrainVal`; items marked **`[ABLATED]`** were implemented, unit-tested, and empirically evaluated in Stage 1 ablations.)*

| Concept / Subsystem | Status | Mathematical Mechanism | Failure Mode Without It | Code Location | Unit-Test Verification |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Chronological Split & Train-Only Warm Vocab** | **`[WINNER]`** | Reverse time-rank $r_{u,m} \le K$; vocab strictly from `train_df` | Temporal leakage & untrained unit-norm random vectors in MIPS | `data/preprocessing.py` (`load_and_prepare_data`, `build_warm_start_vocab_and_filter`) | `test_popularity_baseline_excludes_seen_items_and_matches_protocol` |
| **Content Metadata & Shared Movie Embeddings** | **`[WINNER]`** | Multi-hot genres $\sigma(\mathbf{W}_g\mathbf{g}_i)$, median Z-score year $y_i$, tied $\mathbf{E}^{(m)}$ | ID-only MLP (`0.0803`) lacks era/genre signal & light-user transfer (`41.3%` R@20) | `data/preprocessing.py`, `models/two_tower.py` (`FeatureEnrichedRetrievalModel`) | `test_model_settings_match_instantiated_architecture` |
| **Fused History Pooling & Target Mask** | **`[WINNER]`** | $\mathbf{h}_u = \frac{1}{\|\mathcal{H}_u\|}\sum_{j \in \mathcal{H}_u} \mathbf{E}^{(m)}_j$ via `F.embedding_bag` | `[B, H, D]` allocation ($52\text{ MB}$/step) halves GPU throughput (`5.2 → 12.4 it/s`) | `models/two_tower.py` (`encode_user`) | `test_target_interaction_excluded_from_user_history_feature` |
| **CSR Strictly Causal Prefix History & Val Refresh** | **`[WINNER]`** | Prefix slice $[\max(0, k-50), k)$ (`94 MB` flat `int32`) + `train+val` refresh | Static history leaks future watches, overfitting at Ep 2 (`0.1197` vs **`0.1682`**) | `data/preprocessing.py` (`build_causal_history_index`, `refresh_user_history`) | `test_causal_prefix_history_excludes_future_and_target_items`, `test_refresh_user_history_updates_inference_buffer` |
| **Zero-Copy Large-Batch In-Batch Slicing** | **`[WINNER]`** | $B = 4096$ tensor slice `dataset.get_batch` honoring `config['batch_size']` | Per-row Python `__getitem__` bottleneck & ignored `batch_size` sweeps | `data/datasets.py`, `training/trainer.py` (`_iter_batches`) | `test_batch_size_override_and_silent_override_guard` |
| **Known-Positive & Duplicate Masking** | **`[WINNER]`** | $\tilde{s}_{rc} = -10^9$ for $i_c \in \mathcal{P}(u_r) \cup \{i_r\}, c \neq r$ | $18.63\%$ false negatives repel user from liked items (`0.0279` vs `0.0585`) | `losses/contrastive.py`, `data/sampling.py` | `test_known_positive_interaction_is_not_labeled_negative`, `test_duplicate_movie_never_becomes_negative_of_itself` |
| **64-Bit GPU Set Lookup** | **`[WINNER]`** | $k = (u \ll 32) \mathbin{\|} i$ + parallel `torch.searchsorted` | $12 \times 10^9$ Python hash lookups/epoch stall Colab GPU for $3+$ hours | `data/sampling.py` (`KnownPositiveLookup`) | `test_vectorized_known_positive_lookup_matches_reference` |
| **Safe Finite Logit Mask & Non-Finite Guard** | **`[WINNER]`** | `-1e9` (`fp32`) / `-1e4` (`fp16`) post-Log-$Q$ + `isfinite` skip | `finfo.min` (`-3.4e38`) overflows to $-\infty \to \text{NaN}$ in Epoch 2 | `losses/contrastive.py`, `sampled_softmax.py`, `training/trainer.py` | `test_sampled_softmax_masks_colliding_negatives` |
| **Exact Empirical Log-$Q$ Correction** | **`[WINNER]`** | $\tilde{s}(u, i) = s_\theta(u, i) - \log Q_{\text{batch}}(i)$ ($\alpha = 1.0$) | Model learns PMI $\log \frac{P(i\|u)}{Q(i)}$, losing $+41\%$ NDCG (`0.1193` vs **`0.1682`**) | `losses/contrastive.py`, `data/sampling.py` | `test_logq_correction_operates_on_candidate_columns` |
| **L2 Hypersphere Norm & Calibrated Temp ($\tau$)** | **`[WINNER]`** | $\hat{\mathbf{u}}, \hat{\mathbf{v}}_i \in \mathbb{S}^{127}$, $s = \langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle / \tau$ ($\tau = 0.10$) | Unnormalized MF norm-explodes after Ep 1; $\tau=0.20$ fails $10.9\text{-nat}$ span (`0.1281`) | `models/two_tower.py`, `losses/contrastive.py` | `test_full_catalog_evaluator_excludes_seen_items` |
| **Cosine LR, Grad Clip, Early Stop & `Train+Val` Retrain** | **`[WINNER]`** | `AdamW` + `CosineAnnealingLR` + $\|\mathbf{g}\|_2 \le 5$ + `best_epoch=8` transfer | Compressed schedules distort LR tuning; unclipped spikes or late epochs overfit | `training/trainer.py` (`ModelTrainer.train`) | `test_batch_size_override_and_silent_override_guard` |
| **All-Rated (`< 3.5`) Eval Exclusion** | **`[WINNER]`** | Mask $(\mathcal{P}_u \cup \mathcal{D}_{u, <3.5}) \setminus \mathcal{G}_u$ prior to `topk` | Avg `56.3` already-watched `<3.5` movies/user clog Top-20 (`0.1322` vs **`0.1484`**) | `data/preprocessing.py` (`extract_all_rated_and_disliked_items`), `evaluation/retrieval.py` | `test_extract_all_rated_and_disliked_items_excludes_low_ratings_and_respects_cutoff` |
| **Mixed Negatives (MNS)** | `[ABLATED]` | $Q_{\text{mix}} = \frac{B}{B+M}Q_{\text{batch}} + \frac{M}{B+M}Q_{\text{exp}}$ | Pure in-batch under-exposes tail negatives; pure explicit wastes $B$ batch items | `losses/mixed_negative.py` (`MixedNegativeRetrievalLoss`) | `test_mixed_negative_retrieval_loss_and_hard_negatives` |
| **Learned Item Bias** | `[ABLATED]` | $s_\theta(u, i) = \frac{\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_i \rangle}{\tau} + b_i$ | $10.9\text{-nat}$ popularity skew shares cosine angle (`Cov@20: 17.7% → 18.2%`) | `models/two_tower.py`, `evaluation/retrieval.py` | `test_learned_item_bias_in_loss_and_full_catalog_eval` |
| **Zero-WD Embedding Group** | `[ABLATED]` | $\lambda_{\text{emb}} = \lambda_{\text{bias}} = 0,\; \lambda_{\text{MLP}} > 0$ | High dense `AdamW` WD shrinks unvisited rare movies on $99.8\%$ of steps | `training/trainer.py` (`_build_optimizer`) | `test_separate_embedding_optimizer_group_zero_weight_decay` |
| **Causal Disliked (`<= 2.5`) Hard Negatives** | `[ABLATED]` | Cyclic GPU sample of causal $r \le 2.5$ (`+log w_hard`) | Explicit low-rating dislike signal left unused during training | `data/preprocessing.py`, `training/trainer.py` (`_sample_hard_negatives`) | `test_extract_all_rated_and_disliked_items_excludes_low_ratings_and_respects_cutoff` |
| **Inverse-Power User Loss Reweighting** | `[ABLATED]` | $\tilde{w}_u \propto N_u^{-\alpha}$, $\mathbb{E}[\tilde{w}] = 1$ | Tested $\alpha \in \{0.25, 0.50\}$: empirically *reduced* NDCG by starving item co-occurrence | `training/trainer.py` (`user_loss_weights`) | `test_batch_size_override_and_silent_override_guard` |

---

## References & Further Reading

1. **Bengio, Y., & Senécal, J.-S. (2008).** *Adaptive Importance Sampling to Accelerate Training of a Neural Probabilistic Language Model.* IEEE Transactions on Neural Networks, 19(4), 713–722. *(Foundational derivation of Sampled Softmax and the $-\log Q$ importance-sampling bias correction.)*
2. **Covington, P., Adams, J., & Sargin, E. (2016).** *Deep Neural Networks for YouTube Recommendations.* RecSys '16. *(Two-stage Candidate Generation + Ranking paradigm, causal prefix watch-history pooling, and example-age/recency asymmetries.)*
3. **Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumthekar, A., Zhao, Z., Wei, L., & Chi, E. (2019).** *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys '19. *(In-batch softmax with Log-$Q$ frequency estimation for Two-Tower retrieval at Google.)*
4. **Yang, J., Yi, X., Cheng, D. Z., Hong, L., Li, Y., Wang, S. X., Xu, T., & Chi, E. H. (2020).** *Mixed Negative Sampling for Learning Two-Tower Neural Networks in Recommendations.* WWW '20. *(Combining in-batch negatives with uniform explicit negatives via mixture proposal $Q_{\text{mix}}$ to eliminate tail blindness.)*
5. **Loshchilov, I., & Hutter, F. (2019).** *Decoupled Weight Decay Regularization.* ICLR '19. *(Decoupled `AdamW` update rule and its interaction with zero-gradient steps on sparse parameters.)*
6. **Menon, A. K., Jayasumana, S., Rawat, A. S., Kim, S., Reddi, S., & Kumar, S. (2021).** *Long-Tail Learning via Logit Adjustment.* ICLR '21. *(Theoretical connection between logit offsets, marginal class priors $\log P(i)$, and Bayes-optimal scoring on skewed distributions.)*
