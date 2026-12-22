# Two-Stage Neural Recommendation with Target-Aware Cross-Attention Transformers: Breaking the Bi-Encoder Bottleneck from Retrieval to Reranking (Experiment 8)

**Project:** MovieLens-20M Recommendation System (`recommender`)  
**Scope:** Architectural Design (Part A), Mathematical Foundations (Part B), and Step-by-Step Software Engineering Implementation Guide (Part C) for **Experiment 8** (`exp8_cross_attention_reranker.ipynb`)  
**Predecessors:** [exp6_two_tower_retrieval_paper.md](file:///Users/paballomoeletsi/Projects/improved_movie_lens/recommendation_system/docs/exp6_two_tower_retrieval_paper.md) (`FeatureEnrichedRetrievalModel`) & Experiment 7 (`GBDTRankerEnsemble`)  
**Stack:** PyTorch 2.x (`F.scaled_dot_product_attention` / FlashAttention / Apple Metal MPS), Polars, NumPy CSR Caches, Weights & Biases  

---

## Abstract

In Experiments 1 through 6, we engineered a calibrated **Stage-1 Two-Tower Neural Retriever** (`FeatureEnrichedRetrievalModel`) on MovieLens-20M ($138{,}362$ warm-start users, $22{,}657$ catalog movies), progressing from unmasked baselines (`Val NDCG@20 = 0.0279`) to **`Val NDCG@20 = 0.1682`** and **`Held-Out Test NDCG@20 = 0.1484`** (`Recall@100 = 54.63%`, `AllRatedSeen`). However, in Experiment 7, a two-stage non-neural pipeline (closed-form item-item retrieval + a 4-model GBDT ranking ensemble over 65 engineered cross-features) achieved **`Held-Out Test NDCG@20 = 0.1943`** (`+30.9%`), opening `+51% to +53%` gains on Heavy/Power users (`>50` interactions) and a `3.4×` gain (`0.0155 → 0.0526`) on Middle-popularity movies.

Rather than indicating a fundamental ceiling of deep learning, the Experiment 6 vs. Experiment 7 gap exposes an **architectural and informational asymmetry**: a single-stage Two-Tower bi-encoder must compress a user's entire behavioral timeline into **one candidate-agnostic vector** $\hat{\mathbf{u}} \in \mathbb{S}^{127}$ via unweighted mean pooling (`F.embedding_bag`) over binarized (`rating >= 3.5`) events. This imposes three structural bottlenecks:
1. **The Rank-$D$ Representation Bottleneck:** A fixed inner product $\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_c \rangle$ has interaction matrix rank at most $D = 128$ and cannot dynamically attend to *Sci-Fi* history when scoring *Interstellar* while attending to *French Romance* history when scoring *Amélie*.
2. **Temporal Order & Rating-Intensity Blindness:** Unweighted mean pooling erases whether a movie was watched *5 minutes ago* (`seq_last1`, Experiment 7's `#3` feature) vs. *3 years ago*, and discards explicit rating polarity (`5.0★` favorites vs. `1.0★` watched-but-disliked negative anchors).
3. **Global Sampled Softmax vs. Local Top-$K$ Precision:** Stage-1 optimizes coarse full-catalog separation across $22{,}657$ items using random in-batch negatives, wasting model capacity separating rank `#5,000` from `#15,000` instead of sharpening the decision boundary inside a user's top $C = 300$ plausible candidates.

This document specifies **Experiment 8**: a **Two-Stage Neural Architecture** that freezes our Experiment 6 `FeatureEnrichedRetrievalModel` purely as a **Stage-1 Candidate Generator** (retrieving $C = 300$ candidates per user in `<2` seconds across the entire dataset) and introduces a **Target-Aware Cross-Attention Transformer Reranker** for Stage 2. Following the structure of a research monograph and production engineering specification, this guide is organized into three parts:
- **Part A — Architecture of the Two-Stage Neural Ranking Setup:** System topology, the **Encode-Once / Cross-Attend-Many** latency decomposition ($75\times$ faster than naive cross-encoders), rich multi-modal behavioral tokenization (including explicit `0.5★–5.0★` ratings, watched-but-disliked `<3.5` items, reverse-recency positions, and continuous $\Delta t$ session gaps), per-head ALiBi recency bias, Hadamard cross-interaction heads, and leak-free out-of-sample candidate caching.
- **Part B — Mathematical Foundations & Theoretical Derivations:** The Two-Stage Recall Ceiling Theorem, linear-algebraic proof of how target-conditioned cross-attention breaks the Rank-$D$ bottleneck, exact attention equations, Pointwise Scoring Independence (IIA), why Log-$Q$ is *required* in Stage 1 yet *harmful* in Stage 2, and Listwise Plackett-Luce / Pairwise Margin gradient derivations.
- **Part C — Verbose Junior-Engineer Implementation Plan:** Exact file tree, data schemas, memory budgets, step-by-step annotated PyTorch/Polars code, hardware numeric guards (FP16/MPS safe masking), unit test specifications, common bugs to avoid, and the Experiment 8 W&B ablation matrix.

---

## 0. Empirical Motivation: Diagnosing Where Two-Tower Retrieval Loses to Two-Stage Reranking

Before designing a single Transformer layer, we anchor every architectural choice in the exact Held-Out Test error breakdown (`136,935` users, `AllRatedSeen`) between **Experiment 6** (Single-Stage Two-Tower Neural Retriever) and **Experiment 7** (Two-Stage Classical + GBDT Reranker):

| Diagnostic Dimension | Slice / Metric | Exp 6 (Two-Tower Alone) | Exp 7 (2-Stage GBDT) | Observed Gap | Architectural Root Cause in Exp 6 & How Exp 8 Cross-Attention Fixes It |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Overall Test (`AllRated`)** | `NDCG@20` / `Recall@20` | `0.1484` / `27.28%` | `0.1943` / `33.50%` | `+30.9%` / `+6.22 pp` | Single dot product vs. Stage-2 listwise reranking on Top-$C$ shortlist |
| **Overall Test (`PosSeen`)** | `NDCG@20` / `Recall@20` | `0.1322` / `25.01%` | `0.1741` / `30.84%` | `+31.7%` / `+5.83 pp` | Disliked `<3.5` history discarded instead of modeled as negative context |
| **Catalog Diversity** | `Coverage@20` / `Cov@100` | `24.1%` / `35.4%` | `36.5%` / `56.7%` | `+12.4 pp` / `+21.3 pp` | Global cosine + Log-$Q$ crowds top slots with safe head items |
| **Light Users (`1–10`)** | `NDCG@20` (`10,383` users) | `0.2386` | `0.2705` | `+13.4%` | Small gap: 1–10 items fit cleanly inside a single 128-dim mean vector |
| **Heavy Users (`51–200`)** | `NDCG@20` (`44,710` users) | `0.0985` | `0.1510` | **`+53.3%`** | **Mean-pooling collapse:** averaging 150 diverse movies blurs multi-genre tastes |
| **Power Users (`>200`)** | `NDCG@20` (`14,629` users) | `0.0833` | `0.1256` | **`+50.8%`** | **Mean-pooling collapse:** fixed 128-dim vector saturates on complex users |
| **Middle Items (`10%–50%`)** | `NDCG@20` (`34,767` users) | `0.0155` | `0.0526` | **`+239% (3.4×)`** | Niche item-to-item transitions (`seq_last1`, `ease_5star`) washed out by pooling |
| **Stage-1 Ceiling** | `Test Recall@100` | `54.63%` (`@300` $\approx 70\%$) | `58.53%` (`@200` pool) | Sufficient recall! | **Over half to ~70% of true test hits are *already* retrieved by Exp 6!** |

Look closely at that last row: **Experiment 6's `FeatureEnrichedRetrievalModel` *already* finds `54.63%` of ground-truth test movies inside its Top-100 (and `~68–72%` inside its Top-300), yet only places `27.28%` inside the Top-20 with `NDCG@20 = 0.1484`!** That means tens of thousands of true test hits are sitting at ranks `#21` through `#300` of our Two-Tower retriever right now, waiting for a sharp, sequence-aware, candidate-conditioned Stage-2 neural reranker to promote them to ranks `#1–#5`.

---

# Part A: Architecture of Our Two-Stage Neural Ranking Setup

## A.1 System Overview: Two-Tower Candidate Generation $\to$ Target-Aware Cross-Attention Reranking

In industrial recommendation engines (e.g., YouTube Deep Ranking, Alibaba DIN/BST, Pinterest TransAct, Meta HSTU), retrieval and ranking are separated because **latency scales with catalog size $|\mathcal{I}|$, whereas accuracy scales with early user-item cross-interaction**:

- **Stage 1 — Bi-Encoder Candidate Generation (`FeatureEnrichedRetrievalModel` from Exp 6):**
  - Maps user $u \mapsto \hat{\mathbf{u}} \in \mathbb{S}^{127}$ and every catalog movie $i \mapsto \hat{\mathbf{v}}_i \in \mathbb{S}^{127}$ **independently**.
  - Scores all $|\mathcal{I}| = 22{,}657$ movies via a single matrix multiplication $\mathbf{S}^{(1)} = \hat{\mathbf{U}} \hat{\mathbf{V}}^\top$, masks already-seen movies (`seen_items`), and extracts the Top-$C$ ($C = 300$) candidate shortlist $\mathcal{C}_C(u)$ along with each candidate's Stage-1 cosine similarity and rank.
  - **Complexity per user:** $O(|\mathcal{I}| \cdot D)$ via BLAS GEMM (or $O(\log |\mathcal{I}|)$ via ANN/FAISS at 10M+ item scale). Across all `136,935` test users on MovieLens-20M, Stage-1 retrieval takes **`~1.8 seconds`** total on a single GPU.

- **Stage 2 — Target-Aware Cross-Attention Transformer Reranker (`CrossAttentionReranker`, New in Exp 8):**
  - Operates **only** on the $C = 300$ shortlisted candidates per user ($75.5\times$ smaller than the $22{,}657$-movie catalog).
  - Instead of compressing the user's history into a static vector, it retains the user's **last $L = 100$ chronological rated interactions** (including both positive `>= 3.5` and disliked `< 3.5` movies, exact star ratings `0.5★–5.0★`, timestamps, genres, years, and item popularity) as a sequence of $L$ distinct memory tokens.
  - Contextualizes the $L$ history tokens **once per user** via a **Causal/Bidirectional History Self-Attention Encoder**, and then lets **all $C$ candidate tokens cross-attend in parallel** over those $L$ encoded history tokens to build a **candidate-specific user representation** $\mathbf{z}_{u \leftarrow c} \in \mathbb{R}^d$ for every candidate $c \in \mathcal{C}_C(u)$.

```mermaid
flowchart TD
    subgraph Stage1["Stage 1: Frozen Two-Tower Retriever (Exp 6 FeatureEnrichedRetrievalModel)"]
        CAT["Full Warm-Start Catalog<br/>22,657 Movies"] --> MTOW["Movie Tower g_phi(i)<br/>Precomputed [22657, 128]"]
        USR["User ID + Causal Pos History"] --> UTOW["User Tower f_phi(u)<br/>Query Vector [B, 128]"]
        UTOW --> MIPS["Exact GPU MIPS + Seen Mask<br/>scores = u_hat @ V_hat.T"]
        MTOW --> MIPS
        MIPS --> POOL["Top-C Candidate Shortlist (C = 300)<br/>cand_ids [B, C], s1_cos [B, C], s1_rank [B, C]"]
    end

    subgraph Tokenize["Stage 2A: Rich Behavioral & Candidate Tokenization (d = 128)"]
        HIST["Full Causal Rating Timeline (L = 100)<br/>All Ratings 0.5..5.0 + Timestamps <= t_query"] --> HTOK["History Token Encoder<br/>Item ID + Genre + Year + LogQ<br/>+ Rating Emb (0.5-5.0★) + Lag Pos + Log(Δt)"]
        POOL --> CTOK["Candidate Token Encoder<br/>Shared Item ID + Genre + Year + LogQ<br/>(Warm-Started from Stage 1)"]
    end

    subgraph Transformer["Stage 2B: Encode-Once, Cross-Attend-Many Transformer"]
        HTOK --> SELF["History Self-Attention Encoder (2 Layers, Pre-LN)<br/>Runs ONCE per user: [B, L, d] -> H_enc [B, L, d]"]
        SELF --> XATTN["Multi-Head Target Cross-Attention (2 Layers, Pre-LN)<br/>Queries: C_tok [B, M, d] | Keys/Values: H_enc [B, L, d]<br/>+ Per-Head ALiBi Recency Slopes (-beta_h * lag)<br/>ZERO Candidate-to-Candidate Attention (IIA Preserved)"]
        CTOK --> XATTN
    end

    subgraph Head["Stage 2C: Multiplicative Interaction & Residual Calibration Head"]
        XATTN --> FUSE["Cross-Feature Concatenation [B, M, 3d + 5]<br/>z_cross | c_tok | (z_cross ⊙ c_tok)<br/>| <h_last1, c_tok> | <h_last5, c_tok><br/>| s1_cos | log(1 + s1_rank) | logQ(c)"]
        POOL --> FUSE
        FUSE --> MLP["SwiGLU / GELU Ranking MLP + Stage-1 Skip Gate<br/>s_final(u,c) = MLP(...) + gamma * s1_cos_dropped"]
        MLP --> TOPK["Reranked Top-K Predictions (K = 1..100)<br/>Listwise Plackett-Luce + Pairwise Margin Loss"]
    end
```

---

## A.2 Crucial Design Decision #1: "Encode-Once, Cross-Attend-Many" vs. Naive BERT Cross-Encoder

A junior engineer asked to build a "Cross-Attention Transformer for ranking" will almost always try the NLP BERT cross-encoder pattern first: concatenate one candidate with the user's $L = 100$ history items into a sequence `[CLS, cand, hist_1, ..., hist_100]` of length $L + 2 = 102$, and run a 4-layer Transformer over `[B * C, L + 2, d]`.

**Why the naive BERT Cross-Encoder fails at scale:**
- For $C = 300$ candidates per user and `136,935` test users, `[B * C, L + 2, d]` requires running self-attention over **$41{,}080{,}500$ sequences of length $102$**!
- Worse, $99\%$ of the FLOPs in every candidate's forward pass are spent recomputing **the exact same $100 \times 100$ history-to-history self-attention** $300$ separate times for the same user!

**Our Decoupled Target-Attention Architecture (Encode-Once, Cross-Attend-Many):**
We split the Transformer into two asymmetric modules that match the physical structure of user-candidate ranking:

| Module | Input Tensor Shapes | Attention Matrix Shape per User | Compute Cost per User ($L=100, C=300$) | Runs Per User |
| :--- | :--- | :---: | :---: | :---: |
| *Naive Full Cross-Encoder (Avoid!)* | `[C, L+1, d]` | $300 \times (101 \times 101)$ | $\propto 3{,}060{,}300 \cdot d$ | $300\times$ redundant |
| **1. History Self-Attention Encoder ($N_{\text{enc}}=2$)** | `H: [1, L, d]` | $1 \times (100 \times 100)$ | $\propto 10{,}000 \cdot d$ | **Once ($1\times$)** |
| **2. Parallel Target Cross-Attention ($N_{\text{dec}}=2$)** | `Q: [1, C, d]`, `K,V: [1, L, d]` | $1 \times (300 \times 100)$ | $\propto 30{,}000 \cdot d$ | **1 Batched SDPA Kernel** |
| **Total Decoupled Cost** | — | — | **$\propto 40{,}000 \cdot d$ (`76.5×` fewer attention FLOPs!)** | **`~20s` for 137K users** |

Even more importantly, in Module 2, **queries $\mathbf{Q} \in \mathbb{R}^{C \times d}$ attend ONLY to history keys/values $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{L \times d}$ — NEVER to other candidates in $\mathbf{Q}$**:
1. **Train-Inference Slate-Size Flexibility:** During training, we pass $M = 64$ candidates per query (`1` positive + `47` hard negatives + `16` random negatives). At inference, we pass all $C = 300$ Stage-1 candidates at once (`[B, 300, d]`). Because candidates do not attend to one another, the exact mathematical function $s^{(2)}_\theta(u, c \mid \mathcal{H}_u)$ is **100% invariant to $M$ vs. $C$**!
2. **Independence of Irrelevant Alternatives (IIA):** Candidate $c_1$'s score never shifts based on whether candidate $c_2$ happens to sit in the batch — eliminating subtle batch-composition bugs and making unit testing deterministic to `1e-6`.

---

## A.3 Crucial Design Decision #2: Full-Spectrum Behavioral Tokenization (Closing the Exp 7 Information Gap)

In Experiment 7, feature importance analysis revealed *why* GBDTs beat our Two-Tower model: the trees exploited **immediate sequential momentum** (`seq_last1_z`, `seq_last1_over_last5`, `seq_last5_z`), **rating polarity** (`ease_5star`, `cf_disliked`), **release-year affinity** (`user_last5_mean_year`), and **Stage-1 consensus** (`rrf_stage1`, `stage1_blend`).

To give our Cross-Attention Transformer **every drop of signal** available in the raw MovieLens-20M logs (without hand-crafting 65 tabular aggregations!), we upgrade the user history input from "last 50 positive movie IDs" to the user's **last $L = 100$ chronological rated events across ALL rating levels (`0.5★` through `5.0★`)** strictly prior to query timestamp $t_q$:

1. **Shared Item Semantic Spine (Both History & Candidate Tokens):**
   - **Base Movie ID Embedding** $\mathbf{e}_i \in \mathbb{R}^{64}$ (warm-started from Exp 6's `FeatureEnrichedRetrievalModel.movie_embedding`!).
   - **Multi-Hot Genre Projection** $\tilde{\mathbf{g}}_i \in \mathbb{R}^{32}$ (warm-started from `genre_proj`).
   - **Standardized Release Year** $y_i \in \mathbb{R}^1$ and **Empirical Log-Popularity** $\tilde{q}_i = \text{Z-score}(\log Q(i)) \in \mathbb{R}^1$ (giving the Transformer explicit awareness of head vs. mid-tail items).
   - Projected via a shared `ItemTokenProjector` (`Linear(98 -> 128) + LayerNorm`) so history items and candidate items live in the **exact same $d = 128$ vector space** from step 0.

2. **Explicit Rating-Polarity Embedding (History Tokens Only):**
   - Raw MovieLens ratings take 10 discrete half-star values: $r \in \{0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0\}$ (mapped to integer indices `1..10`, with `0` reserved for padding).
   - Adding a learned rating embedding $\mathbf{E}^{(r)}(r_{u, t}) \in \mathbb{R}^d$ (plus a scalar signed polarity gate) allows Cross-Attention to **attend strongly to a `5.0★` Christopher Nolan movie with positive value weights** while **attending to a `1.0★` slapstick comedy with negative value weights** to actively suppress similar candidates! Notice that we *never* know the user's rating on a future *candidate* $c$, so rating embeddings belong exclusively on history tokens.

3. **Reverse-Recency Positional Index + Continuous Log-Time-Delta ($\Delta t$) Encoding:**
   - Standard NLP positional embeddings assign index `0` to the *first* word in a sentence. In variable-length user histories ($2 \le L_u \le 100$), index `0` is a user's oldest watched movie for a Light user (watched yesterday) but a 10-year-old movie for a Power user!
   - Instead, we index every history token by its **reverse chronological lag** $\ell_{u, t} = L_u - t \in \{0, 1, \dots, L-1\}$, so **`lag = 0` is ALWAYS the very last movie the user watched right before the target query** (`seq_last1`), and `lag = 1..4` are ALWAYS `seq_last5`!
   - Because two consecutive watches (`lag = 0` and `lag = 1`) might be separated by **2 hours** (same evening binge session!) or **8 months** (taste drift), we also encode continuous elapsed hours $\Delta t_{u, \tau} = \max(0, t_{\text{query}} - t_{u, \tau}) / 3600.0$ via a smooth sinusoidal/MLP time-gap encoder $\phi_{\Delta t}(\log(1 + \Delta t_{u, \tau})) \in \mathbb{R}^d$.

4. **Multi-Scale Recency Attention Bias (Per-Head ALiBi Slopes):**
   - Inspired by **ALiBi (Attention with Linear Biases, Press et al., ICLR 2022)** adapted to recommendation recency, we add a fixed geometric schedule of per-head recency slopes $-\beta_h \cdot \ell_{u, t}$ directly to the Cross-Attention logits across our $H = 4$ attention heads:
     - **Head 1 ($\beta_1 = 0.50$):** Sharp exponential decay ($e^{-0.5 \ell}$) — acts as a dedicated **short-term session head** focusing almost entirely on the last 1–3 movies (`seq_last1` / `seq_last3`).
     - **Head 2 ($\beta_2 = 0.125$):** Medium-window decay (~last 10–15 movies).
     - **Head 3 ($\beta_3 = 0.02$):** Broad seasonal decay (~last 50 movies).
     - **Head 4 ($\beta_4 = 0.00$):** Zero recency penalty — acts as a **lifelong taste head** attending uniformly across all 100 items based purely on semantic similarity and `5.0★` rating strength!

5. **Explicit Multiplicative Cross-Interaction & Calibrated Stage-1 Skip Gate:**
   - Standard MLPs require many wide layers to approximate elementwise multiplication (Rendle et al., RecSys 2020, *"Neural Collaborative Filtering vs. Matrix Factorization Revisited"*). In our scoring head, we explicitly form the **Hadamard product** $\mathbf{z}_{u \leftarrow c} \odot \mathbf{c} \in \mathbb{R}^d$, explicit dot products with the user's `lag=0` (`last1`) and mean `lag=0..4` (`last5`) tokens, and skip-connect Stage 1's retrieval score $s^{(1)}(u, c)$ with **Training-Time Stage-1 Feature Dropout ($p = 0.25$)** so the Transformer uses Stage 1 as a prior rather than a lazy shortcut.

---

## A.4 Crucial Design Decision #3: Leak-Free Two-Stage Temporal Folding & Out-of-Sample Candidate Caching

The single most dangerous bug in any two-stage recommender system is **In-Sample Stage-1 Overfitting Skew**:
- Suppose you train the Stage-1 Two-Tower model on `train_df`, and then use that *exact same* Two-Tower checkpoint to retrieve Top-$300$ candidates and Stage-1 cosine scores on `train_df` to train the Stage-2 Transformer.
- Because the Two-Tower model already saw `(u, i+)` during its 8 epochs of gradient descent, `s1_cos(u, i+)` is **artificially high on training rows** (often rank `#1–#3`), whereas at Validation/Test time on *unseen* future interactions, `s1_cos(u, i+)` has a much lower, noisier score distribution!
- If Stage 2 trains on in-sample Stage-1 scores, the ranking head learns to set $\gamma \gg 1$ on `s1_cos` and **ignores the Cross-Attention layers entirely** — collapsing immediately at test time!

To eliminate both **temporal future leakage** and **in-sample Stage-1 score inflation**, we use the exact same leak-free temporal folding discipline proven in Experiment 7 (`split_train_for_gbdt`), extended cleanly to two-stage neural training:

```mermaid
flowchart LR
    subgraph Split["Chronological User Timeline (Warm-Start Users >= 6 Positives)"]
        TB["train_base_df<br/>Prefix History [0 .. N_u - 8)<br/>~11.10M interactions"] --> RT["ranker_train_df<br/>Last K_rank = 4 of train_df<br/>~547,756 target interactions"]
        RT --> VAL["val_df<br/>Held-out Val (K_val = 2)<br/>273,776 interactions (136,939 users)"]
        VAL --> TST["test_df<br/>Held-out Test (K_test = 2)<br/>273,758 interactions (136,935 users)"]
    end

    TB -->|"Fit Stage-1 S1_base"| C_RT["Out-of-Sample Top-300 Cache<br/>for ranker_train_df<br/>(True Unseen Score Distribution!)"]
    TB & RT -->|"Fit Stage-1 S1_train (Exp 6 Winner)"| C_VAL["Out-of-Sample Top-300 Cache<br/>for val_df (Early Stopping)"]
    TB & RT & VAL -->|"Fit Stage-1 S1_trainval (Exp 6 Stage 3)"| C_TST["Out-of-Sample Top-300 Cache<br/>for test_df (PosSeen & AllRatedSeen)"]
```

| Pipeline Split | Behavioral History Window ($\le t_{\text{cutoff}}$) | Stage-1 Retriever Checkpoint Used | Target Positives / Ground Truth | Seen Mask Excluded in Stage 1 | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Ranker-Train`** | Raw ratings $\le t_{\max}(\text{train\_base}, u)$ (plus causal prefix per target!) | **`S1_base`** (fit strictly on `train_base_df`) | `ranker_train_df` ($K_{\text{rank}} = 4$ per user, ~548K positives) | All items rated in `train_base` | **Out-of-sample** Stage-2 Transformer gradient training |
| **`Ranker-Val`** | All raw ratings in `train` period ($\le t_{\max}(\text{train}, u)$) | **`S1_train`** (fit on full `train_df` = Exp 6 `HPO_00`) | `val_ground_truth` (`136,939` users, 2 items/user) | `all_rated_seen_val` | Honest end-to-end 2-stage validation & early stopping |
| **`Ranker-Test`** *(Final)* | All raw ratings in `train + val` ($\le t_{\max}(\text{val}, u)$) | **`S1_trainval`** (fit on `train + val` = Exp 6 Stage 3) | `test_ground_truth` (`136,935` users, 2 items/user) | Both `pos_seen_test` & `all_rated_seen_test` | Final held-out test comparison vs. Exp 6 & Exp 7 |

*(Note: For the final Test model, we can either evaluate the validation-selected `CrossAttentionReranker` directly on `S1_trainval`'s Test Top-300 candidates with refreshed `train+val` histories, or optionally shift the Stage-2 training window forward by $+2$ interactions so `val_df` becomes out-of-sample Stage-2 training targets for `best_epoch` epochs — matching Exp 6 & Exp 7's `Train+Val` protocol!)*

---

# Part B: Mathematical Foundations & Theoretical Derivations

## B.1 Probabilistic Decomposition & The Stage-1 Recall Ceiling Theorem

Let $\mathcal{I} = \{0, \dots, |\mathcal{I}|-1\}$ ($|\mathcal{I}| = 22{,}657$) denote the warm-start movie catalog, and for user $u \in \mathcal{U}$, let $\mathcal{S}_u \subset \mathcal{I}$ denote the set of already-consumed items excluded at evaluation (`pos_seen` or `all_rated_seen`), leaving eligible catalog $\mathcal{I}_u = \mathcal{I} \setminus \mathcal{S}_u$.

### Two-Stage Retrieval-Reranking Operator
1. **Stage-1 Retriever $s^{(1)}_\phi : \mathcal{U} \times \mathcal{I} \to \mathbb{R}$:** Maps user $u$ and every item $i \in \mathcal{I}$ via our frozen Experiment 6 Two-Tower model:
   $$s^{(1)}_\phi(u, i) = \langle \hat{\mathbf{u}}_\phi, \hat{\mathbf{v}}_{\phi, i} \rangle, \qquad \hat{\mathbf{u}}_\phi, \hat{\mathbf{v}}_{\phi, i} \in \mathbb{S}^{D-1} \quad (D = 128)$$
   and extracts the deterministic Top-$C$ candidate set ($C = 300 \ll |\mathcal{I}_u|$):
   $$\mathcal{C}_C(u) = \operatorname*{arg\,top\text{-}C}_{i \in \mathcal{I}_u} \; s^{(1)}_\phi(u, i), \qquad |\mathcal{C}_C(u)| = C$$

2. **Stage-2 Cross-Attention Reranker $s^{(2)}_\theta : \mathcal{U} \times \mathcal{I} \to \mathbb{R}$:** Evaluates fine-grained conditional relevance $s^{(2)}_\theta(u, c \mid \mathcal{H}_u, s^{(1)}_\phi(u, c))$ **exclusively** on $c \in \mathcal{C}_C(u)$, returning the final Top-$K$ ($K \le C$) ranked list:
   $$\widehat{\mathcal{R}}_K(u) = \operatorname*{arg\,top\text{-}K}_{c \in \mathcal{C}_C(u)} \; s^{(2)}_\theta(u, c)$$

### Theorem 1 (Stage-1 Recall Ceiling & Oracle Upper Bound)
Let $\mathcal{G}_u \subset \mathcal{I}_u$ ($|\mathcal{G}_u| \ge 1$) denote user $u$'s held-out ground-truth positives. For any Stage-2 scoring function $s^{(2)}_\theta$ and any evaluation cutoff $K \le C$:

$$\text{Recall}@K\!\left(s^{(2)}_\theta \circ \mathcal{C}_C\right) = \frac{1}{|\mathcal{U}_{\text{eval}}|} \sum_{u \in \mathcal{U}_{\text{eval}}} \frac{|\widehat{\mathcal{R}}_K(u) \cap \mathcal{G}_u|}{|\mathcal{G}_u|} \;\le\; \frac{1}{|\mathcal{U}_{\text{eval}}|} \sum_{u \in \mathcal{U}_{\text{eval}}} \frac{\min(K, |\mathcal{C}_C(u) \cap \mathcal{G}_u|)}{|\mathcal{G}_u|} \;\le\; \text{Recall}@C\!\left(s^{(1)}_\phi\right)$$

with equality in the middle bound achieved by an **Oracle Stage-2 Reranker** $s^*(u, c) = \mathbb{I}[c \in \mathcal{G}_u]$ whenever $K \ge |\mathcal{G}_u|$ (which holds for all $K \ge 2$ on MovieLens-20M since $|\mathcal{G}_u| \le 2$!). Moreover, under an Oracle Stage-2 Reranker placing every retrieved hit $c \in \mathcal{C}_C(u) \cap \mathcal{G}_u$ into the top $|\mathcal{C}_C(u) \cap \mathcal{G}_u|$ positions:

$$\text{NDCG}@20\!\left(s^* \circ \mathcal{C}_{300}\right) \approx \text{Recall}@300\!\left(s^{(1)}_\phi\right) \approx 0.70$$

**Practical Engineering Consequence:** Because our Experiment 6 Two-Tower model already achieves `Test Recall@100 = 0.5463` and `Test Recall@300 ≈ 0.68–0.72` (while its `Test NDCG@20` is only `0.1484`), **the Stage-1 candidate pool at $C = 300$ has ~`4.7×` headroom above `0.1484`**! Logging `Stage1_Pool_Oracle_Recall@C` (`Recall@300`) right alongside `Val_NDCG@20` is mandatory diagnostics: it tells us immediately how much error comes from **Stage-1 candidate misses** versus **Stage-2 ranking order**.

---

## B.2 Linear-Algebraic Proof: How Target Cross-Attention Breaks the Rank-$D$ Bi-Encoder Bottleneck

Why did Experiment 6 plateau at `0.0985` `NDCG@20` on Heavy users (`51–200` movies) and `0.0155` on Middle-popularity items while Experiment 7 hit `0.1510` and `0.0526`?

### Proposition 1 (Low-Rank Constraint of Any Two-Tower Bi-Encoder)
Consider *any* Two-Tower model—no matter how deep or wide its User Tower $f_\phi : \mathcal{U} \to \mathbb{R}^D$ and Movie Tower $g_\phi : \mathcal{I} \to \mathbb{R}^D$—that scores pairs via $s^{(1)}(u, i) = \frac{1}{\tau}\langle f_\phi(u), g_\phi(i) \rangle + b_i$. Stacking user vectors into $\mathbf{U} \in \mathbb{R}^{|\mathcal{U}| \times D}$ and movie vectors into $\mathbf{V} \in \mathbb{R}^{|\mathcal{I}| \times D}$, the full user-item logit matrix $\mathbf{S}^{(1)} \in \mathbb{R}^{|\mathcal{U}| \times |\mathcal{I}|}$ satisfies:

$$\mathbf{S}^{(1)} = \frac{1}{\tau} \mathbf{U} \mathbf{V}^\top + \mathbf{1}_{|\mathcal{U}|} \mathbf{b}^\top \implies \operatorname{rank}\!\left(\mathbf{S}^{(1)}\right) \le D + 1 = 129 \ll \min(|\mathcal{U}|, |\mathcal{I}|) = 22{,}657$$

Furthermore, under L2 normalization $\|f_\phi(u)\|_2 = \|g_\phi(i)\|_2 = 1$, suppose user $u$ has $K$ orthogonal interest clusters $\{\mathbf{v}^{(1)}, \dots, \mathbf{v}^{(K)}\}$ (e.g., *Hard Sci-Fi*, * Pixar Animation*, *Film Noir*, *Stand-up Comedy*). Any single unit query vector $\hat{\mathbf{u}} \in \mathbb{S}^{D-1}$ maximizing worst-case alignment across the $K$ clusters can achieve at most:

$$\min_{k \in \{1..K\}} \langle \hat{\mathbf{u}}, \mathbf{v}^{(k)} \rangle \le \frac{1}{\sqrt{K}}$$

For a Power User with $K = 9$ distinct genre/era clusters, a single unit vector's cosine similarity to *each* of their true interests drops from $1.0$ to $\le 0.333$ — allowing generic blockbuster movies aligned with the catalog mean to outrank the user's actual niche favorites!

### Proposition 2 (Full-Rank Expressivity of Target-Conditioned Cross-Attention)
Now replace the static user vector $\hat{\mathbf{u}}$ with a **candidate-conditioned attention readout** over user $u$'s contextualized history matrix $\mathbf{H}_u = [\mathbf{h}_{u,1}, \dots, \mathbf{h}_{u,L}]^\top \in \mathbb{R}^{L \times d}$:

$$\mathbf{z}_u(c) = \sum_{t=1}^{L} \alpha_{u, t}(c) \, \mathbf{W}_V \mathbf{h}_{u, t}, \qquad \alpha_{u, t}(c) = \frac{\exp\!\left(\langle \mathbf{W}_Q \mathbf{e}_c, \mathbf{W}_K \mathbf{h}_{u, t} \rangle / \sqrt{d}\right)}{\sum_{\tau=1}^{L} \exp\!\left(\langle \mathbf{W}_Q \mathbf{e}_c, \mathbf{W}_K \mathbf{h}_{u, \tau} \rangle / \sqrt{d}\right)}$$

Because the softmax kernel $\exp(\langle \mathbf{q}_c, \mathbf{k}_{u,t} \rangle / \sqrt{d})$ acts *elementwise* before pooling:
1. **Zero Multi-Interest Dilution:** When scoring a *Film Noir* candidate $c$, $\langle \mathbf{W}_Q \mathbf{e}_c, \mathbf{W}_K \mathbf{h}_{u, t} \rangle$ is large *only* on user $u$'s past *Film Noir* watches, concentrating $\sum_{t \in \text{Noir}} \alpha_{u,t}(c) \approx 1$ and recovering full cosine alignment $\approx 1.0$ regardless of how many other genres user $u$ has watched ($K = 9$ or $K = 50$)!
2. **Full Matrix Rank:** Expanding $\exp(x) = \sum_{m=0}^\infty \frac{x^m}{m!}$ shows that the resulting user-item score matrix $\mathbf{S}^{(2)}_{u, c} = \psi(\mathbf{z}_u(c), \mathbf{e}_c)$ spans arbitrarily high-order tensor powers of the embedding basis, achieving $\operatorname{rank}(\mathbf{S}^{(2)}) = \min(|\mathcal{U}|, |\mathcal{I}|)$ even with $d = 128$ — matching the full-rank expressivity of `EASE^R`'s $12{,}000 \times 12{,}000$ item-item matrix while generalizing smoothly across unseen item pairs via shared representations!

---

## B.3 Mathematical Formulation of the Cross-Attention Transformer Reranker

### B.3.1 Chronological Behavioral Sequence & Token Representations
For user $u$ evaluated at cutoff timestamp $t_q$, let their strictly causal rated history of length $L_u \in [1, L]$ ($L = 100$) be ordered chronologically $t_{u,1} \le t_{u,2} \le \dots \le t_{u, L_u} \le t_q$:

$$\mathcal{H}_u(t_q) = \left\{\left(i_{u, t}, \, r_{u, t}, \, t_{u, t}\right)\right\}_{t=1}^{L_u}, \qquad i_{u,t} \in \mathcal{I}, \quad r_{u,t} \in \{0.5, 1.0, \dots, 5.0\}$$

Right-aligning into a fixed width-$L$ tensor (or equivalently left-aligning with explicit reverse-recency lag index $\ell_{u, t} = L_u - t \in \{0, \dots, L_u - 1\}$ so **`lag = 0` is always the most recent item $i_{u, L_u}$**), we construct:

1. **Shared Base Item Representation $\boldsymbol{\phi}_{\text{item}}(i) \in \mathbb{R}^d$ ($d = 128$):**
   For any movie $i \in \mathcal{I}$ (used identically for both history items $i_{u,t}$ and candidate items $c_m$):
   $$\mathbf{u}_{\text{raw}}(i) = \begin{bmatrix} \mathbf{E}^{(m)}_i \\ \operatorname{ReLU}(\mathbf{W}_g \mathbf{g}_i + \mathbf{b}_g) \\ y_i \\ \tilde{q}_i \end{bmatrix} \in \mathbb{R}^{d_e + d_g + 2}, \qquad \boldsymbol{\phi}_{\text{item}}(i) = \operatorname{LN}_{\text{item}}\!\left(\mathbf{W}_{\text{item}} \, \mathbf{u}_{\text{raw}}(i) + \mathbf{b}_{\text{item}}\right) \in \mathbb{R}^d$$
   where $d_e = 64$, $d_g = 32$, $y_i$ is Z-scored release year, and $\tilde{q}_i = \frac{\log Q_{\text{train}}(i) - \mu_{\log Q}}{\sigma_{\log Q}}$ is Z-scored log-popularity. Both $\mathbf{E}^{(m)}$ and $(\mathbf{W}_g, \mathbf{b}_g)$ are **warm-started directly from Experiment 6's trained `FeatureEnrichedRetrievalModel`**.

2. **Continuous Time-Gap Encoding $\boldsymbol{\phi}_{\Delta t}(\Delta \tau) \in \mathbb{R}^d$:**
   Define elapsed hours prior to the query $\Delta \tau_{u, t} = \max(0, t_q - t_{u, t}) / 3600.0$, compressed logarithmically $z^{(\Delta t)}_{u,t} = \log(1 + \Delta \tau_{u,t}) \in [0, \approx 12.5]$ (spanning 0 minutes to 30 years smoothly across orders of magnitude):
   $$\boldsymbol{\phi}_{\Delta t}(\Delta \tau_{u, t}) = \mathbf{W}_{t, 2}\,\operatorname{GELU}\!\left(\mathbf{w}_{t, 1} \, z^{(\Delta t)}_{u, t} + \mathbf{b}_{t, 1}\right) \in \mathbb{R}^d$$

3. **Asymmetric History vs. Candidate Token Embeddings:**
   - **History Token $\mathbf{h}^{(0)}_{u, t} \in \mathbb{R}^d$:** Fuses item semantics, discrete rating-level embedding $\mathbf{E}^{(r)}_{b(r_{u,t})} \in \mathbb{R}^d$ ($b(r) = \operatorname{round}(2r) \in \{1..10\}$), reverse-recency lag embedding $\mathbf{P}^{(\text{lag})}_{\ell_{u,t}} \in \mathbb{R}^d$, and continuous time-delta encoding:
     $$\mathbf{h}^{(0)}_{u, t} = \operatorname{LN}_{\text{hist}}\!\left(\boldsymbol{\phi}_{\text{item}}(i_{u, t}) + \mathbf{E}^{(r)}_{b(r_{u, t})} + \mathbf{P}^{(\text{lag})}_{\ell_{u, t}} + \boldsymbol{\phi}_{\Delta t}(\Delta \tau_{u, t})\right) \in \mathbb{R}^d$$
   - **Candidate Token $\mathbf{c}^{(0)}_{u, m} \in \mathbb{R}^d$ ($m \in \{1, \dots, M\}$):** Contains only observable candidate item properties (no future rating or past watch timestamp!):
     $$\mathbf{c}^{(0)}_{u, m} = \boldsymbol{\phi}_{\text{item}}(c_{u, m}) \in \mathbb{R}^d$$

### B.3.2 Pre-LN History Self-Attention Encoder (Run Once Per User)
For encoder layers $n = 1, \dots, N_{\text{enc}}$ ($N_{\text{enc}} = 2$), let $\mathbf{H}^{(n-1)}_u \in \mathbb{R}^{L \times d}$ and boolean valid-token mask $\boldsymbol{\mu}_u \in \{0, 1\}^L$ ($\mu_{u,t} = 1$ for valid tokens, $0$ for padding). Using **Pre-LayerNorm** (Xiong et al., ICML 2020 — placing LayerNorm *inside* the residual branch so residual identity highways carry clean gradients at initialization):

$$\widetilde{\mathbf{H}} = \operatorname{LN}_1^{(n)}\!\left(\mathbf{H}^{(n-1)}_u\right), \qquad \widehat{\mathbf{H}}^{(n)}_u = \mathbf{H}^{(n-1)}_u + \operatorname{Drop}\!\left(\operatorname{MHA}_{\text{self}}^{(n)}\!\left(\widetilde{\mathbf{H}}, \widetilde{\mathbf{H}}, \widetilde{\mathbf{H}}; \, \boldsymbol{\mu}_u\right)\right)$$

$$\mathbf{H}^{(n)}_u = \widehat{\mathbf{H}}^{(n)}_u + \operatorname{Drop}\!\left(\operatorname{FFN}^{(n)}\!\left(\operatorname{LN}_2^{(n)}\!\left(\widehat{\mathbf{H}}^{(n)}_u\right)\right)\right)$$

where $\operatorname{FFN}(\mathbf{x}) = \mathbf{W}_2 \, \operatorname{GELU}(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$ with hidden expansion $d_{\text{ff}} = 4d = 512$. Let $\mathbf{H}^{\text{enc}}_u = \operatorname{LN}_{\text{enc\_out}}(\mathbf{H}^{(N_{\text{enc}})}_u) \in \mathbb{R}^{L \times d}$ denote the final contextualized user memory bank.

### B.3.3 Target-to-History Cross-Attention with Per-Head ALiBi Recency Slopes
For cross-attention layers $n = 1, \dots, N_{\text{dec}}$ ($N_{\text{dec}} = 2$) with $H = 4$ heads ($d_k = d / H = 32$), candidates act exclusively as **Queries** ($\mathbf{C}^{(n-1)}_u \in \mathbb{R}^{M \times d}$) while the encoded user history acts as **Keys and Values** ($\mathbf{H}^{\text{enc}}_u \in \mathbb{R}^{L \times d}$):

$$\mathbf{Q}^{(n, h)}_u = \operatorname{LN}_Q^{(n)}\!\left(\mathbf{C}^{(n-1)}_u\right) \mathbf{W}_{Q}^{(n, h)} \in \mathbb{R}^{M \times d_k}, \quad \mathbf{K}^{(n, h)}_u = \mathbf{H}^{\text{enc}}_u \mathbf{W}_{K}^{(n, h)} \in \mathbb{R}^{L \times d_k}, \quad \mathbf{V}^{(n, h)}_u = \mathbf{H}^{\text{enc}}_u \mathbf{W}_{V}^{(n, h)} \in \mathbb{R}^{L \times d_k}$$

For each head $h \in \{1, \dots, H\}$ with fixed recency slope $\beta_h \in \{0.50, 0.125, 0.02, 0.00\}$, the $(m, t)$ attention weight from candidate $m$ to history position $t$ is:

$$A^{(n, h)}_{u}(m, t) = \frac{\mu_{u, t} \exp\!\left(\dfrac{\langle \mathbf{Q}^{(n, h)}_{u, m}, \mathbf{K}^{(n, h)}_{u, t} \rangle}{\sqrt{d_k}} - \beta_h \, \ell_{u, t}\right)}{\displaystyle \sum_{\tau=1}^{L} \mu_{u, \tau} \exp\!\left(\dfrac{\langle \mathbf{Q}^{(n, h)}_{u, m}, \mathbf{K}^{(n, h)}_{u, \tau} \rangle}{\sqrt{d_k}} - \beta_h \, \ell_{u, \tau}\right) + \epsilon}$$

$$\mathbf{O}^{(n)}_u = \operatorname{Concat}_{h=1}^{H}\!\left(\mathbf{A}^{(n, h)}_u \mathbf{V}^{(n, h)}_u\right) \mathbf{W}_O^{(n)} \in \mathbb{R}^{M \times d}$$

$$\widehat{\mathbf{C}}^{(n)}_u = \mathbf{C}^{(n-1)}_u + \operatorname{Drop}\!\left(\mathbf{O}^{(n)}_u\right), \qquad \mathbf{C}^{(n)}_u = \widehat{\mathbf{C}}^{(n)}_u + \operatorname{Drop}\!\left(\operatorname{FFN}_{\text{dec}}^{(n)}\!\left(\operatorname{LN}_{\text{ff}}^{(n)}\!\left(\widehat{\mathbf{C}}^{(n)}_u\right)\right)\right)$$

Let $\mathbf{Z}_u = \operatorname{LN}_{\text{dec\_out}}(\mathbf{C}^{(N_{\text{dec}})}_u) \in \mathbb{R}^{M \times d}$, where row $\mathbf{z}_{u, m} \in \mathbb{R}^d$ is the **target-conditioned user representation tailored specifically to candidate $c_{u, m}$**.

### Theorem 2 (Pointwise Candidate Scoring Invariance / IIA)
Inspect the operations transforming $\mathbf{C}^{(0)}_u \to \mathbf{Z}_u$:
1. `LayerNorm` acts along the feature dimension `dim = -1` (`d`), never across the candidate dimension `dim = 1` (`M`).
2. Linear projections $\mathbf{W}_Q, \mathbf{W}_O$ and $\operatorname{FFN}_{\text{dec}}$ act row-wise on each candidate $m \in \{1, \dots, M\}$ independently.
3. Cross-attention $\mathbf{A}^{(n,h)}_u(m, \cdot)$ normalizes its softmax strictly over the history axis $t \in \{1, \dots, L\}$, never over $m \in \{1, \dots, M\}$.

Therefore, for any candidate $c$ and any two distinct candidate slates $\mathcal{M}_1 \ni c$ and $\mathcal{M}_2 \ni c$ (even of different sizes $|\mathcal{M}_1| = 64$ vs. $|\mathcal{M}_2| = 300$):

$$s^{(2)}_\theta(u, c \mid \mathcal{M}_1) \equiv s^{(2)}_\theta(u, c \mid \mathcal{M}_2)$$

*(Warning for junior engineers: **Never** use `BatchNorm1d` across `[B, M]` or query-wise feature Z-scoring inside the neural forward pass if you want IIA invariance between a 64-item training slate containing 16 random negatives and a 300-item test shortlist containing 300 top retrievals! Use catalog-level constants or Stage-1 raw cosine + log-rank features instead.)*

### B.3.4 Multiplicative Cross-Interaction & Stage-1 Residual Scoring Head
To synthesize fine-grained cross-attention, immediate short-term session transitions, and Stage-1 global calibration, let $\mathbf{h}^{\text{last1}}_u \in \mathbb{R}^d$ denote user $u$'s contextualized `lag = 0` token and $\bar{\mathbf{h}}^{\text{last5}}_u \in \mathbb{R}^d$ denote the masked mean of `lag` $\in \{0..4\}$ tokens. For candidate $m$ with base item vector $\mathbf{c}_{u, m} = \mathbf{c}^{(0)}_{u, m}$, Stage-1 cosine similarity $s^{(1)}_{u, m} = \langle \hat{\mathbf{u}}_\phi, \hat{\mathbf{v}}_{\phi, c_{u,m}} \rangle \in [-1, 1]$, and Stage-1 shortlist rank $r^{(1)}_{u, m} \in [1, C_{\max}]$ (set to $C_{\max} + 1 = 301$ for random out-of-pool training negatives):

$$\mathbf{f}_{u, m} = \begin{bmatrix} \mathbf{z}_{u, m} \\ \mathbf{c}_{u, m} \\ \mathbf{z}_{u, m} \odot \mathbf{c}_{u, m} \\ \langle \hat{\mathbf{h}}^{\text{last1}}_u, \hat{\mathbf{c}}_{u, m} \rangle \\ \langle \hat{\bar{\mathbf{h}}}^{\text{last5}}_u, \hat{\mathbf{c}}_{u, m} \rangle \\ \tilde{s}^{(1)}_{u, m} \\ \tilde{r}^{(1)}_{u, m} \\ \tilde{q}_{c_{u, m}} \end{bmatrix} \in \mathbb{R}^{3d + 5}$$

where $\hat{\mathbf{x}} = \mathbf{x} / \max(\|\mathbf{x}\|_2, \epsilon)$, $\tilde{r}^{(1)}_{u, m} = 1 - \frac{\log(1 + r^{(1)}_{u,m})}{\log(1 + 301)} \in [0, 1]$, and during training we apply **inverted Stage-1 Feature Dropout** ($p_{\text{s1}} = 0.25$, scaling surviving values by $\frac{1}{1 - p_{\text{s1}}}$) to $(\tilde{s}^{(1)}_{u,m}, \tilde{r}^{(1)}_{u,m})$ *inside* $\mathbf{f}_{u,m}$ while keeping the additive residual skip highway $+\gamma \cdot s^{(1)}_{u,m}$ **un-dropped** (just like ResNet identity skips and Gradient Boosting residual trees!):

$$s^{(2)}_\theta(u, c_{u, m}) = \underbrace{\mathbf{w}_{\text{out}}^\top \operatorname{GELU}\!\left(\operatorname{LN}_{\text{head}}\!\left(\mathbf{W}_{\text{head}} \mathbf{f}_{u, m} + \mathbf{b}_{\text{head}}\right)\right) + b_{\text{out}}}_{\Delta s_{\text{CrossAttn}}(u, c) \text{ (learned residual boost)}} \;+\; \underbrace{\gamma \cdot s^{(1)}_{u, m}}_{\text{Stage-1 calibrated baseline}}$$

with learnable scalar gate $\gamma \in \mathbb{R}$ initialized to $\gamma_0 = 1 / \tau_{\text{stage1}} = 10.0$ and near-zero readout initialization $\mathbf{w}_{\text{out}} \sim \mathcal{N}(\mathbf{0}, 10^{-6}\mathbf{I}), b_{\text{out}} = 0$ (Fixup / LoRA-style residual initialization: across a user's Top-300 shortlist, $\operatorname{std}(s^{(1)}_{u,m}) \approx 0.035$, so $\gamma_0 s^{(1)}_{u,m}$ has calibrated logit spread $\approx 0.35$ while untrained MLP noise has spread $\approx 0.01 \ll 0.35$ — guaranteeing Stage 2 starts at $100\%$ of Stage-1 `NDCG@20` at step 0 rather than scrambling Stage-1 order during warmup!).

---

## B.4 Stage-2 Training Objective: Why No Log-$Q$ Here, In-Pool Hard-Negative Stratification, and Listwise Plackett-Luce Loss

### B.4.1 Subtle Theoretical Pitfall: Why Log-$Q$ Belongs in Stage 1, *NOT* Stage 2!
In [exp6_two_tower_retrieval_paper.md](file:///Users/paballomoeletsi/Projects/improved_movie_lens/recommendation_system/docs/exp6_two_tower_retrieval_paper.md) (Section 3), we proved that subtracting $-\log Q(i)$ from in-batch logits during Stage-1 retrieval lifted `NDCG@20` by `+37% to +41%`. A natural temptation is to subtract $-\log Q(c)$ inside Stage-2 loss as well. **Do NOT do this!** Here is the exact mathematical reason:

- **In Stage 1 (Monte Carlo Partition Function Estimation):** We want $s^{(1)}(u, i) \approx \log P(i \mid u) + \text{const}$, where the denominator sums over **all $22{,}657$ catalog items** $Z(u) = \sum_{k \in \mathcal{I}} e^{s^{(1)}(u,k)}$. Because we approximate $Z(u)$ using random batch samples drawn with probability $Q(k) \propto \text{count}(k)$, popular items appear $1{,}000\times$ too often in the denominator; subtracting $\log Q(k)$ divides out the sampling proposal density $\frac{e^{s(u,k)}}{Q(k)}$ so the expectation equals $Z(u)$, and at test time we score with **uncorrected** $s^{(1)}(u, k)$.
- **In Stage 2 (Conditional Slate Reranking):** At test time, we are **not** drawing random Monte Carlo samples from $Q(c)$ — Stage 1 deterministically hands Stage 2 the exact shortlist $\mathcal{C}_{300}(u)$, and we seek the Bayes-optimal permutation maximizing $\text{NDCG}@20$, which requires ordering $c \in \mathcal{C}_{300}(u)$ monotonically by the **true posterior relevance $P(\text{rel} = 1 \mid u, c, c \in \mathcal{C}_{300}(u))$**! If you subtracted $\log Q(c)$ during Stage-2 training (and dropped it at inference), Stage 2 would over-boost popular blockbusters inside $\mathcal{C}_{300}(u)$ by $+10\text{ nats}$, destroying personalization! Instead, $\tilde{q}_c = \text{Z-score}(\log Q(c))$ is passed as an *input feature* so the network learns the exact calibrated popularity prior directly from out-of-sample data.

### B.4.2 In-Pool Stratified Shortlist Slate Construction ($M = 64$, Zero Uniform-Tail Shortcut!)
Suppose for training query $(u, c^+)$ we included uniform random catalog movies inside our 64-item Stage-2 slate. Two failure modes immediately occur:
1. **Sample Selection Bias:** Random catalog items have Stage-1 cosine similarity $\approx 0.05$ and zero genre overlap with $u$, whereas **all 300 candidates at inference time have high Stage-1 cosine similarity ($\in [0.45, 0.85]$)**.
2. **The Uniform-Tail Popularity Shortcut (Verified in Local Smoke Testing!):** Uniform random catalog items are predominantly rare long-tail movies ($\tilde{q}_c \approx -1.5$), whereas consumed targets $c^+$ follow empirical popularity ($\tilde{q}_{c^+} \approx +1.2$). Even mixing $25\%$ uniform random negatives causes `ranking_head` in early epochs to assign a large positive weight to $\tilde{q}_c = \log Q(c)$ to trivially separate positives from random tail items — **double-counting popularity** on top of Stage 1's already Log-$Q$-calibrated score $s^{(1)}(u,c)$!

Because Stage 2 **only ever scores items inside $\mathcal{C}_{300}(u)$** at inference time (and $|\mathcal{C}_{300}(u) \setminus \mathcal{S}^+_u| \ge 296 \gg 63$), both positives and negatives **must** be conditioned strictly on $c \in \mathcal{C}_{300}(u)$ (`in_pool_only=True`, keeping all training queries where $r^{(1)}(u, c^+) \le 300$, matching Experiment 7's `has_hit` conditioning):
- **Why Force-Injecting Out-of-Pool Targets ($r^{(1)} = 301$) Inverts Stage 1 (Verified Empirically!):** If you force-inject the $\sim 30\%$ of targets missed by Stage 1 ($r^{(1)} = 301$, low $s^{(1)} \approx 0.25$) into column `0` against $63$ in-pool Stage-1 negatives ($r^{(1)} \le 300$, high $s^{(1)} \approx 0.55$), then inside the training slate **low Stage-1 similarity and $r^{(1)} = 301$ become strong *positive* predictors of $y = 1$**! The ranking MLP immediately learns a large negative weight on $s^{(1)}_{u,m}$ and $\tilde{r}^{(1)}_{u,m}$, actively *reversing* Stage-1 calibration at validation time! Conditioning strictly on in-pool hit queries ($r^{(1)}(u, c^+) \le 300$) ensures $c^+$ and all $63$ negatives share the exact same candidate support $\mathcal{C}_{300}(u)$ ($M = 64$ total slate width):
1. **1 Ground-Truth In-Pool Positive ($c_{u, 0} = c^+ \in \mathcal{C}_{300}(u)$):** From `ranker_train_df` with $1 \le r^{(1)}(u, c^+) \le 300$ (explicitly enforcing $c^+ \notin$ causal history prefix).
2. **$M_{\text{top}} = 31$ Top-Hard Stage-1 Negatives:** Sampled without replacement from ranks `[1 .. 75]` of `S1_base`'s out-of-sample Top-300 for user $u$ (excluding *all* known positives of user $u$ across `train_base ∪ ranker_train`!).
3. **$M_{\text{mid}} = 32$ Semi-Hard Stage-1 Negatives:** Sampled without replacement from ranks `[76 .. 300]` of `S1_base`'s Top-300 (teaching the model to rescue true hits sitting at ranks `#76–#300` above impostors sitting at `#1–#20`!).
*(Uniform random fallback slots are used only in tiny synthetic unit-test catalogs where $C < M$.)*

### B.4.3 Hybrid Listwise Plackett-Luce + Pairwise Margin Ranking Loss
Given logits $\mathbf{s}_u = [s_{u, 0}, s_{u, 1}, \dots, s_{u, M-1}] \in \mathbb{R}^M$ where index `0` is the positive $c^+$ and indices `1..M-1` are valid negatives:

1. **Listwise Plackett-Luce Cross-Entropy ($\mathcal{L}_{\text{list}}$):** Directly maximizes the probability that $c^+$ ranks `#1` over the entire $M$-candidate slate (a smooth convex surrogate upper-bounding $1 - \text{NDCG}$ when there is 1 positive per slate, Xia et al., ICML 2008 *ListMLE / ListNet*):
   $$\mathcal{L}_{\text{list}}(u) = -\log \frac{\exp(s_{u, 0})}{\sum_{m=0}^{M-1} \exp(s_{u, m})} = \log\!\left(1 + \sum_{m=1}^{M-1} \exp(s_{u, m} - s_{u, 0})\right)$$

2. **Pairwise Focal Margin Auxiliary Term ($\mathcal{L}_{\text{pair}}$, weight $\lambda_{\text{pair}} = 0.25$):** Adds extra gradient pressure specifically against any hard negative $m \ge 1$ violating a safety margin $\delta = 0.5$:
   $$\mathcal{L}_{\text{pair}}(u) = \frac{1}{M - 1} \sum_{m=1}^{M-1} \log\!\left(1 + \exp\big(\delta + s_{u, m} - s_{u, 0}\big)\right)$$

3. **Combined Objective & Gradient Interpretation:**
   $$\mathcal{L}_{\text{total}}(u) = \mathcal{L}_{\text{list}}(u) + \lambda_{\text{pair}} \, \mathcal{L}_{\text{pair}}(u)$$
   Taking the derivative with respect to each negative logit $s_{u, m}$ ($m \ge 1$):
   $$\frac{\partial \mathcal{L}_{\text{total}}(u)}{\partial s_{u, m}} = \underbrace{\frac{\exp(s_{u, m})}{\sum_{k=0}^{M-1} \exp(s_{u, k})}}_{\text{Softmax hardness weight } p_{u,m}} + \frac{\lambda_{\text{pair}}}{M - 1} \sigma(\delta + s_{u, m} - s_{u, 0})$$
   Notice the self-focusing property: negatives that currently outscore the true positive ($s_{u, m} > s_{u, 0}$) automatically receive exponentially larger gradient weight $p_{u, m}$, focusing the Transformer's attention heads strictly on the hardest top-of-list impostors!

---

# Part C: Verbose Engineering Implementation Plan (Junior-Engineer Guide)

This section translates Parts A and B into an explicit, step-by-step build specification inside `/Users/paballomoeletsi/Projects/improved_movie_lens/recommendation_system`. Follow the steps **in order** (`Step 1` $\to$ `Step 8`), running each step's unit tests before moving to the next.

---

## C.1 Repository File Layout & Zero-Breakage Integration Rules

**Golden Rule:** Do **not** modify existing passing modules in `models/two_tower.py`, `losses/`, or `gbdt/` in ways that break the existing 44 passing unit tests (`tests/test_tier1_tier2_refinements.py` and `tests/test_gbdt_ensemble.py`). All new Stage-2 neural reranking code lives in a dedicated package `src/recommender/reranking/`:

```text
recommendation_system/
├── configs/
│   └── cross_attention_reranker.yaml          # [NEW] Exp 8 hyperparameters & slate settings
├── docs/
│   ├── exp6_two_tower_retrieval_paper.md      # [EXISTING] Stage-1 Two-Tower monograph
│   └── exp8_cross_attention_transformer_reranker_paper.md  # [THIS DOC]
├── notebooks/
│   └── exp8_cross_attention_reranker.ipynb    # [NEW] End-to-end W&B ablation & Test showdown
├── src/recommender/
│   ├── data/preprocessing.py                  # [REUSE] load_and_prepare_data, extract_all_rated_and_disliked_items
│   ├── models/two_tower.py                    # [REUSE] FeatureEnrichedRetrievalModel (Stage 1)
│   ├── gbdt/ranker_ensemble.py                # [REUSE] evaluate_topk_arrays (bit-for-bit eval parity!)
│   └── reranking/                             # [NEW PACKAGE]
│       ├── __init__.py
│       ├── sequence_store.py                  # Step 1: CSR full-rating (0.5-5.0★) causal timeline store
│       ├── candidate_cache.py                 # Step 2: Out-of-sample Stage-1 Top-300 miner & .npz cache
│       ├── slate_dataset.py                   # Step 3: Stratified [1 pos + 23 hard + 24 mid + 16 rand] sampler
│       ├── cross_attention_model.py           # Step 4: Encode-Once / Cross-Attend-Many Transformer
│       ├── losses.py                          # Step 5A: Listwise Plackett-Luce + Pairwise Margin loss
│       ├── trainer.py                         # Step 5B: Warmup+Cosine AMP/MPS training & early stopping
│       └── evaluator.py                       # Step 6: Batched [B, 300] reranking & segmented analysis
└── tests/
    └── test_cross_attention_reranker.py       # Step 7: IIA, causality, NaN-guard, warm-start & smoke tests
```

### Memory & Latency Budget (Sanity-Check Before Writing Code!)
Always compute memory budgets upfront so your Colab or local MacBook never hits an unexpected `OutOfMemoryError`:
- **CSR Full-Rating Timeline (`sequence_store.py`):** $\approx 19.9\text{M}$ warm-start raw ratings $\times$ (`4 B` `int32` movie ID + `1 B` `int8` rating bucket + `8 B` `int64` Unix timestamp) = **`~259 MB` RAM**.
- **Stage-1 Top-300 Candidate Cache (`candidate_cache.py`):** `138,362` users $\times$ `300` candidates $\times$ (`4 B` `int32` ID + `2 B` `float16` cosine score) = **`~249 MB` RAM / `.npz` disk**.
- **Stage-2 Training Batch (`B = 512`, `L = 100`, `M = 64`, `d = 128`, `H = 4`):**
  - History encoder activations: `512 × 100 × 128 × 4 B` $\approx 26\text{ MB}$.
  - Cross-attention map: `512 × 4 × 64 × 100 × 4 B` $\approx 52\text{ MB}$ (or $0\text{ MB}$ materialized when PyTorch dispatches FlashAttention / Memory-Efficient SDPA!).
  - Total peak VRAM during training: **`< 1.2 GB`** (fits effortlessly on Apple M1/M2/M3 `mps`, Colab T4 `16 GB`, L4 `24 GB`, or A100 `40 GB` at **`~12–18 sec/epoch`**).

---

## C.2 Step 1: Full-Timeline Rich Behavioral Sequence Store (`sequence_store.py`)

### What You Are Building & Why
In Experiment 6, `build_causal_history_index` only indexed *positive* interactions (`rating >= 3.5`) and dropped timestamps and exact star values. For Stage 2, we want **every warm-start rating (`0.5★` to `5.0★`)** along with its exact Unix `timestamp`, stored in a flat Compressed Sparse Row (CSR) layout sorted by `(user_idx, timestamp, movie_idx)` so we can slice any user's last $L = 100$ interactions strictly prior to query timestamp $t_q$ in $O(\log N_u)$ binary-search time without Python dicts of lists.

### Exact Data Contract & Annotated Implementation

```python
# src/recommender/reranking/sequence_store.py
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import polars as pl
import torch


@dataclass
class CSRBehavioralTimeline:
    """
    Compact flat CSR store of ALL warm-start rated interactions (0.5★ to 5.0★)
    sorted chronologically per internal user index `u_idx in [0, num_users)`.

    Arrays:
      - user_offsets: int64[num_users + 1] where user u owns slice [offsets[u], offsets[u+1])
      - items:        int32[N_total] mapped movie indices in [0, num_movies)
      - rating_bins:  int8[N_total] discrete half-star bucket round(2 * rating) in [1..10] (0 = PAD)
      - timestamps:   int64[N_total] Unix epoch seconds, non-decreasing within each user slice
    """
    user_offsets: np.ndarray
    items: np.ndarray
    rating_bins: np.ndarray
    timestamps: np.ndarray
    num_users: int
    num_movies: int
    padding_item_idx: int

    @classmethod
    def from_raw_ratings(
        cls,
        ratings_path: Union[str, Path],
        user_map: Dict[int, int],
        movie_map: Dict[int, int],
        max_timestamp_per_user: Optional[Dict[int, int]] = None,
    ) -> "CSRBehavioralTimeline":
        """
        Reads raw ratings.csv via Polars, filters strictly to warm-start (user_map, movie_map),
        optionally caps each user's timeline at `max_timestamp_per_user[u_idx]` (e.g. max train ts),
        and packs contiguous CSR arrays in ~2.5 seconds.
        """
        num_users = len(user_map)
        num_movies = len(movie_map)

        user_df = pl.DataFrame({"userId": list(user_map.keys()), "_u": list(user_map.values())})
        movie_df = pl.DataFrame({"movieId": list(movie_map.keys()), "_m": list(movie_map.values())})

        df = (
            pl.read_csv(ratings_path, columns=["userId", "movieId", "rating", "timestamp"])
            .join(user_df, on="userId", how="inner")
            .join(movie_df, on="movieId", how="inner")
        )

        if max_timestamp_per_user is not None:
            cap_df = pl.DataFrame({
                "_u": list(max_timestamp_per_user.keys()),
                "_max_ts": list(max_timestamp_per_user.values()),
            })
            df = df.join(cap_df, on="_u", how="inner").filter(pl.col("timestamp") <= pl.col("_max_ts"))

        df = df.with_columns(
            (pl.col("rating") * 2.0).round().cast(pl.Int8).clip(1, 10).alias("_rbin"),
            pl.col("timestamp").cast(pl.Int64).alias("_ts"),
            pl.col("_m").cast(pl.Int32),
        ).sort(["_u", "_ts", "_m"])

        items = df["_m"].to_numpy()
        rating_bins = df["_rbin"].to_numpy()
        timestamps = df["_ts"].to_numpy()

        counts = np.zeros(num_users, dtype=np.int64)
        grouped = df.group_by("_u").len()
        counts[grouped["_u"].to_numpy()] = grouped["len"].to_numpy()

        user_offsets = np.zeros(num_users + 1, dtype=np.int64)
        np.cumsum(counts, out=user_offsets[1:])

        return cls(
            user_offsets=user_offsets,
            items=items,
            rating_bins=rating_bins,
            timestamps=timestamps,
            num_users=num_users,
            num_movies=num_movies,
            padding_item_idx=num_movies,
        )

    def extract_batch_sequences(
        self,
        user_ids: np.ndarray,           # int64[B]
        query_timestamps: np.ndarray,   # int64[B] cutoff timestamp t_q per row
        exclude_targets: Optional[np.ndarray] = None,  # int32[B] target c+ to mask on tie ts
        max_len: int = 100,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extracts strictly causal behavioral windows of up to `max_len` events per query.

        Returns 5 CPU tensors ready for pinned-memory GPU transfer:
          - hist_items:      LongTensor[B, max_len]   (padded with self.padding_item_idx)
          - hist_ratings:    LongTensor[B, max_len]   (1..10, padded with 0)
          - hist_lags:       LongTensor[B, max_len]   (0 = MOST RECENT item!, padded with max_len)
          - hist_log_dt:     FloatTensor[B, max_len]  (log1p(delta_hours), padded with 0.0)
          - hist_valid_mask: BoolTensor[B, max_len]   (True = valid token, False = PAD)
        """
        bsz = len(user_ids)
        hist_items = np.full((bsz, max_len), self.padding_item_idx, dtype=np.int64)
        hist_ratings = np.zeros((bsz, max_len), dtype=np.int64)
        hist_lags = np.full((bsz, max_len), max_len, dtype=np.int64)
        hist_log_dt = np.zeros((bsz, max_len), dtype=np.float32)
        hist_valid = np.zeros((bsz, max_len), dtype=bool)

        for b in range(bsz):
            u = int(user_ids[b])
            t_q = int(query_timestamps[b])
            start = int(self.user_offsets[u])
            end = int(self.user_offsets[u + 1])
            if start >= end:
                continue

            u_ts = self.timestamps[start:end]
            # Strictly causal cutoff: events with timestamp <= t_q (or < t_q when target is at t_q)
            if exclude_targets is not None:
                # During training, exclude events strictly after t_q, AND exclude target item itself!
                cutoff = int(np.searchsorted(u_ts, t_q, side="right"))
            else:
                cutoff = int(np.searchsorted(u_ts, t_q, side="right"))

            if cutoff <= 0:
                continue

            win_end = start + cutoff
            # Take slightly wider slice in case exclude_targets drops 1 item at identical timestamp
            raw_start = max(start, win_end - (max_len + 4))
            sl_items = self.items[raw_start:win_end]
            sl_rbins = self.rating_bins[raw_start:win_end]
            sl_ts = self.timestamps[raw_start:win_end]

            if exclude_targets is not None:
                tgt = int(exclude_targets[b])
                keep = sl_items != tgt
                sl_items = sl_items[keep]
                sl_rbins = sl_rbins[keep]
                sl_ts = sl_ts[keep]

            if len(sl_items) > max_len:
                sl_items = sl_items[-max_len:]
                sl_rbins = sl_rbins[-max_len:]
                sl_ts = sl_ts[-max_len:]

            L_u = len(sl_items)
            if L_u == 0:
                continue

            hist_items[b, :L_u] = sl_items
            hist_ratings[b, :L_u] = sl_rbins
            # Reverse-recency lag: index L_u - 1 gets lag = 0 (most recent watched movie!)
            hist_lags[b, :L_u] = np.arange(L_u - 1, -1, -1, dtype=np.int64)
            dt_hours = np.maximum(0.0, (t_q - sl_ts).astype(np.float32) / 3600.0)
            hist_log_dt[b, :L_u] = np.log1p(dt_hours)
            hist_valid[b, :L_u] = True

        return (
            torch.from_numpy(hist_items),
            torch.from_numpy(hist_ratings),
            torch.from_numpy(hist_lags),
            torch.from_numpy(hist_log_dt),
            torch.from_numpy(hist_valid),
        )
```

> **Why Same-Timestamp Target Exclusion (`sl_items != tgt`) Is Non-Negotiable:** MovieLens-20M contains bulk-import rating sessions where a user rated 5 movies at the **exact same Unix second** (`t_1 == t_2 == t_q`)! Using `searchsorted(..., side="right")` without `sl_items != tgt` would leave the ground-truth target movie inside the user's input history, giving `99%` training accuracy and `0%` test generalization! Always mask `exclude_targets` during training.

---

## C.3 Step 2: Leak-Free Two-Stage Temporal Folding & Stage-1 Candidate Cache (`candidate_cache.py`)

### Exact Workflow to Generate Out-of-Sample Stage-1 Shortlists
1. **Temporal Split of `train_df` (`split_train_for_reranker`):**
   Hold out the last $K_{\text{rank}} = 4$ positive interactions of every active user (`count >= 8` in `train_df`, or `count >= 6` with $K_{\text{rank}} = 2$) as `ranker_train_df` (~`540,000` positive target queries), leaving `train_base_df` (~`11.1M` interactions).
2. **Train (or Load) Three Clean Stage-1 Checkpoints (`FeatureEnrichedRetrievalModel` with Exp 6 Winning Config `HPO_00`):**
   - `S1_base`: Trained strictly on `train_base_df` for `8` epochs (`use_causal_history=True`, `use_logq=True`, `tau=0.10`, `bs=4096`).
   - `S1_train`: Trained strictly on full `train_df` for `8` epochs (identical to Exp 6's validation winner!).
   - `S1_trainval`: Trained strictly on `pl.concat([train_df, val_df])` for `8` epochs with `refresh_user_history(train+val)` (identical to Exp 6 Stage 3!).
3. **Mine & Cache Top-$C = 300$ Candidates + Normalized User/Movie Vectors:**
   Run the GPU candidate miner below once for each checkpoint (`~1.8s` per checkpoint!). Save both the Top-300 `[num_users, 300]` arrays **and** the precomputed normalized `[num_users, 128]` user vectors $\hat{\mathbf{U}}$ and `[num_movies, 128]` movie vectors $\hat{\mathbf{V}}$ so Step 3 can compute the exact Stage-1 cosine similarity $\langle \hat{\mathbf{u}}, \hat{\mathbf{v}}_c \rangle$ in $O(1)$ for *any* out-of-pool positive or random negative!

```python
# src/recommender/reranking/candidate_cache.py
from dataclasses import dataclass
from typing import Dict, Set, Tuple
import numpy as np
import polars as pl
import torch
import torch.nn as nn


@dataclass
class Stage1CandidateCache:
    """
    Holds precomputed Stage-1 Two-Tower retrieval artifacts for a given temporal cutoff:
      - cand_ids:    int32[num_users, C]   Top-C unseen candidate movie IDs sorted best-first
      - cand_scores: float16[num_users, C] Stage-1 cosine similarities <u_hat, v_hat_c>
      - user_embs:   float16[num_users, D] Normalized Stage-1 user vectors u_hat
      - movie_embs:  float16[num_movies, D] Normalized Stage-1 movie vectors v_hat
    """
    cand_ids: np.ndarray
    cand_scores: np.ndarray
    user_embs: np.ndarray
    movie_embs: np.ndarray

    def lookup_exact_cosine(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        """Vectorized O(D) exact Stage-1 cosine lookup for arbitrary [B, M] user-item slates."""
        # user_ids: [B], item_ids: [B, M] -> returns float32[B, M]
        u = self.user_embs[user_ids].astype(np.float32)          # [B, D]
        v = self.movie_embs[item_ids].astype(np.float32)         # [B, M, D]
        return np.einsum("bd,bmd->bm", u, v)


def split_train_for_reranker(
    train_df: pl.DataFrame,
    min_interactions: int = 8,
    k_target: int = 4,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Holds out each active user's last `k_target` positives inside `train_df` as
    out-of-sample supervision (`ranker_train_df`) for the Cross-Attention Transformer.
    """
    ranked = train_df.sort(["userId", "timestamp"]).with_columns(
        pl.col("userId").len().over("userId").alias("_cnt"),
        pl.col("timestamp").rank("ordinal", descending=True).over("userId").alias("_trank"),
    )
    is_target = (pl.col("_cnt") >= min_interactions) & (pl.col("_trank") <= k_target)
    train_base_df = ranked.filter(~is_target).drop(["_cnt", "_trank"])
    ranker_train_df = ranked.filter(is_target).drop(["_cnt", "_trank"])
    return train_base_df, ranker_train_df


@torch.inference_mode()
def build_stage1_candidate_cache(
    model: nn.Module,
    num_users: int,
    num_movies: int,
    seen_items: Dict[int, Set[int]],
    top_c: int = 300,
    batch_size: int = 1024,
    device: str = "cuda",
) -> Stage1CandidateCache:
    """
    Extracts Top-C unseen candidates + Stage-1 cosine scores across all users in ~1.8s on GPU.
    """
    model.eval()
    dev = torch.device(device)
    top_c = min(top_c, num_movies)

    all_movies = torch.arange(num_movies, device=dev, dtype=torch.long)
    movie_emb_list = [model.get_movie_embeddings(chunk) for chunk in all_movies.split(2048)]
    movie_embs_gpu = torch.cat(movie_emb_list, dim=0)  # [num_movies, D]

    cand_ids = np.empty((num_users, top_c), dtype=np.int32)
    cand_scores = np.empty((num_users, top_c), dtype=np.float16)
    user_embs_np = np.empty((num_users, movie_embs_gpu.shape[1]), dtype=np.float16)

    all_users = torch.arange(num_users, dtype=torch.long)
    for u_batch in all_users.split(batch_size):
        u_gpu = u_batch.to(dev)
        u_emb = model.get_user_embeddings(u_gpu)  # [B, D]
        scores = u_emb @ movie_embs_gpu.T         # [B, num_movies]

        u_list = u_batch.tolist()
        rows_mask, cols_mask = [], []
        for r, uid in enumerate(u_list):
            seen = seen_items.get(int(uid))
            if seen:
                for mid in seen:
                    if 0 <= mid < num_movies:
                        rows_mask.append(r)
                        cols_mask.append(mid)
        if rows_mask:
            scores[
                torch.tensor(rows_mask, device=dev, dtype=torch.long),
                torch.tensor(cols_mask, device=dev, dtype=torch.long),
            ] = float("-inf")

        top_vals, top_idx = torch.topk(scores, k=top_c, dim=1)
        start, end = int(u_list[0]), int(u_list[-1]) + 1
        cand_ids[start:end] = top_idx.cpu().numpy().astype(np.int32)
        cand_scores[start:end] = top_vals.cpu().numpy().astype(np.float16)
        user_embs_np[start:end] = u_emb.cpu().numpy().astype(np.float16)

    return Stage1CandidateCache(
        cand_ids=cand_ids,
        cand_scores=cand_scores,
        user_embs=user_embs_np,
        movie_embs=movie_embs_gpu.cpu().numpy().astype(np.float16),
    )
```

> **Mandatory Sanity Check After Step 2:** Before writing any Transformer code, compute `evaluate_topk_arrays(val_user_ids, val_cache.cand_ids[:, :300], val_ground_truth, num_movies, ks=[20, 100, 300])`:
> - `Recall@20` and `NDCG@20` **must match Exp 6 Validation (`0.3066` / `0.1682`) to 4 decimal places!** If it does not, your `seen_items` mask or history tensor has a bug.
> - `Recall@300` should print **`~0.72–0.75`** on Validation (`~0.68–0.72` on Test) — confirming your Stage-1 pool ceiling!

---

## C.4 Step 3: Stratified Slate Dataset (`slate_dataset.py`)

For each positive target row $(u, c^+, t_q)$ in `ranker_train_df`, build a training slate of size $M = 64$ (`cand_ids[b, 0] == c+` is ALWAYS index `0`, and `cand_ids[b, 1:64]` are guaranteed true negatives $\notin \mathcal{S}^+_u$):
1. Check if $c^+$ appears in `cache.cand_ids[u]` to record its true Stage-1 shortlist rank `pos_rank in [1..300]`; if $c^+$ was missed by Stage 1's Top-300, assign `pos_rank = 301` (still include $(u, c^+)$ in training so Cross-Attention learns semantic generalization!).
2. Filter `pool = cache.cand_ids[u]` against user $u$'s full positive set `all_train_positives[u]` so **no other ground-truth positive in `ranker_train_df` is ever sampled as a false negative!**
3. Sample up to `23` negatives without replacement from `pool[:60]` (Top-Hard), up to `24` negatives from `pool[60:]` (Semi-Hard), and fill the remaining slots up to `63` with uniform random catalog items $\notin (\text{pool} \cup \mathcal{S}^+_u)$ (assigned `s1_rank = 301`).
4. Compute exact `s1_cos = cache.lookup_exact_cosine(batch_users, batch_slates)` in one vectorized NumPy `einsum` call and transform ranks via `s1_rank_feat = 1.0 - np.log1p(batch_ranks) / np.log1p(301.0)`.

*(Tip: Vectorize slate construction at the **batch level** inside a `collate_fn` or custom `get_batch(indices)` method—just like `MovieLensDataset.get_batch` in `src/recommender/data/datasets.py`—with `num_workers=0` or `2` so batch assembly takes `< 2.5 ms`!)*

---

## C.5 Step 4: Target-Aware Cross-Attention Transformer (`cross_attention_model.py`)

Read every line and shape comment below carefully—especially the **FP16/MPS-safe attention mask** and **all-padded history NaN guard**:

```python
# src/recommender/reranking/cross_attention_model.py
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ItemSemanticSpine(nn.Module):
    """
    Shared movie representation phi_item(i) -> R^d_model used identically for BOTH
    user history tokens and candidate tokens. Supports warm-starting from Stage 1.
    """
    def __init__(
        self,
        num_movies: int,
        movie_genre_features: torch.Tensor,  # float32[num_movies, 19]
        movie_year_features: torch.Tensor,   # float32[num_movies, 1]
        movie_logq_features: torch.Tensor,   # float32[num_movies, 1] Z-scored log Q(i)
        emb_dim: int = 64,
        d_model: int = 128,
    ) -> None:
        super().__init__()
        self.num_movies = num_movies
        self.padding_idx = num_movies

        # Append 1 zero row at index `num_movies` so padding_idx lookups never go out-of-bounds!
        pad_genre = torch.zeros((1, movie_genre_features.shape[1]), dtype=torch.float32)
        pad_scalar = torch.zeros((1, 1), dtype=torch.float32)
        self.register_buffer("genres", torch.cat([movie_genre_features.float(), pad_genre], dim=0))
        self.register_buffer("years", torch.cat([movie_year_features.float(), pad_scalar], dim=0))
        self.register_buffer("logq", torch.cat([movie_logq_features.float(), pad_scalar], dim=0))

        self.movie_embedding = nn.Embedding(num_movies + 1, emb_dim, padding_idx=self.padding_idx)
        nn.init.normal_(self.movie_embedding.weight, std=0.02)
        with torch.no_grad():
            self.movie_embedding.weight[self.padding_idx].zero_()

        genre_dim = max(emb_dim // 2, 8)
        self.genre_proj = nn.Linear(movie_genre_features.shape[1], genre_dim)
        raw_dim = emb_dim + genre_dim + 2  # 64 + 32 + 1 + 1 = 98
        self.proj = nn.Linear(raw_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        # item_ids: [B, S] -> returns [B, S, d_model]
        m_emb = self.movie_embedding(item_ids)                 # [B, S, 64]
        g_emb = F.relu(self.genre_proj(self.genres[item_ids])) # [B, S, 32]
        y_feat = self.years[item_ids]                          # [B, S, 1]
        q_feat = self.logq[item_ids]                           # [B, S, 1]
        out = self.norm(self.proj(torch.cat([m_emb, g_emb, y_feat, q_feat], dim=-1)))
        # Zero out padded positions cleanly so padding carries zero energy
        is_pad = (item_ids == self.padding_idx).unsqueeze(-1)
        return out.masked_fill(is_pad, 0.0)


class PreLNSelfAttentionBlock(nn.Module):
    """Runs ONCE per user over [B, L, d] history tokens."""
    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # h: [B, L, d], valid_mask: BoolTensor[B, L] (True = valid, False = PAD)
        bsz, seq_len, d = h.shape
        # Guard against rare 0-length history user: temporarily unmask slot 0 to avoid softmax(-inf)=-NaN,
        # then re-zero invalid positions after attention!
        has_any_valid = valid_mask.any(dim=1, keepdim=True)     # [B, 1]
        safe_valid = valid_mask.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~has_any_valid.squeeze(1))

        x = self.ln1(h)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)  # [B, H, L, d_k]
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # FP16-safe additive key-padding bias (-1e4 fits inside IEEE-754 float16 [-65504, 65504]!)
        attn_bias = torch.zeros((bsz, 1, 1, seq_len), dtype=q.dtype, device=q.device)
        attn_bias = attn_bias.masked_fill(~safe_valid[:, None, None, :], -1.0e4)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.drop.p if self.training else 0.0,
        )  # [B, H, L, d_k]
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        h = h + self.drop(self.out_proj(attn_out))
        h = h + self.ffn(self.ln2(h))
        return h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class TargetCrossAttentionBlock(nn.Module):
    """
    Parallel Multi-Candidate Cross-Attention with Per-Head ALiBi Recency Slopes.
    Queries: candidates [B, M, d] | Keys & Values: encoded history [B, L, d].
    ZERO candidate-to-candidate interaction -> strict IIA invariance!
    """
    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        # Geometric multi-scale recency slopes: Head 0 = sharp last-1/3, ..., Last Head = 0.0 (lifelong)
        slopes = [0.50, 0.125, 0.02, 0.00][:n_heads]
        if len(slopes) < n_heads:
            slopes += [0.0] * (n_heads - len(slopes))
        self.register_buffer("alibi_slopes", torch.tensor(slopes, dtype=torch.float32).view(1, n_heads, 1, 1))

        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.ln_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        cands: torch.Tensor,       # [B, M, d]
        hist_enc: torch.Tensor,    # [B, L, d]
        hist_lags: torch.Tensor,   # LongTensor[B, L] (0 = most recent)
        valid_mask: torch.Tensor,  # BoolTensor[B, L]
        use_alibi: bool = True,
    ) -> torch.Tensor:
        bsz, n_cands, d = cands.shape
        seq_len = hist_enc.shape[1]

        has_any_valid = valid_mask.any(dim=1, keepdim=True)
        safe_valid = valid_mask.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~has_any_valid.squeeze(1))

        q = self.q_proj(self.ln_q(cands)).view(bsz, n_cands, self.n_heads, self.d_head).transpose(1, 2)
        k, v = self.kv_proj(self.ln_kv(hist_enc)).chunk(2, dim=-1)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # Build [B, H, 1, L] broadcastable recency + padding bias
        if use_alibi:
            clamped_lags = hist_lags.clamp(min=0, max=seq_len).to(dtype=q.dtype)  # [B, L]
            attn_bias = -self.alibi_slopes.to(dtype=q.dtype) * clamped_lags[:, None, None, :]
        else:
            attn_bias = torch.zeros((bsz, self.n_heads, 1, seq_len), dtype=q.dtype, device=q.device)

        attn_bias = attn_bias.masked_fill(~safe_valid[:, None, None, :], -1.0e4)

        cross_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.drop.p if self.training else 0.0,
        )  # [B, H, M, d_k]
        cross_out = cross_out.transpose(1, 2).contiguous().view(bsz, n_cands, d)
        # Zero cross contribution if user had 0 valid history items
        cross_out = cross_out * has_any_valid.unsqueeze(-1).to(cross_out.dtype)

        cands = cands + self.drop(self.out_proj(cross_out))
        cands = cands + self.ffn(self.ln_ff(cands))
        return cands


class CrossAttentionReranker(nn.Module):
    """
    Full Stage-2 Target-Aware Cross-Attention Transformer Reranker (Experiment 8).
    """
    def __init__(
        self,
        num_movies: int,
        movie_genre_features: torch.Tensor,
        movie_year_features: torch.Tensor,
        movie_logq_features: torch.Tensor,
        max_history_len: int = 100,
        emb_dim: int = 64,
        d_model: int = 128,
        n_heads: int = 4,
        n_enc_layers: int = 2,
        n_dec_layers: int = 2,
        dropout: float = 0.1,
        stage1_dropout: float = 0.25,
        use_alibi: bool = True,
        use_rating_emb: bool = True,
    ) -> None:
        super().__init__()
        self.max_history_len = max_history_len
        self.stage1_dropout = stage1_dropout
        self.use_alibi = use_alibi
        self.use_rating_emb = use_rating_emb

        self.item_spine = ItemSemanticSpine(
            num_movies=num_movies,
            movie_genre_features=movie_genre_features,
            movie_year_features=movie_year_features,
            movie_logq_features=movie_logq_features,
            emb_dim=emb_dim,
            d_model=d_model,
        )
        # Rating bins 1..10 (0.5★..5.0★), 0 = PAD
        self.rating_embedding = nn.Embedding(11, d_model, padding_idx=0)
        # Reverse-recency lag 0..max_history_len-1, max_history_len = PAD
        self.lag_embedding = nn.Embedding(max_history_len + 1, d_model, padding_idx=max_history_len)
        self.dt_mlp = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.hist_ln = nn.LayerNorm(d_model)

        self.enc_layers = nn.ModuleList([
            PreLNSelfAttentionBlock(d_model, n_heads, dropout) for _ in range(n_enc_layers)
        ])
        self.enc_out_ln = nn.LayerNorm(d_model)

        self.dec_layers = nn.ModuleList([
            TargetCrossAttentionBlock(d_model, n_heads, dropout) for _ in range(n_dec_layers)
        ])
        self.dec_out_ln = nn.LayerNorm(d_model)

        # Interaction head: [z_cross (d), c_base (d), z_cross * c_base (d), last1_cos, last5_cos, s1_cos, s1_rank, logq]
        head_in_dim = 3 * d_model + 5
        final_linear = nn.Linear(d_model, 1)
        nn.init.normal_(final_linear.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(final_linear.bias)
        self.ranking_head = nn.Sequential(
            nn.Linear(head_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            final_linear,
        )
        # Residual calibration gate matched to Stage-1 temperature (1 / 0.10 = 10.0)
        self.stage1_gamma = nn.Parameter(torch.tensor(10.0, dtype=torch.float32))

    @torch.no_grad()
    def warm_start_from_two_tower(self, stage1_model: nn.Module) -> None:
        """Copies trained movie embeddings & genre projection from Exp 6 FeatureEnrichedRetrievalModel."""
        if hasattr(stage1_model, "movie_embedding"):
            src_w = stage1_model.movie_embedding.weight
            dst_w = self.item_spine.movie_embedding.weight
            rows = min(src_w.shape[0], dst_w.shape[0])
            dst_w[:rows].copy_(src_w[:rows])
            dst_w[self.item_spine.padding_idx].zero_()
        if hasattr(stage1_model, "genre_proj"):
            self.item_spine.genre_proj.weight.copy_(stage1_model.genre_proj.weight)
            self.item_spine.genre_proj.bias.copy_(stage1_model.genre_proj.bias)

    def encode_history(
        self,
        hist_items: torch.Tensor,      # [B, L]
        hist_ratings: torch.Tensor,    # [B, L]
        hist_lags: torch.Tensor,       # [B, L]
        hist_log_dt: torch.Tensor,     # [B, L]
        hist_valid_mask: torch.Tensor, # [B, L]
    ) -> torch.Tensor:
        h = self.item_spine(hist_items) + self.lag_embedding(hist_lags)
        h = h + self.dt_mlp(hist_log_dt.unsqueeze(-1))
        if self.use_rating_emb:
            h = h + self.rating_embedding(hist_ratings)
        h = self.hist_ln(h).masked_fill(~hist_valid_mask.unsqueeze(-1), 0.0)
        for layer in self.enc_layers:
            h = layer(h, hist_valid_mask)
        return self.enc_out_ln(h).masked_fill(~hist_valid_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        hist_items: torch.Tensor,       # [B, L]
        hist_ratings: torch.Tensor,     # [B, L]
        hist_lags: torch.Tensor,        # [B, L]
        hist_log_dt: torch.Tensor,      # [B, L]
        hist_valid_mask: torch.Tensor,  # [B, L]
        cand_items: torch.Tensor,       # [B, M]
        cand_s1_cos: torch.Tensor,      # [B, M]
        cand_s1_rank_feat: torch.Tensor,# [B, M] in [0, 1]
    ) -> torch.Tensor:
        """Returns Stage-2 ranking logits float32[B, M]."""
        hist_enc = self.encode_history(
            hist_items, hist_ratings, hist_lags, hist_log_dt, hist_valid_mask
        )  # [B, L, d]

        c_base = self.item_spine(cand_items)  # [B, M, d]
        z = c_base
        for layer in self.dec_layers:
            z = layer(z, hist_enc, hist_lags, hist_valid_mask, use_alibi=self.use_alibi)
        z = self.dec_out_ln(z)  # [B, M, d]

        # Explicit short-term session cosine features (<h_last1, c_base> & <h_last5, c_base>)
        c_norm = F.normalize(c_base, dim=-1)  # [B, M, d]
        is_last1 = (hist_lags == 0) & hist_valid_mask  # [B, L]
        h_last1 = F.normalize((hist_enc * is_last1.unsqueeze(-1)).sum(dim=1), dim=-1)  # [B, d]
        last1_cos = torch.einsum("bd,bmd->bm", h_last1, c_norm).unsqueeze(-1)          # [B, M, 1]

        is_last5 = (hist_lags < 5) & hist_valid_mask
        denom5 = is_last5.sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1)
        h_last5 = F.normalize((hist_enc * is_last5.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom5, dim=-1).squeeze(1)
        last5_cos = torch.einsum("bd,bmd->bm", h_last5, c_norm).unsqueeze(-1)          # [B, M, 1]

        # Query-level Stage-1 feature dropout during training prevents lazy Stage-1 shortcutting
        if self.training and self.stage1_dropout > 0.0:
            keep = (torch.rand((cand_items.shape[0], 1), device=cand_items.device) >= self.stage1_dropout).to(c_base.dtype)
            s1_cos_used = cand_s1_cos * keep
            s1_rank_used = cand_s1_rank_feat * keep
        else:
            s1_cos_used = cand_s1_cos
            s1_rank_used = cand_s1_rank_feat

        cand_logq = self.item_spine.logq[cand_items]  # [B, M, 1]
        feats = torch.cat([
            z,
            c_base,
            z * c_base,
            last1_cos,
            last5_cos,
            s1_cos_used.unsqueeze(-1),
            s1_rank_used.unsqueeze(-1),
            cand_logq,
        ], dim=-1)  # [B, M, 3d + 5]

        logits = self.ranking_head(feats).squeeze(-1) + self.stage1_gamma * s1_cos_used
        return logits
```

---

## C.6 Step 5: Loss Function, Optimizer Groups, Warmup Schedule & AMP/MPS Training (`losses.py` & `trainer.py`)

### 1. Loss Function (`src/recommender/reranking/losses.py`)
```python
# src/recommender/reranking/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class HybridListwiseRankingLoss(nn.Module):
    """
    Combines Listwise Plackett-Luce Cross-Entropy (positive at col 0 vs M-1 negatives)
    with a Pairwise Softplus Margin penalty focusing on hard top-of-slate violations.
    """
    def __init__(self, pairwise_weight: float = 0.25, margin: float = 0.5) -> None:
        super().__init__()
        self.pairwise_weight = pairwise_weight
        self.margin = margin

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        # logits: [B, M] where column 0 is ALWAYS the ground-truth positive c+
        targets = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        listwise_loss = F.cross_entropy(logits, targets)

        if self.pairwise_weight > 0.0 and logits.shape[1] > 1:
            pos_logit = logits[:, :1]      # [B, 1]
            neg_logits = logits[:, 1:]     # [B, M - 1]
            pairwise_loss = F.softplus(self.margin + neg_logits - pos_logit).mean()
            return listwise_loss + self.pairwise_weight * pairwise_loss
        return listwise_loss
```

### 2. Critical Transformer Optimization Settings (`src/recommender/reranking/trainer.py`)
Unlike shallow 2-layer MLPs, Transformers fail silently if trained without **parameter-group decoupled weight decay** and **linear learning-rate warmup**:
- **2-Group `AdamW`:**
  - `no_decay` (`weight_decay = 0.0`): All `nn.Embedding` tables (`movie_embedding`, `rating_embedding`, `lag_embedding`), all `LayerNorm` weights/biases, all linear `.bias` vectors, and `stage1_gamma`. (As shown in Exp 6 Review #13, dense `AdamW` weight decay shrinks unvisited movie embeddings toward zero on every batch!)
  - `decay` (`weight_decay = 1e-2`): All 2D projection matrices (`qkv`, `q_proj`, `kv_proj`, `out_proj`, `ffn`, `ranking_head` weights).
- **Learning Rate & Schedule:**
  - Peak `lr = 5e-4` (or `2e-4` on `item_spine.movie_embedding` when warm-started from Stage 1 so early noisy Transformer gradients do not destroy Exp 6's calibrated movie vectors!).
  - **`LinearLR` Warmup (`5%` of total steps, `start_factor=0.05` $\to$ `1.0`) followed by `CosineAnnealingLR` (`eta_min=1e-6`)** via `torch.optim.lr_scheduler.SequentialLR`, stepped **per mini-batch** (`scheduler.step()` after `optimizer.step()`).
  - `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
- **Mixed-Precision Device Dispatch:**
  - On CUDA (`torch.cuda.is_available()`): Prefer `torch.bfloat16` if `torch.cuda.is_bf16_supported()` (Colab L4 / A100 — zero `GradScaler` needed and immune to FP16 exponent overflow!), else `torch.float16` with `torch.cuda.amp.GradScaler()`.
  - On Apple Silicon (`mps`): Run standard `float32` (`autocast` disabled on MPS for maximum kernel stability).
- **Epoch Budget & Early Stopping:**
  - With `~548K` `ranker_train_df` queries and `batch_size = 512` (`~1,070` steps/epoch), Cross-Attention converges in **`5–10` epochs** (`patience = 3` on full-300 Validation `NDCG@20`). Restore `best_state_dict` before final evaluation!

---

## C.7 Step 6: End-to-End Two-Stage Inference & Parity Evaluator (`evaluator.py`)

To guarantee an apples-to-apples comparison against **Experiment 6** (`0.1484` Test `NDCG@20`) and **Experiment 7** (`0.1943` Test `NDCG@20`), inference **must** pass its reranked Top-100 arrays into `evaluate_topk_arrays` from [ranker_ensemble.py](file:///Users/paballomoeletsi/Projects/improved_movie_lens/recommendation_system/src/recommender/gbdt/ranker_ensemble.py#L59-L108):

```python
# src/recommender/reranking/evaluator.py
import math
from typing import Dict, List, Set
import numpy as np
import torch
from recommender.gbdt.ranker_ensemble import evaluate_topk_arrays
from recommender.reranking.candidate_cache import Stage1CandidateCache
from recommender.reranking.cross_attention_model import CrossAttentionReranker
from recommender.reranking.sequence_store import CSRBehavioralTimeline


@torch.inference_mode()
def evaluate_two_stage_reranker(
    model: CrossAttentionReranker,
    timeline: CSRBehavioralTimeline,
    cache: Stage1CandidateCache,
    eval_user_ids: np.ndarray,          # int64[N_eval]
    user_cutoff_timestamps: np.ndarray, # int64[N_eval] max train (or train+val) ts per user
    ground_truth: Dict[int, Set[int]],
    catalog_size: int,
    ks: List[int] = [1, 5, 10, 20, 50, 100],
    batch_size: int = 512,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Reranks all C = 300 Stage-1 candidates per user in one batched Cross-Attention pass
    and computes exact full-catalog Recall@K, Precision@K, NDCG@K, and Coverage@K.
    """
    model.eval()
    dev = torch.device(device)
    n_eval = len(eval_user_ids)
    top_c = cache.cand_ids.shape[1]
    max_k = min(max(ks), top_c)

    # Precompute constant rank feature [1, C] for positions 1..C
    ranks_1_to_c = np.arange(1, top_c + 1, dtype=np.float32)
    rank_feat_row = 1.0 - np.log1p(ranks_1_to_c) / math.log1p(301.0)  # [C]

    reranked_top_items = np.empty((n_eval, max_k), dtype=np.int32)

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        u_batch = eval_user_ids[start:end]
        ts_batch = user_cutoff_timestamps[start:end]

        h_items, h_ratings, h_lags, h_dt, h_valid = timeline.extract_batch_sequences(
            user_ids=u_batch,
            query_timestamps=ts_batch,
            exclude_targets=None,  # timeline is already capped at train (or train+val) cutoff!
            max_len=model.max_history_len,
        )

        c_ids_np = cache.cand_ids[u_batch]                       # [B, C]
        c_cos_np = cache.cand_scores[u_batch].astype(np.float32) # [B, C]
        c_rank_np = np.broadcast_to(rank_feat_row, c_ids_np.shape).copy()

        logits = model(
            hist_items=h_items.to(dev),
            hist_ratings=h_ratings.to(dev),
            hist_lags=h_lags.to(dev),
            hist_log_dt=h_dt.to(dev),
            hist_valid_mask=h_valid.to(dev),
            cand_items=torch.from_numpy(c_ids_np).long().to(dev),
            cand_s1_cos=torch.from_numpy(c_cos_np).to(dev),
            cand_s1_rank_feat=torch.from_numpy(c_rank_np).to(dev),
        )  # [B, C]

        order = torch.topk(logits, k=max_k, dim=1).indices.cpu().numpy()  # [B, max_k]
        reranked_top_items[start:end] = np.take_along_axis(c_ids_np, order, axis=1)

    return evaluate_topk_arrays(
        user_ids=eval_user_ids,
        top_item_ids=reranked_top_items,
        ground_truth=ground_truth,
        catalog_size=catalog_size,
        ks=ks,
    )
```

---

## C.8 Step 7: Junior Engineer's "7 Deadly Bugs" Checklist & Mandatory Unit Tests

Before launching a single multi-minute GPU job on Colab, review these **7 classic two-stage neural ranking traps** and implement all **6 automated `pytest` tests** in `tests/test_cross_attention_reranker.py`:

### The 7 Deadly Bugs (And How They Show Up in W&B Logs)
1. **In-Sample Stage-1 Score Inflation:** Using `S1_train` (fit on `train_df`) to generate `s1_cos` features on `train_df` rows.
   - *Symptom:* Training loss drops to `0.08` in Epoch 1, `stage1_gamma` climbs to `> 10.0`, and `Val NDCG@20` **never beats** Stage-1's `0.1682`!
   - *Prevention:* Always generate `ranker_train_df` candidates using `S1_base` (fit strictly on `train_base_df`) + keep `stage1_dropout = 0.25`.
2. **Same-Timestamp Target Self-Inclusion:** Leaving $c^+$ inside `hist_items` when user $u$ rated 5 movies at the exact same second `ts == t_q`.
   - *Symptom:* Training loss hits `0.01`, Head 1 (`lag = 0`) attention weight hits `0.999`, and `Val NDCG@20` collapses below `0.10`.
   - *Prevention:* Always pass `exclude_targets=target_cands` during training sequence extraction (`sl_items != tgt`).
3. **False Negatives Inside `ranker_train_df`:** User $u$ has $K_{\text{rank}} = 4$ held-out positives $\{c^+_1, c^+_2, c^+_3, c^+_4\}$; when training on $c^+_1$, `S1_base` very likely placed $c^+_2$ in Ranks `#1–#20`! If you don't filter `all_train_positives[u]` out of the negative pool, you actively punish the model for ranking $c^+_2$ highly!
   - *Prevention:* Filter negative pools against `train_base_pos[u] | ranker_train_pos[u]`.
4. **`-1e9` or `-inf` Inside FP16 Attention Bias:** Passing `-1e9` in `float16` overflows IEEE-754 half-precision (`-65504` min), turning the entire batch into `NaN` on step 1; passing `-inf` on a row where all history tokens are padded yields `softmax([-inf, ..., -inf]) = NaN`.
   - *Prevention:* Use `-1.0e4` and apply the `safe_valid[:, 0]` guard + post-attention zero masking shown in Step 4.
5. **Accidental Candidate-to-Candidate Leakage (Breaking IIA):** Putting `BatchNorm1d` or self-attention across the `M` candidate axis.
   - *Symptom:* `M = 64` training accuracy looks great, `C = 300` inference scores shift wildly depending on batch composition.
   - *Prevention:* Enforce **Unit Test #1** below!
6. **Left-Aligned Standard Positional Embeddings:** Indexing oldest history item as `pos = 0`.
   - *Symptom:* Light users (`L_u = 6`) have their *most recent* movie at `pos = 5`, while Power users (`L_u = 100`) have a movie from *4 years ago* at `pos = 5`! Positional embeddings learn pure noise.
   - *Prevention:* Always index by **reverse-recency lag** `lag = L_u - 1 - idx` so `lag = 0` is universally the very last movie watched.
7. **Subtracting `Log-Q` From Stage-2 Logits:** Double-counting popularity correction on an already deterministic shortlist.
   - *Prevention:* Feed Z-scored `log Q(c)` as an input feature; optimize raw listwise logits directly.

### Mandatory Unit Test Suite (`tests/test_cross_attention_reranker.py`)
Write and pass all 6 tests locally (`pytest tests/test_cross_attention_reranker.py -v`) before running the notebook:
1. **`test_candidate_iia_invariance`:** Run `model.eval()` on batch `[2, 16]` candidates; mutate candidates `1..15` to completely different movie IDs and Stage-1 scores; assert `torch.allclose(logits_a[:, 0], logits_b[:, 0], atol=1e-5)`!
2. **`test_strict_temporal_causality_and_tie_exclusion`:** Build a synthetic `CSRBehavioralTimeline` where user `0` rates movies `[10, 20, 30]` at `t = 100` (same-second tie!) and movie `40` at `t = 200`. Query at `t_q = 100` with `exclude_targets=[20]`: assert `hist_items` contains `[10, 30]` (`lag = [1, 0]`) and **neither `20` nor `40`**!
3. **`test_empty_and_single_item_history_no_nan`:** Pass a batch where row `0` has `0` valid history items (`hist_valid_mask[0] == False` everywhere) and row `1` has `1` valid item; run forward + backward pass; assert `torch.isfinite(logits).all()` and all parameter `.grad` tensors are finite!
4. **`test_warm_start_from_two_tower_preserves_padding_zero`:** Instantiate a tiny `FeatureEnrichedRetrievalModel` and `CrossAttentionReranker`, call `warm_start_from_two_tower`, and assert exact weight equality on `0..num_movies-1` and exact `0.0` on `padding_idx = num_movies`.
5. **`test_stratified_slate_excludes_all_known_positives`:** Verify that across 500 sampled slates for multi-target users, `cand_ids[:, 1:]` has **zero intersection** with any positive in `train_base ∪ ranker_train`.
6. **`test_end_to_end_synthetic_loss_decreases`:** Train `CrossAttentionReranker` for 15 gradient steps on a synthetic 128-user dataset with planted sequential rules (`item k -> item k+1`, disliked `1.0★` -> never next) and assert final loss `< 0.5 * initial_loss` and `Recall@5 > 0.80`.

---

## C.9 Step 8: Experiment 8 W&B Ablation Matrix & Final Showdown (`exp8_cross_attention_reranker.ipynb`)

Structure `notebooks/exp8_cross_attention_reranker.ipynb` so every architectural hypothesis is isolated cleanly on the full `136,939`-user Validation set (`AllRatedSeen`) before executing the final Held-Out Test showdown (`136,935` users, both `PosSeen` and `AllRatedSeen`):

| Run ID | Stage-1 Candidate Pool ($C = 300$) | Stage-2 Reranker Configuration | Primary Scientific Question Answered |
| :--- | :--- | :--- | :--- |
| **`Exp8_R0_Stage1_TwoTower_Pool`** | Exp 6 `FeatureTwoTower` (`0.1682` Val) | Identity (`s1_cos` order, no Stage 2) + Log `Oracle_Recall@300` | Verifies bit-for-bit Exp 6 baseline parity & measures exact `@300` ceiling |
| **`Exp8_R1_CrossAttn_PosOnly_Cold`** | Exp 6 `FeatureTwoTower` Top-300 | Cross-Attention on `>= 3.5` positives only, no ALiBi, cold init | How much does breaking the Rank-128 pooling bottleneck gain by itself? |
| **`Exp8_R2_CrossAttn_FullRatings_ALiBi`** | Exp 6 `FeatureTwoTower` Top-300 | + Full `0.5★–5.0★` timeline (`< 3.5` negative anchors) + $\Delta t$ + ALiBi slopes | Quantifies value of sequential recency (`seq_last1`) & explicit rating polarity |
| **`Exp8_R3_PureNeural_Champion`** | Exp 6 `FeatureTwoTower` Top-300 | + Exp 6 Warm-Start + Hadamard/Session dots + Gated Stage-1 Skip (`p=0.25` drop) | **Best 100% Pure Neural Two-Stage System** (Zero classical CF, zero trees!) |
| **`Exp8_R4_HybridPool_CrossAttn`** *(Optional)* | Union Top-300 (`Two-Tower` + Exp 7 `Stage-1 Classical`) | Same `CrossAttentionReranker` (`R3`) over the stronger Stage-1 shortlist | Isolates **Stage-1 Retrieval Ceiling** vs. **Neural Cross-Attention vs. GBDT** |
| **`Exp8_Final_Test_Eval`** | `S1_trainval` (`Train+Val` Refreshed) | Winning neural configuration evaluated on `136,935` Held-Out Test users | Head-to-head vs. **Exp 6 (`0.1484`)** & **Exp 7 GBDT (`0.1943`)** + Segments! |

### Expected Diagnostic Signatures When Everything Works Correctly
1. **Heavy (`51–200`) & Power (`>200`) User Segments:** Watch the segmented error table first — breaking the single-vector mean-pooling bottleneck via target-conditioned Cross-Attention should deliver its largest relative `NDCG@20` jump (`+25% to +45%` over Exp 6's `0.0985` / `0.0833`) specifically on Heavy and Power users!
2. **Per-Head Attention Entropy Inspection:** Log the average attention weight placed on `lag == 0..4` across the 4 Cross-Attention heads on 1 validation batch: Head 0 ($\beta_0 = 0.50$) should concentrate `> 60%` of its attention mass on the user's last 3 movies, while Head 3 ($\beta_3 = 0.00$) spreads smoothly across `5.0★` favorites from 20–100 interactions ago.
3. **Middle-Popularity (`10%–50%`) Lift:** Expect `Middle` item `NDCG@20` (`0.0155` in Exp 6) and `Coverage@20` (`24.1%` in Exp 6) to expand substantially as fine-grained cross-attention rescues niche sequential continuations sitting at Stage-1 ranks `#30–#250` into the Top-20.


---

# Part D: Curated Research Papers, Industrial Blogs & Further Reading Guide

Every architectural component in Experiment 8 directly implements battle-tested ideas from modern industrial recommendation research (YouTube, Alibaba, Pinterest, Meta, Google Research, Netflix) and applied ML systems engineering. Below is a structured reference map linking **each technique in our codebase** to the primary academic papers, open-source repositories, and practitioner engineering blogs that introduced or scaled it.

---

## D.1 Concept-to-Literature Mapping Table

| Component in Experiment 8 | Primary Paper / Blog | Where Used in Our Code |
| :--- | :--- | :--- |
| **Two-Stage Retrieval $\to$ Reranking Funnel** | Covington et al. (*YouTube RecSys 2016*); Eugene Yan (*System Design for Discovery*) | `candidate_cache.py` $\to$ `evaluator.py` |
| **Stage-1 Log-$Q$ Sampling-Bias Correction** | Yi et al. (*Google RecSys 2019*) | Exp 6 `FeatureEnrichedRetrievalModel` |
| **Two-Stage Pool Size & Cascade Interaction** | Hron et al. (*ICML 2021*) | Theorem 1 (`top_c = 300`) & Out-of-Sample `S1_base` |
| **Target-Candidate Local Attention (Breaking Mean-Pool)** | Zhou et al. (*Alibaba DIN, KDD 2018*) | `TargetCrossAttentionBlock` (`Q = cands, K/V = hist`) |
| **Transformer Self-Attention + $\Delta t$ on User Sequences** | Chen et al. (*Alibaba BST, DLP-KDD 2019*); Kang & McAuley (*SASRec, ICDM 2018*) | `PreLNSelfAttentionBlock` + `dt_mlp(log1p(dt))` |
| **Encode-Once / Multi-Candidate Realtime Action Transformer + Negative Action Polarity + Feature Dropout** | Xia et al. (*Pinterest TransAct, KDD 2023*) & Pancha et al. (*PinnerFormer, KDD 2022*) | `CrossAttentionReranker` (`0.5★–5.0★` ratings + `stage1_dropout=0.25`) |
| **Generative Sequential Transducers & Explicit Timestamps** | Zhai et al. (*Meta HSTU, ICML 2024*) | `CSRBehavioralTimeline` full chronological action stream |
| **Per-Head Geometric Recency Slopes ($-\beta_h \cdot \ell_{u,t}$)** | Press et al. (*ALiBi, ICLR 2022*) | `TargetCrossAttentionBlock.alibi_slopes` |
| **Pre-LayerNorm Residual Stability & Warmup Geometry** | Xiong et al. (*Pre-LN Transformer, ICML 2020*) | Pre-LN blocks + `LinearLR` 5% warmup in `trainer.py` |
| **Explicit Hadamard ($\mathbf{z} \odot \mathbf{c}$) & Inner-Product Crosses** | Rendle et al. (*Google RecSys 2020*); Wang et al. (*DCN-v2, WWW 2021*) | `z * c_base`, `last1_cos`, `last5_cos` in `ranking_head` |
| **Listwise Plackett-Luce Cross-Entropy Ranking Loss** | Cao et al. (*ListNet, ICML 2007*); Xia et al. (*ListMLE, ICML 2008*) | `HybridListwiseRankingLoss` in `losses.py` |
| **Full-Rank Item-Item Classical Benchmark (`EASE^R`)** | Steck (*Netflix WWW 2019*); Ferrari Dacrema et al. (*RecSys 2019*) | Exp 7 benchmark & `R4` hybrid candidate pool |

---

## D.2 Foundational & Modern Academic Papers (Annotated)

### 1. Two-Stage Retrieval & Reranking Cascades
1. **Covington, P., Adams, J., & Sargin, E. (2016).** *Deep Neural Networks for YouTube Recommendations.* ACM RecSys 2016.  
   - **Link:** [https://dl.acm.org/doi/10.1145/2959100.2959190](https://dl.acm.org/doi/10.1145/2959100.2959190)  
   - **Why it matters here:** The blueprint for splitting billion-scale recommendation into a bi-encoder Candidate Generation network (optimizing broad recall via sampled softmax) followed by a dedicated Deep Ranking network operating over hundreds of shortlisted items with rich user-item cross-features.
2. **Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumthekar, A., Zhao, Z., Wei, L., & Chi, E. (2019).** *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* ACM RecSys 2019.  
   - **Link:** [https://dl.acm.org/doi/10.1145/3298689.3346996](https://dl.acm.org/doi/10.1145/3298689.3346996)  
   - **Why it matters here:** Derives the exact $-\log Q(i)$ in-batch importance-sampling correction powering our Stage-1 `FeatureEnrichedRetrievalModel` (and clarifies why Log-$Q$ corrects *random batch partition-function estimation* in Stage 1 rather than deterministic shortlist reranking in Stage 2).
3. **Hron, J., Krauth, K., Jordan, M. I., & Kilbertus, N. (2021).** *On Component Interactions in Two-Stage Recommender Systems.* NeurIPS / ICML Workshop & arXiv.  
   - **Link:** [https://arxiv.org/abs/2106.14979](https://arxiv.org/abs/2106.14979)  
   - **Why it matters here:** Formalizes how Stage-1 candidate shortlist size $C$ bounds Stage-2 performance (our **Theorem 1**) and shows how distribution shift between Stage-1 and Stage-2 degrades naive cascades unless Stage 2 trains on realistic Stage-1 candidate distributions.

### 2. Target-Aware Attention, Cross-Attention & Sequential Transformers in RecSys
4. **Zhou, G., Zhu, X., Song, C., Fan, Y., Zhu, H., Ma, X., Yan, Y., Jin, J., Li, H., & Gai, K. (2018).** *Deep Interest Network for Click-Through Rate Prediction (DIN).* ACM KDD 2018.  
   - **Link:** [https://arxiv.org/abs/1706.06978](https://arxiv.org/abs/1706.06978)  
   - **Why it matters here:** First proved in production at Alibaba that compressing a multi-interest user into a single fixed-length pooled vector is the primary bottleneck in neural ranking, and solved it by letting the **target candidate attend locally** over past behavior items (**Propositions 1 & 2**).
5. **Chen, Q., Zhao, H., Li, W., Huang, P., & Ou, W. (2019).** *Behavior Sequence Transformer for E-commerce Recommendation in Alibaba (BST).* DLP-KDD 2019.  
   - **Link:** [https://arxiv.org/abs/1905.06874](https://arxiv.org/abs/1905.06874)  
   - **Why it matters here:** Extended DIN from single-layer target attention to multi-head Transformer layers with explicit elapsed-time positional features ($\Delta t = t_{\text{query}} - t_\tau$).
6. **Xia, X., Eksombatchai, P., Pancha, N., Badani, D., Wang, P.-W., Gu, N., Joshi, S., Farahpour, N., Zhang, Z., & Zhai, A. (2023).** *TransAct: Transformer-based Realtime User Action Model for Recommendation at Pinterest.* ACM KDD 2023.  
   - **Paper:** [https://arxiv.org/abs/2306.00248](https://arxiv.org/abs/2306.00248) | **Official PyTorch Code:** [https://github.com/pinterest/transformer_user_action](https://github.com/pinterest/transformer_user_action)  
   - **Why it matters here:** Likely the closest industrial cousin to our Experiment 8 architecture! TransAct combines long-term batch embeddings (analogous to our Stage-1 Two-Tower representations) with a real-time Transformer over the user's last 100 actions (explicitly encoding both *positive saves* and *negative hides*, analogous to our `0.5★–5.0★` rating tokens), batches candidate scoring efficiently, and uses random window/feature masking (analogous to our `stage1_dropout = 0.25`) to prevent shortcutting and feedback rabbit holes.
7. **Pancha, N., Zhai, A., Leskovec, J., & Rosenberg, C. (2022).** *PinnerFormer: Sequence Modeling for User Representation at Pinterest.* ACM KDD 2022.  
   - **Link:** [https://arxiv.org/abs/2205.04507](https://arxiv.org/abs/2205.04507)  
   - **Why it matters here:** Details how long-horizon sequential user embeddings complement real-time target-aware Transformers in a production two-stage stack.
8. **Zhai, J., Liao, L., Liu, X., Wang, Y., Li, R., Cao, X., Gao, L., Gong, Z., Gu, F., He, M., Lu, Y., & Shi, Y. (2024).** *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU).* ICML 2024 (Meta AI).  
   - **Link:** [https://arxiv.org/abs/2402.17152](https://arxiv.org/abs/2402.17152)  
   - **Why it matters here:** Demonstrates that feeding raw, chronologically ordered heterogeneous action + timestamp sequences into target-aware sequential attention unlocks smooth power-law scaling over traditional feature-engineered tabular rankers.
9. **Kang, W.-C., & McAuley, J. (2018).** *Self-Attentive Sequential Recommendation (SASRec).* IEEE ICDM 2018.  
   - **Link:** [https://arxiv.org/abs/1808.09781](https://arxiv.org/abs/1808.09781)  
   - **Why it matters here:** The foundational MovieLens sequential self-attention benchmark showing why recency-aligned self-attention dramatically outperforms orderless pooling and first-order Markov chains.

### 3. Transformer Inductive Biases, Feature Crossing & Listwise Losses
10. **Press, O., Smith, N. A., & Lewis, M. (2022).** *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (ALiBi).* ICLR 2022.  
    - **Link:** [https://arxiv.org/abs/2108.12409](https://arxiv.org/abs/2108.12409)  
    - **Why it matters here:** Inspires our multi-scale per-head recency slopes $-\beta_h \cdot \ell_{u, t}$, giving Head 0 a sharp short-term session focus (`lag = 0..2`) while Head 3 maintains zero decay ($\beta_3 = 0$) for lifelong `5.0★` preferences.
11. **Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020).** *On Layer Normalization in the Transformer Architecture.* ICML 2020.  
    - **Link:** [https://arxiv.org/abs/2002.04745](https://arxiv.org/abs/2002.04745)  
    - **Why it matters here:** Proves why Pre-LN Transformer blocks maintain well-conditioned gradient norms at initialization without fragile Post-LN divergence.
12. **Rendle, S., Krichene, W., Zhang, L., & Anderson, J. (2020).** *Neural Collaborative Filtering vs. Matrix Factorization Revisited.* ACM RecSys 2020.  
    - **Link:** [https://arxiv.org/abs/2005.09683](https://arxiv.org/abs/2005.09683)  
    - **Why it matters here:** Proves theoretically and empirically on MovieLens that standard MLPs (`Concat([u, v]) -> ReLU MLP`) approximate inner products poorly—directly motivating our explicit multiplicative Hadamard term $\mathbf{z} \odot \mathbf{c}$ and explicit `last1_cos` / `last5_cos` inner products inside `CrossAttentionReranker`!
13. **Wang, R., Shivanna, R., Cheng, D. Z., Jain, S., Lin, D., Hong, L., & Chi, E. H. (2021).** *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems.* ACM WWW 2021.  
    - **Link:** [https://arxiv.org/abs/2008.13535](https://arxiv.org/abs/2008.13535)  
    - **Why it matters here:** Shows how combining explicit multiplicative feature crosses with deep representations stabilizes web-scale neural learning-to-rank heads.
14. **Cao, Z., Qin, T., Liu, T.-Y., Tsai, M.-F., & Li, H. (2007)** (*ListNet*, ICML 2007, [https://dl.acm.org/doi/10.1145/1273496.1273513](https://dl.acm.org/doi/10.1145/1273496.1273513)) & **Xia, F., Liu, T.-Y., Wang, J., Zhang, W., & Li, H. (2008)** (*ListMLE*, ICML 2008, [https://dl.acm.org/doi/10.1145/1390156.1390306](https://dl.acm.org/doi/10.1145/1390156.1390306)).  
    - **Why it matters here:** Theoretical foundation for Plackett-Luce listwise cross-entropy optimization over candidate slates (`HybridListwiseRankingLoss`).
15. **Steck, H. (2019)** (*EASE$^R$*, WWW 2019, [https://arxiv.org/abs/1905.03375](https://arxiv.org/abs/1905.03375)) & **Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019)** (*Are We Really Making Much Progress?*, RecSys 2019, [https://arxiv.org/abs/1907.06902](https://arxiv.org/abs/1907.06902)).  
    - **Why it matters here:** Explains why Experiment 7's full-rank item-item + GBDT stack sets such a formidable bar on medium-catalog collaborative filtering, and why neural models must leverage sequential + cross-attentive structure to compete.

---

## D.3 Practitioner Engineering Blogs & Systems Articles

For an engineer implementing or operating two-stage retrieval + neural reranking in production, these practitioner articles bridge the gap between academic equations and real systems engineering:

1. **Eugene Yan — *"System Design for Recommendations and Search"***  
   - **URL:** [https://eugeneyan.com/writing/system-design-for-discovery/](https://eugeneyan.com/writing/system-design-for-discovery/)  
   - **Key Takeaway:** Lay out the exact **2×2 industrial matrix** (Offline vs. Online $\times$ Retrieval vs. Reranking) we implement in Experiment 8: fast embedding-based retrieval narrows tens of thousands of items down to hundreds, and a latency-bounded reranker applies rich cross-features to pick the final Top-20.
2. **Eugene Yan — *"Real-Time Machine Learning For Recommendations"***  
   - **URL:** [https://eugeneyan.com/writing/real-time-ml/](https://eugeneyan.com/writing/real-time-ml/)  
   - **Key Takeaway:** Explains why reactive in-session sequence features (`lag = 0` immediate transitions) yield disproportionately high lift even when user ID embeddings are frozen.
3. **Pinterest Engineering Blog — *"TransAct: Transformer-based Realtime User Action Model for Recommendation"* & *"PinnerFormer"***  
   - **URL:** [https://medium.com/pinterest-engineering](https://medium.com/pinterest-engineering) (see also open-source code at [github.com/pinterest/transformer_user_action](https://github.com/pinterest/transformer_user_action))  
   - **Key Takeaway:** Practical GPU serving lessons on **batching candidate scoring against a single encoded user action sequence** (our *Encode-Once, Cross-Attend-Many* design in Section A.2, saving `76.5×` attention FLOPs) and regularizing dominant retrieval priors so the Transformer doesn't collapse onto a single shortcut feature.
4. **Netflix TechBlog — *"Foundation Model for Personalized Recommendation"* & *"System Architectures for Personalization and Recommendation"***  
   - **URL:** [https://netflixtechblog.com/](https://netflixtechblog.com/)  
   - **Key Takeaway:** Discusses tokenizing heterogeneous user interaction histories (explicit thumbs/ratings, watch recency, item metadata) and handling multi-interest household/power-user profiles where single-vector representations smear distinct tastes together.
5. **Meta AI Blog — *"Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations"***  
   - **URL:** [https://ai.meta.com/research/publications/actions-speak-louder-than-words-trillion-parameter-sequential-transducers-for-generative-recommendations/](https://ai.meta.com/research/publications/actions-speak-louder-than-words-trillion-parameter-sequential-transducers-for-generative-recommendations/)  
   - **Key Takeaway:** Shows how reformulating user behavior as an ordered timeline of `(item, action_polarity, timestamp)` tokens allows modern attention kernels (`F.scaled_dot_product_attention` / FlashAttention) to surpass heavily hand-engineered feature pipelines.
