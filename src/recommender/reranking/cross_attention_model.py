"""Encode-Once, Cross-Attend-Many Target-Aware Transformer Reranker (Experiment 8)."""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_zscored_logq_features(item_probs_tensor: torch.Tensor) -> torch.Tensor:
    """Computes Z-score standardized `log Q(i)` features of shape `float32[num_movies, 1]`."""
    log_q = torch.log(item_probs_tensor.detach().float().clamp_min(1e-10))
    mean = log_q.mean()
    std = log_q.std().clamp_min(1e-6)
    return ((log_q - mean) / std).unsqueeze(-1).contiguous()


class ItemSemanticSpine(nn.Module):
    """
    Shared movie representation `phi_item(i) -> R^d_model` used identically for BOTH
    user history tokens and candidate tokens. Supports warm-starting from Stage 1.
    """

    def __init__(
        self,
        num_movies: int,
        movie_genre_features: torch.Tensor,  # float32[num_movies, G]
        movie_year_features: torch.Tensor,   # float32[num_movies, 1] or [num_movies]
        movie_logq_features: torch.Tensor,   # float32[num_movies, 1] or [num_movies]
        emb_dim: int = 64,
        d_model: int = 128,
    ) -> None:
        super().__init__()
        self.num_movies = int(num_movies)
        self.padding_idx = int(num_movies)

        g_feat = movie_genre_features.detach().float()
        y_feat = movie_year_features.detach().float()
        if y_feat.dim() == 1:
            y_feat = y_feat.unsqueeze(-1)
        q_feat = movie_logq_features.detach().float()
        if q_feat.dim() == 1:
            q_feat = q_feat.unsqueeze(-1)

        # Append 1 zero row at index `num_movies` so `padding_idx` lookups never go out-of-bounds
        pad_genre = torch.zeros((1, g_feat.shape[1]), dtype=torch.float32)
        pad_scalar = torch.zeros((1, 1), dtype=torch.float32)
        self.register_buffer("genres", torch.cat([g_feat, pad_genre], dim=0))
        self.register_buffer("years", torch.cat([y_feat, pad_scalar], dim=0))
        self.register_buffer("logq", torch.cat([q_feat, pad_scalar], dim=0))

        self.movie_embedding = nn.Embedding(
            self.num_movies + 1, emb_dim, padding_idx=self.padding_idx
        )
        nn.init.normal_(self.movie_embedding.weight, std=0.02)
        with torch.no_grad():
            self.movie_embedding.weight[self.padding_idx].zero_()

        genre_dim = max(emb_dim // 2, 8)
        self.genre_proj = nn.Linear(g_feat.shape[1], genre_dim)
        raw_dim = emb_dim + genre_dim + 2
        self.proj = nn.Linear(raw_dim, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, item_ids: torch.Tensor) -> torch.Tensor:
        # item_ids: [B, S] -> returns [B, S, d_model]
        m_emb = self.movie_embedding(item_ids)                  # [B, S, emb_dim]
        g_emb = F.relu(self.genre_proj(self.genres[item_ids]))  # [B, S, genre_dim]
        y_val = self.years[item_ids]                            # [B, S, 1]
        q_val = self.logq[item_ids]                             # [B, S, 1]
        out = self.norm(self.proj(torch.cat([m_emb, g_emb, y_val, q_val], dim=-1)))
        is_pad = (item_ids == self.padding_idx).unsqueeze(-1)
        return out.masked_fill(is_pad, 0.0)


class PreLNSelfAttentionBlock(nn.Module):
    """Pre-LayerNorm Bidirectional/Contextual Self-Attention run ONCE per user over `[B, L, d]`."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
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
        # h: [B, L, d], valid_mask: BoolTensor[B, L] (True = valid token, False = PAD)
        bsz, seq_len, d = h.shape

        # Guard against 0-length history rows: unmask col 0 inside softmax, then re-zero output
        has_any_valid = valid_mask.any(dim=1, keepdim=True)  # [B, 1]
        safe_valid = valid_mask.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~has_any_valid.squeeze(1))

        x = self.ln1(h)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # FP16-safe additive key-padding bias (-1e4 fits inside IEEE-754 float16 [-65504, 65504])
        attn_bias = torch.zeros((bsz, 1, 1, seq_len), dtype=q.dtype, device=q.device)
        attn_bias = attn_bias.masked_fill(~safe_valid[:, None, None, :], -1.0e4)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d)
        h = h + self.drop(self.out_proj(attn_out))
        h = h + self.ffn(self.ln2(h))
        return h.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class TargetCrossAttentionBlock(nn.Module):
    """
    Parallel Multi-Candidate Cross-Attention with Per-Head ALiBi Recency Slopes.
    Queries: candidates `[B, M, d]` | Keys & Values: encoded history `[B, L, d]`.
    ZERO candidate-to-candidate interaction -> strict IIA scoring invariance!
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Geometric multi-scale recency slopes: Head 0 = sharp last-1/3, ..., Last Head = 0.0 (lifelong)
        default_slopes = [0.50, 0.125, 0.02, 0.00]
        if n_heads <= len(default_slopes):
            slopes = default_slopes[:n_heads]
        else:
            slopes = [0.5 * (0.25 ** (i / max(n_heads - 2, 1))) for i in range(n_heads - 1)] + [0.0]
        self.register_buffer(
            "alibi_slopes",
            torch.tensor(slopes, dtype=torch.float32).view(1, n_heads, 1, 1),
        )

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

    def _build_attn_bias(
        self,
        bsz: int,
        seq_len: int,
        hist_lags: torch.Tensor,
        safe_valid: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
        use_alibi: bool,
    ) -> torch.Tensor:
        if use_alibi:
            clamped_lags = hist_lags.clamp(min=0, max=seq_len).to(dtype=dtype)
            attn_bias = -self.alibi_slopes.to(dtype=dtype) * clamped_lags[:, None, None, :]
        else:
            attn_bias = torch.zeros((bsz, self.n_heads, 1, seq_len), dtype=dtype, device=device)
        return attn_bias.masked_fill(~safe_valid[:, None, None, :], -1.0e4)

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

        has_any_valid = valid_mask.any(dim=1, keepdim=True)  # [B, 1]
        safe_valid = valid_mask.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~has_any_valid.squeeze(1))

        q = self.q_proj(self.ln_q(cands)).view(bsz, n_cands, self.n_heads, self.d_head).transpose(1, 2)
        k, v = self.kv_proj(self.ln_kv(hist_enc)).chunk(2, dim=-1)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        attn_bias = self._build_attn_bias(
            bsz=bsz,
            seq_len=seq_len,
            hist_lags=hist_lags,
            safe_valid=safe_valid,
            dtype=q.dtype,
            device=q.device,
            use_alibi=use_alibi,
        )

        cross_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        cross_out = cross_out.transpose(1, 2).contiguous().view(bsz, n_cands, d)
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
        dropout: float = 0.10,
        stage1_dropout: float = 0.25,
        use_alibi: bool = True,
        use_rating_emb: bool = True,
        use_time_delta: bool = True,
        use_stage1_skip: bool = True,
    ) -> None:
        super().__init__()
        self.num_movies = int(num_movies)
        self.max_history_len = int(max_history_len)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.stage1_dropout = float(stage1_dropout)
        self.use_alibi = bool(use_alibi)
        self.use_rating_emb = bool(use_rating_emb)
        self.use_time_delta = bool(use_time_delta)
        self.use_stage1_skip = bool(use_stage1_skip)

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
        nn.init.normal_(self.rating_embedding.weight, std=0.02)
        with torch.no_grad():
            self.rating_embedding.weight[0].zero_()

        # Reverse-recency lag 0..max_history_len-1, max_history_len = PAD
        self.lag_embedding = nn.Embedding(
            self.max_history_len + 1, d_model, padding_idx=self.max_history_len
        )
        nn.init.normal_(self.lag_embedding.weight, std=0.02)
        with torch.no_grad():
            self.lag_embedding.weight[self.max_history_len].zero_()

        self.dt_mlp = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.hist_ln = nn.LayerNorm(d_model)

        self.enc_layers = nn.ModuleList(
            [PreLNSelfAttentionBlock(d_model, n_heads, dropout) for _ in range(n_enc_layers)]
        )
        self.enc_out_ln = nn.LayerNorm(d_model)

        self.dec_layers = nn.ModuleList(
            [TargetCrossAttentionBlock(d_model, n_heads, dropout) for _ in range(n_dec_layers)]
        )
        self.dec_out_ln = nn.LayerNorm(d_model)

        head_in_dim = 3 * d_model + 5
        final_linear = nn.Linear(d_model, 1)
        if self.use_stage1_skip:
            # Near-zero residual readout init (Fixup/LoRA style): prevents untrained MLP noise
            # (std ~ 0.45) from scrambling calibrated Stage-1 order (10 * s1_cos, std ~ 0.35) at step 0!
            nn.init.normal_(final_linear.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(final_linear.bias)

        self.ranking_head = nn.Sequential(
            nn.Linear(head_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            final_linear,
        )

        # Match Stage-1 training temperature (tau = 0.10 -> 1/tau = 10.0)
        init_gamma = 10.0 if self.use_stage1_skip else 0.0
        self.stage1_gamma = nn.Parameter(
            torch.tensor(init_gamma, dtype=torch.float32),
            requires_grad=self.use_stage1_skip,
        )

    @torch.no_grad()
    def warm_start_from_two_tower(self, stage1_model: nn.Module) -> None:
        """Copies trained movie embeddings & genre projection from Exp 6 `FeatureEnrichedRetrievalModel`."""
        if hasattr(stage1_model, "movie_embedding"):
            src_w = stage1_model.movie_embedding.weight.detach()
            dst_w = self.item_spine.movie_embedding.weight
            if src_w.shape[1] == dst_w.shape[1]:
                rows = min(src_w.shape[0], dst_w.shape[0])
                dst_w[:rows].copy_(src_w[:rows])
                dst_w[self.item_spine.padding_idx].zero_()
        if hasattr(stage1_model, "genre_proj"):
            src_gp = stage1_model.genre_proj
            dst_gp = self.item_spine.genre_proj
            if src_gp.weight.shape == dst_gp.weight.shape:
                dst_gp.weight.copy_(src_gp.weight.detach())
                dst_gp.bias.copy_(src_gp.bias.detach())

    def encode_history(
        self,
        hist_items: torch.Tensor,
        hist_ratings: torch.Tensor,
        hist_lags: torch.Tensor,
        hist_log_dt: torch.Tensor,
        hist_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        clamped_lags = hist_lags.clamp(min=0, max=self.max_history_len)
        h = self.item_spine(hist_items) + self.lag_embedding(clamped_lags)
        if self.use_time_delta:
            h = h + self.dt_mlp(hist_log_dt.unsqueeze(-1))
        if self.use_rating_emb:
            h = h + self.rating_embedding(hist_ratings.clamp(min=0, max=10))
        h = self.hist_ln(h).masked_fill(~hist_valid_mask.unsqueeze(-1), 0.0)
        for layer in self.enc_layers:
            h = layer(h, hist_valid_mask)
        return self.enc_out_ln(h).masked_fill(~hist_valid_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        hist_items: torch.Tensor,        # LongTensor[B, L]
        hist_ratings: torch.Tensor,      # LongTensor[B, L]
        hist_lags: torch.Tensor,         # LongTensor[B, L]
        hist_log_dt: torch.Tensor,       # FloatTensor[B, L]
        hist_valid_mask: torch.Tensor,   # BoolTensor[B, L]
        cand_items: torch.Tensor,        # LongTensor[B, M]
        cand_s1_cos: torch.Tensor,       # FloatTensor[B, M]
        cand_s1_rank_feat: torch.Tensor, # FloatTensor[B, M]
    ) -> torch.Tensor:
        """Scores all `M` candidates in parallel per user, returning `float32[B, M]` logits."""
        hist_enc = self.encode_history(
            hist_items=hist_items,
            hist_ratings=hist_ratings,
            hist_lags=hist_lags,
            hist_log_dt=hist_log_dt,
            hist_valid_mask=hist_valid_mask,
        )  # [B, L, d]

        c_base = self.item_spine(cand_items)  # [B, M, d]
        z = c_base
        for layer in self.dec_layers:
            z = layer(z, hist_enc, hist_lags, hist_valid_mask, use_alibi=self.use_alibi)
        z = self.dec_out_ln(z)  # [B, M, d]

        # Explicit short-term session cosine features (<h_last1, c_base> & <h_last5, c_base>)
        c_norm = F.normalize(c_base, dim=-1, eps=1e-6)  # [B, M, d]

        is_last1 = ((hist_lags == 0) & hist_valid_mask).unsqueeze(-1).to(hist_enc.dtype)  # [B, L, 1]
        h_last1_raw = (hist_enc * is_last1).sum(dim=1)  # [B, d]
        h_last1 = F.normalize(h_last1_raw, dim=-1, eps=1e-6)
        # Zero dot product if user has 0 valid history items
        has_last1 = (is_last1.sum(dim=1) > 0).to(hist_enc.dtype)  # [B, 1]
        last1_cos = (torch.einsum("bd,bmd->bm", h_last1, c_norm) * has_last1).unsqueeze(-1)

        is_last5 = ((hist_lags < 5) & hist_valid_mask).unsqueeze(-1).to(hist_enc.dtype)
        cnt5 = is_last5.sum(dim=1)  # [B, 1]
        h_last5_raw = (hist_enc * is_last5).sum(dim=1) / cnt5.clamp_min(1.0)
        h_last5 = F.normalize(h_last5_raw, dim=-1, eps=1e-6)
        has_last5 = (cnt5 > 0).to(hist_enc.dtype)
        last5_cos = (torch.einsum("bd,bmd->bm", h_last5, c_norm) * has_last5).unsqueeze(-1)

        cand_s1_cos_cast = cand_s1_cos.to(c_base.dtype)
        cand_s1_rank_cast = cand_s1_rank_feat.to(c_base.dtype)

        if not self.use_stage1_skip:
            s1_cos_head = torch.zeros_like(cand_s1_cos_cast)
            s1_rank_head = torch.zeros_like(cand_s1_rank_cast)
        elif self.training and 0.0 < self.stage1_dropout < 1.0:
            scale = 1.0 / (1.0 - self.stage1_dropout)
            keep = (
                torch.rand((cand_items.shape[0], 1), device=cand_items.device)
                >= self.stage1_dropout
            ).to(c_base.dtype) * scale
            s1_cos_head = cand_s1_cos_cast * keep
            s1_rank_head = cand_s1_rank_cast * keep
        else:
            s1_cos_head = cand_s1_cos_cast
            s1_rank_head = cand_s1_rank_cast

        cand_logq = self.item_spine.logq[cand_items].to(c_base.dtype)  # [B, M, 1]
        feats = torch.cat(
            [
                z,
                c_base,
                z * c_base,
                last1_cos,
                last5_cos,
                s1_cos_head.unsqueeze(-1),
                s1_rank_head.unsqueeze(-1),
                cand_logq,
            ],
            dim=-1,
        )

        head_logits = self.ranking_head(feats).squeeze(-1)
        if self.use_stage1_skip:
            # Clean un-dropped residual skip highway: Stage 2 learns pure additive
            # Cross-Attention residual boosts Δs_cross(u, c) on top of calibrated Stage 1!
            return head_logits + self.stage1_gamma * cand_s1_cos_cast
        return head_logits

    @torch.inference_mode()
    def inspect_head_recency_attention(
        self,
        hist_items: torch.Tensor,
        hist_ratings: torch.Tensor,
        hist_lags: torch.Tensor,
        hist_log_dt: torch.Tensor,
        hist_valid_mask: torch.Tensor,
        cand_items: torch.Tensor,
    ) -> List[Dict[str, float]]:
        """
        Computes per-head attention mass placed on immediate session (`lag <= 2`),
        recent window (`lag <= 9`), and long-term history (`lag >= 10`) in the final
        TargetCrossAttentionBlock for W&B interpretability tables.
        """
        self.eval()
        hist_enc = self.encode_history(
            hist_items, hist_ratings, hist_lags, hist_log_dt, hist_valid_mask
        )
        z = self.item_spine(cand_items)
        for layer in self.dec_layers[:-1]:
            z = layer(z, hist_enc, hist_lags, hist_valid_mask, use_alibi=self.use_alibi)

        last_blk = self.dec_layers[-1]
        bsz, n_cands, _ = z.shape
        seq_len = hist_enc.shape[1]
        valid_rows = hist_valid_mask.any(dim=1)
        if not bool(valid_rows.any()):
            return []

        q = (
            last_blk.q_proj(last_blk.ln_q(z))
            .view(bsz, n_cands, last_blk.n_heads, last_blk.d_head)
            .transpose(1, 2)
        )
        k, _ = last_blk.kv_proj(last_blk.ln_kv(hist_enc)).chunk(2, dim=-1)
        k = k.view(bsz, seq_len, last_blk.n_heads, last_blk.d_head).transpose(1, 2)

        safe_valid = hist_valid_mask.clone()
        safe_valid[:, 0] = safe_valid[:, 0] | (~valid_rows)
        bias = last_blk._build_attn_bias(
            bsz=bsz,
            seq_len=seq_len,
            hist_lags=hist_lags,
            safe_valid=safe_valid,
            dtype=q.dtype,
            device=q.device,
            use_alibi=self.use_alibi,
        )
        scores = (q @ k.transpose(-2, -1)) / (last_blk.d_head ** 0.5) + bias
        probs = torch.softmax(scores, dim=-1)[valid_rows]  # [B_valid, H, M, L]

        lags_v = hist_lags[valid_rows][:, None, None, :]  # [B_valid, 1, 1, L]
        val_v = hist_valid_mask[valid_rows][:, None, None, :]

        rows_out: List[Dict[str, float]] = []
        slopes = last_blk.alibi_slopes.view(-1).cpu().tolist()
        for h_idx in range(last_blk.n_heads):
            p_h = probs[:, h_idx : h_idx + 1, :, :]
            mass_last1 = float((p_h * ((lags_v == 0) & val_v)).sum(dim=-1).mean().item())
            mass_last3 = float((p_h * ((lags_v <= 2) & val_v)).sum(dim=-1).mean().item())
            mass_last10 = float((p_h * ((lags_v <= 9) & val_v)).sum(dim=-1).mean().item())
            mass_long = float((p_h * ((lags_v >= 10) & val_v)).sum(dim=-1).mean().item())
            rows_out.append(
                {
                    "head": float(h_idx),
                    "alibi_slope": float(slopes[h_idx]) if self.use_alibi else 0.0,
                    "attn_mass_lag0_last1": mass_last1,
                    "attn_mass_lag0_2_last3": mass_last3,
                    "attn_mass_lag0_9_last10": mass_last10,
                    "attn_mass_lag10_plus_longterm": mass_long,
                }
            )
        return rows_out
