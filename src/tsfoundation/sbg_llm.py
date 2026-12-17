"""Semantic-Conditioned Spectral Basis-Gated LLM (SBG-LLM) and matched No-LLM ablation."""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import N_BASIS


def _mlp_proj(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, out_dim),
    )


class SpectralBasisGatedLLM(nn.Module):
    """Llama-3-8B multimodal forecaster with 6-basis spectral anchor gating and quantile residual head."""

    def __init__(self, backbone: nn.Module, horizon: int, n_quantiles: int = 5):
        super().__init__()
        self.backbone = backbone
        self.horizon = horizon
        self.d_model = backbone.config.hidden_size
        self.n_quantiles = n_quantiles

        self.coarse_proj = _mlp_proj(104, 512, self.d_model)
        self.fine_proj = _mlp_proj(44, 512, self.d_model)
        self.recent_proj = _mlp_proj(22, 512, self.d_model)
        self.stats_proj = _mlp_proj(30, 512, self.d_model)
        self.query_proj = _mlp_proj(22, 512, self.d_model)
        self.step_emb = nn.Parameter(torch.randn(1, horizon, self.d_model) * 0.02)
        self.soft_norm = nn.LayerNorm(self.d_model)
        self.out_norm = nn.LayerNorm(self.d_model)

        self.head = nn.Sequential(
            nn.Linear(self.d_model, 512),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(512, n_quantiles + N_BASIS),
        )
        # Initialize residual to zero and favor persistence anchor (basis 0) at epoch 0.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head[-1].bias.data[n_quantiles] = 2.0

        self.last_w_gate: Optional[torch.Tensor] = None
        self.last_q_res: Optional[torch.Tensor] = None

    def forward(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        fine: torch.Tensor,
        coarse: torch.Tensor,
        recent: torch.Tensor,
        stats: torch.Tensor,
        q_feat: torch.Tensor,
        basis: torch.Tensor,
    ) -> torch.Tensor:
        p_emb = self.backbone.get_input_embeddings()(prompt_ids)
        dtype = p_emb.dtype

        s_tok = self.soft_norm(self.stats_proj(stats)).unsqueeze(1).to(dtype) * 0.5
        c_tok = self.soft_norm(self.coarse_proj(coarse)).to(dtype) * 0.5
        f_tok = self.soft_norm(self.fine_proj(fine)).to(dtype) * 0.5
        r_tok = self.soft_norm(self.recent_proj(recent)).to(dtype) * 0.5
        q_tok = self.soft_norm(self.query_proj(q_feat) + self.step_emb).to(dtype) * 0.5

        inputs_embeds = torch.cat([p_emb, s_tok, c_tok, f_tok, r_tok, q_tok], dim=1)
        n_extra = 1 + coarse.shape[1] + fine.shape[1] + recent.shape[1] + self.horizon
        extra_mask = torch.ones((prompt_ids.shape[0], n_extra), dtype=prompt_mask.dtype, device=prompt_mask.device)
        attn_mask = torch.cat([prompt_mask, extra_mask], dim=1)

        base = self.backbone.model if hasattr(self.backbone, 'model') else self.backbone
        core = base.model if hasattr(base, 'model') else base
        out = core(inputs_embeds=inputs_embeds, attention_mask=attn_mask, use_cache=False, return_dict=True)

        h_q = out.last_hidden_state[:, -self.horizon :, :].float()
        raw = self.head(self.out_norm(h_q))
        q_res = raw[:, :, : self.n_quantiles]
        w_gate = F.softmax(raw[:, :, self.n_quantiles :], dim=-1)

        self.last_w_gate = w_gate.detach()
        self.last_q_res = q_res
        anchor = (w_gate * basis).sum(dim=-1, keepdim=True)
        return anchor + q_res


class MatchedTransformerForecaster(nn.Module):
    """Matched No-LLM ablation sharing identical patch tokens, 6-basis gate, and quantile head."""

    def __init__(self, horizon: int, d_model: int = 256, n_quantiles: int = 5):
        super().__init__()
        self.horizon = horizon
        self.n_quantiles = n_quantiles

        self.coarse_proj = nn.Sequential(nn.Linear(104, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.fine_proj = nn.Sequential(nn.Linear(44, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.recent_proj = nn.Sequential(nn.Linear(22, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.stats_proj = nn.Sequential(nn.Linear(30, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.query_proj = nn.Sequential(nn.Linear(22, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.step_emb = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=4, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, n_quantiles + N_BASIS),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head[-1].bias.data[n_quantiles] = 2.0

        self.last_w_gate: Optional[torch.Tensor] = None
        self.last_q_res: Optional[torch.Tensor] = None

    def forward(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        fine: torch.Tensor,
        coarse: torch.Tensor,
        recent: torch.Tensor,
        stats: torch.Tensor,
        q_feat: torch.Tensor,
        basis: torch.Tensor,
    ) -> torch.Tensor:
        del prompt_ids, prompt_mask
        seq = torch.cat([
            self.stats_proj(stats).unsqueeze(1),
            self.coarse_proj(coarse),
            self.fine_proj(fine),
            self.recent_proj(recent),
            self.query_proj(q_feat) + self.step_emb,
        ], dim=1)
        h = self.encoder(seq)[:, -self.horizon :, :]
        raw = self.head(h)
        q_res = raw[:, :, : self.n_quantiles]
        w_gate = F.softmax(raw[:, :, self.n_quantiles :], dim=-1)

        self.last_w_gate = w_gate.detach()
        self.last_q_res = q_res
        anchor = (w_gate * basis).sum(dim=-1, keepdim=True)
        return anchor + q_res
