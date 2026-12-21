"""TS-Foundation numerical architectures: Ordered 12-Basis Gated Language Model and Matched Compact Encoder."""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_v2 import _mlp_proj, _assemble_monotone_quantiles
from features_v25 import N_BASIS_V25


class SpectralBasisGatedLLMv25(nn.Module):
    """8B language-backbone multimodal forecaster with 12-basis dynamic gating and nondecreasing quantiles."""

    def __init__(self, backbone: nn.Module, horizon: int, n_quantiles: int = 5, active_basis_k: int = N_BASIS_V25):
        super().__init__()
        self.backbone = backbone
        self.horizon = horizon
        self.d_model = backbone.config.hidden_size
        self.n_quantiles = n_quantiles
        self.n_basis = N_BASIS_V25
        self.active_basis_k = active_basis_k

        self.coarse_proj = _mlp_proj(104, 512, self.d_model)
        self.fine_proj = _mlp_proj(44, 512, self.d_model)
        self.recent_proj = _mlp_proj(22, 512, self.d_model)
        self.stats_proj = _mlp_proj(34, 512, self.d_model)
        self.query_proj = _mlp_proj(30, 512, self.d_model)
        self.step_emb = nn.Parameter(torch.randn(1, horizon, self.d_model) * 0.02)
        self.soft_norm = nn.LayerNorm(self.d_model)
        self.out_norm = nn.LayerNorm(self.d_model)

        self.head = nn.Sequential(
            nn.Linear(self.d_model, 512),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(512, n_quantiles + self.n_basis),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head[-1].bias.data[n_quantiles + 0] = 0.8   # last
        self.head[-1].bias.data[n_quantiles + 7] = 0.5   # local_ar8
        self.head[-1].bias.data[n_quantiles + 10] = 0.8  # lvl_med24

        self.last_w_gate: Optional[torch.Tensor] = None
        self.last_r50: Optional[torch.Tensor] = None

    def forward(self, prompt_ids, prompt_mask, fine, coarse, recent, stats, q_feat, basis, z_floor=None):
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

        h_q = out.last_hidden_state[:, -self.horizon:, :].float()
        raw = self.head(self.out_norm(h_q))
        raw_q = raw[:, :, :self.n_quantiles]
        gate_logits = raw[:, :, self.n_quantiles:]
        if self.active_basis_k < self.n_basis:
            gate_logits = gate_logits.clone()
            gate_logits[:, :, self.active_basis_k:] = -1e9
        w_gate = F.softmax(gate_logits, dim=-1)

        self.last_w_gate = w_gate.detach()
        self.last_r50 = raw_q[:, :, 0]
        anchor = (w_gate * basis.float()).sum(dim=-1, keepdim=True)
        return _assemble_monotone_quantiles(anchor, raw_q, z_floor=z_floor)


class MatchedTransformerForecasterv25(nn.Module):
    """Matched 3.3M compact encoder ablation sharing identical 12-basis features, conditional lower bound, and ordered quantile head."""

    def __init__(self, horizon: int, d_model: int = 256, n_quantiles: int = 5, active_basis_k: int = N_BASIS_V25):
        super().__init__()
        self.horizon = horizon
        self.n_quantiles = n_quantiles
        self.n_basis = N_BASIS_V25
        self.active_basis_k = active_basis_k

        self.coarse_proj = nn.Sequential(nn.Linear(104, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.fine_proj = nn.Sequential(nn.Linear(44, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.recent_proj = nn.Sequential(nn.Linear(22, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.stats_proj = nn.Sequential(nn.Linear(34, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.query_proj = nn.Sequential(nn.Linear(30, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.step_emb = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 4,
            dropout=0.1, activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=4, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Linear(256, n_quantiles + self.n_basis),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.head[-1].bias.data[n_quantiles + 0] = 0.8
        self.head[-1].bias.data[n_quantiles + 7] = 0.5
        self.head[-1].bias.data[n_quantiles + 10] = 0.8

        self.last_w_gate: Optional[torch.Tensor] = None
        self.last_r50: Optional[torch.Tensor] = None

    def forward(self, prompt_ids, prompt_mask, fine, coarse, recent, stats, q_feat, basis, z_floor=None):
        del prompt_ids, prompt_mask
        seq = torch.cat([
            self.stats_proj(stats).unsqueeze(1),
            self.coarse_proj(coarse),
            self.fine_proj(fine),
            self.recent_proj(recent),
            self.query_proj(q_feat) + self.step_emb,
        ], dim=1)
        h = self.encoder(seq)[:, -self.horizon:, :]
        raw = self.head(h)
        raw_q = raw[:, :, :self.n_quantiles]
        gate_logits = raw[:, :, self.n_quantiles:]
        if self.active_basis_k < self.n_basis:
            gate_logits = gate_logits.clone()
            gate_logits[:, :, self.active_basis_k:] = -1e9
        w_gate = F.softmax(gate_logits, dim=-1)

        self.last_w_gate = w_gate.detach()
        self.last_r50 = raw_q[:, :, 0]
        anchor = (w_gate * basis.float()).sum(dim=-1, keepdim=True)
        return _assemble_monotone_quantiles(anchor, raw_q, z_floor=z_floor)
