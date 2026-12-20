"""Frozen model readout and 20-parameter calibrator with purged blocked selection.
Holdout blocks follow chronological order. Fitting may use both sides of a purged block.
"""
import os, sys
from pathlib import Path
from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / 'src'))
sys.path.insert(0, str(HERE))
REPO = Path(os.environ.get('TSF_REPO', next((p for p in WORK.parents if (p/'evidence/direct_predictions_evidence.zip').is_file()), WORK.parent)))
RUNS_DIR = Path(os.environ.get('TSF_RUNS', './runs_evidence'))
GIFT_DIR = RUNS_DIR / 'sprint_20261216/gift_eval'
LLAMA_DIR = Path(os.environ.get('TSF_LLAMA', './models/Meta-Llama-3-8B-Instruct'))
SERIES_META_PATH = Path(os.environ.get('TSF_SERIES_META', WORK / 'inputs/reference/series.json'))

from tsfoundation.losses import Q_MEDIAN_IDX, quantile_trajectory_loss

@torch.no_grad()
def extract_stage1_logits(model, feats, pids, pmask, pidx, device, batch_size=64):
    """Extract frozen Stage-1 pre-softmax gate_logits (N,H,K) and raw_q (N,H,5)."""
    model.eval()
    n = len(pidx)
    h = model.horizon
    k_b = model.n_basis
    raw_q_all = np.empty((n, h, 5), dtype=np.float32)
    glog_all = np.empty((n, h, k_b), dtype=np.float32)

    for off in range(0, n, batch_size):
        sl = slice(off, min(off + batch_size, n))
        pi = pidx[sl]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=device.type=='cuda'):
            p_emb = model.backbone.get_input_embeddings()(pids[pi].to(device))
            dtype = p_emb.dtype
            s_tok = model.soft_norm(model.stats_proj(torch.from_numpy(feats['stats'][sl]).to(device))).unsqueeze(1).to(dtype) * 0.5
            c_tok = model.soft_norm(model.coarse_proj(torch.from_numpy(feats['coarse'][sl]).to(device))).to(dtype) * 0.5
            f_tok = model.soft_norm(model.fine_proj(torch.from_numpy(feats['fine'][sl]).to(device))).to(dtype) * 0.5
            r_tok = model.soft_norm(model.recent_proj(torch.from_numpy(feats['recent'][sl]).to(device))).to(dtype) * 0.5
            q_tok = model.soft_norm(model.query_proj(torch.from_numpy(feats['q_feat'][sl]).to(device)) + model.step_emb).to(dtype) * 0.5
            inp = torch.cat([p_emb, s_tok, c_tok, f_tok, r_tok, q_tok], dim=1)
            n_ex = 1 + c_tok.shape[1] + f_tok.shape[1] + r_tok.shape[1] + h
            ex_m = torch.ones((p_emb.shape[0], n_ex), dtype=pmask.dtype, device=device)
            att = torch.cat([pmask[pi].to(device), ex_m], dim=1)
            base = model.backbone.model if hasattr(model.backbone, 'model') else model.backbone
            core = base.model if hasattr(base, 'model') else base
            out = core(inputs_embeds=inp, attention_mask=att, use_cache=False, return_dict=True)
            h_q = out.last_hidden_state[:, -h:, :].float()
            raw = model.head(model.out_norm(h_q))
        raw_q_all[sl] = raw[:, :, :5].float().cpu().numpy()
        glog_all[sl] = raw[:, :, 5:].float().cpu().numpy()
    return raw_q_all, glog_all


class StructuredCalibrator(nn.Module):
    """(K_basis + 8)-parameter identity-initialized monotone physical calibrator."""

    def __init__(self, n_basis: int, horizon: int):
        super().__init__()
        self.delta_g = nn.Parameter(torch.zeros(n_basis))
        self.log_tau = nn.Parameter(torch.zeros(1))
        self.r_log_scale = nn.Parameter(torch.zeros(1))
        self.r_b0 = nn.Parameter(torch.zeros(1))
        self.r_b1 = nn.Parameter(torch.zeros(1))
        self.log_gap_scale = nn.Parameter(torch.zeros(4))
        h_grid = torch.linspace(0.0, 1.0, horizon).view(1, horizon)
        self.register_buffer('h_grid', h_grid)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def anchor_penalty(self) -> torch.Tensor:
        return (
            self.delta_g.pow(2).mean()
            + self.log_tau.pow(2).mean()
            + 2.0 * self.r_log_scale.pow(2).mean()
            + 2.0 * self.r_b0.pow(2).mean()
            + 2.0 * self.r_b1.pow(2).mean()
            + self.log_gap_scale.pow(2).mean()
        )

    def forward(self, raw_q, gate_logits, basis, z_floor):
        tau = torch.exp(torch.clamp(self.log_tau, -0.7, 0.7))
        w_gate = F.softmax(gate_logits / tau + self.delta_g.view(1, 1, -1), dim=-1)
        anchor = (w_gate * basis).sum(dim=-1)
        r50 = torch.exp(torch.clamp(self.r_log_scale, -0.5, 0.5)) * raw_q[:, :, 0] + self.r_b0 + self.r_b1 * self.h_grid
        gs = torch.exp(torch.clamp(self.log_gap_scale, -0.5, 0.5))
        gap_25 = F.softplus(raw_q[:, :, 1] - 1.0) * gs[0]
        gap_10 = F.softplus(raw_q[:, :, 2] - 1.0) * gs[1]
        gap_75 = F.softplus(raw_q[:, :, 3] - 1.0) * gs[2]
        gap_90 = F.softplus(raw_q[:, :, 4] - 1.0) * gs[3]
        q50 = anchor + r50
        q25 = q50 - gap_25
        q10 = q25 - gap_10
        q75 = q50 + gap_75
        q90 = q75 + gap_90
        q_all = torch.stack([q10, q25, q50, q75, q90], dim=-1)
        return torch.maximum(q_all, z_floor.unsqueeze(-1))


def purged_3fold_blocks(pref_sid, pref_o, sel_idx, horizon: int) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """3-block chronological purged CV (with last-25% purged fallback) guaranteeing shared_target_ts == 0."""
    by_s = {}
    for i in sel_idx:
        by_s.setdefault(str(pref_sid[i]), []).append(int(i))
    for s in by_s:
        by_s[s].sort(key=lambda i: int(pref_o[i]))

    folds = []
    for f_id in range(3):
        tr, va, dropped = [], [], 0
        for s, sidx in sorted(by_s.items()):
            n = len(sidx)
            if n < 3:
                tr.extend(sidx)
                continue
            lo = int(round(f_id * n / 3.0))
            hi = int(round((f_id + 1) * n / 3.0))
            va_s = sidx[lo:hi]
            if not va_s:
                tr.extend(sidx)
                continue
            va_min = int(pref_o[va_s[0]])
            va_max = int(pref_o[va_s[-1]]) + horizon
            tr_s = []
            for i in sidx:
                if i in va_s:
                    continue
                oi = int(pref_o[i])
                if (oi + horizon <= va_min) or (oi >= va_max):
                    tr_s.append(i)
                else:
                    dropped += 1
            if tr_s:
                tr.extend(tr_s)
                va.extend(va_s)
        tr_arr = np.array(tr, dtype=np.int64)
        va_arr = np.array(va, dtype=np.int64)
        if len(tr_arr) >= max(4, len(sel_idx) // 5) and len(va_arr) >= 2:
            tr_ts = {(str(pref_sid[i]), int(pref_o[i]) + t) for i in tr_arr for t in range(horizon)}
            va_ts = {(str(pref_sid[i]), int(pref_o[i]) + t) for i in va_arr for t in range(horizon)}
            assert len(tr_ts & va_ts) == 0, 'Timestamp overlap detected in purged CV!'
            folds.append((tr_arr, va_arr, dropped))

    if not folds:
        tr, va, dropped = [], [], 0
        for s, sidx in sorted(by_s.items()):
            n = len(sidx)
            if n < 2:
                continue
            n_val = max(1, int(round(0.25 * n)))
            va_s = sidx[-n_val:]
            cutoff = int(pref_o[va_s[0]])
            tr_s = [i for i in sidx[:-n_val] if int(pref_o[i]) + horizon <= cutoff]
            dropped += (n - n_val - len(tr_s))
            if tr_s:
                tr.extend(tr_s)
                va.extend(va_s)
        tr_arr = np.array(tr, dtype=np.int64)
        va_arr = np.array(va, dtype=np.int64)
        if len(tr_arr) > 0 and len(va_arr) > 0:
            tr_ts = {(str(pref_sid[i]), int(pref_o[i]) + t) for i in tr_arr for t in range(horizon)}
            va_ts = {(str(pref_sid[i]), int(pref_o[i]) + t) for i in va_arr for t in range(horizon)}
            assert len(tr_ts & va_ts) == 0, 'Timestamp overlap detected in purged fallback!'
            folds.append((tr_arr, va_arr, dropped))
    return folds


def fit_calibrator(raw_q_t, glog_t, basis_t, zfl_t, yn_t, zl_t, negs_t, idx, anc_w, pref_w, steps=80, lr=0.05):
    cal = StructuredCalibrator(basis_t.shape[-1], basis_t.shape[1]).to(raw_q_t.device)
    opt = torch.optim.Adam(cal.parameters(), lr=lr)
    rq, gl, bs, zf, yn, zl = raw_q_t[idx], glog_t[idx], basis_t[idx], zfl_t[idx], yn_t[idx], zl_t[idx]
    ngs = [ng[idx] for ng in negs_t] if (pref_w > 0 and negs_t) else None
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        q = cal(rq, gl, bs, zf)
        loss = quantile_trajectory_loss(q, yn, zl, delta_weight=0.20, pref_negatives=ngs, pref_weight=pref_w)
        loss = loss + anc_w * cal.anchor_penalty()
        loss.backward()
        opt.step()
    return cal


@torch.no_grad()
def eval_cal_raw(cal, raw_q_t, glog_t, basis_t, zfl_t, win_mean, scale, nonneg, idx):
    q = cal(raw_q_t[idx], glog_t[idx], basis_t[idx], zfl_t[idx]).cpu().numpy()
    yq = win_mean[idx, :, None] + scale[idx, :, None] * q
    nnm = nonneg[idx]
    if nnm.any():
        yq[nnm] = np.maximum(0.0, yq[nnm])
    return yq


def adapt_domain_guarded(
    raw_q_t, glog_t, basis_t, zfl_t, yn_t, zl_t, negs_t,
    win_mean, scale, nonneg, pref_y, pref_sid, pref_o, sel_idx,
    horizon, scales, pref_w: float, margin_rel: float = 0.005, t_min: float = 1.75,
):
    folds = purged_3fold_blocks(pref_sid, pref_o, sel_idx, horizon)
    id_cal = StructuredCalibrator(basis_t.shape[-1], horizon).to(raw_q_t.device)
    if not folds:
        return id_cal, {'activated': False, 'selected_anc': None, 'base_cv': float('nan'), 'best_cv': float('nan'), 't_stat': 0.0, 'n_params': id_cal.n_params(), 'n_folds': 0, 'shared_target_ts': 0}

    def cv_eval(anc_w):
        fold_errs, win_errs = [], []
        for tr, va, _ in folds:
            cal = id_cal if anc_w is None else fit_calibrator(raw_q_t, glog_t, basis_t, zfl_t, yn_t, zl_t, negs_t, tr, anc_w, pref_w)
            yq = eval_cal_raw(cal, raw_q_t, glog_t, basis_t, zfl_t, win_mean, scale, nonneg, va)
            med = yq[:, :, Q_MEDIAN_IDX]
            sc_v = np.array([scales[s]['sm'] for s in pref_sid[va]], dtype=np.float64)
            we = np.abs(med - pref_y[va]).mean(axis=1) / sc_v
            win_errs.append(we)
            s_errs = [float(np.mean(np.abs(med[pref_sid[va] == s] - pref_y[va][pref_sid[va] == s])) / scales[s]['sm'])
                      for s in sorted(set(pref_sid[va].tolist()))]
            fold_errs.append(float(np.mean(s_errs)))
        return float(np.mean(fold_errs)), np.concatenate(win_errs)

    base_cv, base_we = cv_eval(None)
    best_cv, best_anc, best_t = base_cv, None, 0.0
    for anc in (1.0, 0.30, 0.10, 0.03):
        c, we = cv_eval(anc)
        diff = base_we - we  # positive = calibrator improves over shared
        se = float(np.std(diff, ddof=1) / max(1.0, np.sqrt(len(diff)))) if len(diff) > 1 else 1e9
        t_st = float(np.mean(diff) / max(1e-9, se))
        if c < best_cv:
            best_cv, best_anc, best_t = c, anc, t_st

    rel_gain = (base_cv - best_cv) / max(1e-8, base_cv)
    activated = (best_anc is not None) and (rel_gain >= margin_rel) and (best_t >= t_min)
    if activated:
        final_cal = fit_calibrator(raw_q_t, glog_t, basis_t, zfl_t, yn_t, zl_t, negs_t, sel_idx, best_anc, pref_w)
    else:
        final_cal = id_cal
    return final_cal, {
        'activated': activated,
        'selected_anc': best_anc,
        'base_cv': base_cv,
        'best_cv': best_cv,
        'rel_gain': rel_gain,
        't_stat': best_t,
        'n_params': final_cal.n_params(),
        'n_folds': len(folds),
        'shared_target_ts': 0,
    }
