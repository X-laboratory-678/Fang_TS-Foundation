"""Stage-2 Inner-Guarded Anchored Trajectory-Preference Adaptation (IG-ATPA)."""
from pathlib import Path
from typing import Dict, List, Tuple, Union
import numpy as np
import torch
import torch.nn as nn

from .features import N_BASIS
from .losses import Q_MEDIAN_IDX, quantile_trajectory_loss


def save_trainable_state(model: nn.Module, path: Union[str, Path]) -> None:
    state = {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}
    torch.save(state, path)


def load_trainable_state(model: nn.Module, state_or_path: Union[str, Path, Dict[str, torch.Tensor]]) -> None:
    if isinstance(state_or_path, (str, Path)):
        state = torch.load(state_or_path, map_location='cpu', weights_only=True)
    else:
        state = state_or_path
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in state:
                param.copy_(state[name].to(param.device, dtype=param.dtype))


@torch.no_grad()
def predict_quantiles(
    model: nn.Module,
    feats: Dict[str, np.ndarray],
    prompt_ids_table: torch.Tensor,
    prompt_mask_table: torch.Tensor,
    prompt_idx: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    return_gates: bool = False,
):
    model.eval()
    n = len(prompt_idx)
    horizon = model.horizon
    q_all = np.empty((n, horizon, 5), dtype=np.float32)
    g_all = np.empty((n, horizon, N_BASIS), dtype=np.float32) if return_gates else None
    use_amp = device.type == 'cuda'

    for off in range(0, n, batch_size):
        sl = slice(off, min(off + batch_size, n))
        pi = prompt_idx[sl]
        pids = prompt_ids_table[pi].to(device)
        pmask = prompt_mask_table[pi].to(device)
        fine = torch.from_numpy(feats['fine'][sl]).to(device)
        coarse = torch.from_numpy(feats['coarse'][sl]).to(device)
        recent = torch.from_numpy(feats['recent'][sl]).to(device)
        stats = torch.from_numpy(feats['stats'][sl]).to(device)
        qf = torch.from_numpy(feats['q_feat'][sl]).to(device)
        bs = torch.from_numpy(feats['basis'][sl]).to(device)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            q_out = model(pids, pmask, fine, coarse, recent, stats, qf, bs)
        q_all[sl] = q_out.float().cpu().numpy()
        if return_gates and model.last_w_gate is not None:
            g_all[sl] = model.last_w_gate.float().cpu().numpy()

    y_q = feats['win_mean'][:, :, None] + feats['scale'][:, :, None] * q_all
    nonneg = feats['nonneg_hint']
    if nonneg.any():
        y_q[nonneg] = np.maximum(0.0, y_q[nonneg])
    if return_gates:
        return y_q, g_all
    return y_q


def adapt_domain_ig_atpa(
    model: nn.Module,
    shared_state: Dict[str, torch.Tensor],
    anchor_ref: Dict[str, torch.Tensor],
    head_params: List[nn.Parameter],
    lora_params: List[nn.Parameter],
    pref_data: Dict[str, np.ndarray],
    pref_feats: Dict[str, np.ndarray],
    pref_ynorm: np.ndarray,
    prompt_ids_table: torch.Tensor,
    prompt_mask_table: torch.Tensor,
    prompt_idx: np.ndarray,
    selected_indices: np.ndarray,
    max_epochs: int,
    lr_head: float,
    lr_lora: float,
    anchor_weight: float,
    pref_weight: float,
    seed: int,
    device: torch.device,
) -> Tuple[int, float, float]:
    """Target-domain specialization with an internal 80/20 interleaved holdout guard.

    Selects optimal epoch e* in {0, ..., max_epochs} strictly inside the target support budget K
    before refitting on all K examples for e* epochs (reverting to shared_state if e* == 0).
    """
    ordered = sorted(
        selected_indices.tolist(),
        key=lambda i: (str(pref_data['sid'][i]), int(pref_data['o'][i])),
    )
    in_val = np.array([ordered[k] for k in range(len(ordered)) if k % 5 == 4], dtype=np.int64)
    in_trn = np.array([ordered[k] for k in range(len(ordered)) if k % 5 != 4], dtype=np.int64)
    val_feats = {k: v[in_val] for k, v in pref_feats.items()}
    val_y = pref_data['y'][in_val].astype(np.float64)
    use_amp = device.type == 'cuda'

    def _fit(train_idx: np.ndarray, n_epochs: int, monitor_val: bool) -> Tuple[int, float, float]:
        load_trainable_state(model, shared_state)
        groups = [{'params': head_params, 'lr': lr_head, 'weight_decay': 1e-2}]
        if lora_params:
            groups.append({'params': lora_params, 'lr': lr_lora, 'weight_decay': 1e-2})
        opt = torch.optim.AdamW(groups)
        bs = min(16, len(train_idx))
        rng = np.random.default_rng(seed)

        best_ep, best_mae = 0, float('inf')
        if monitor_val:
            vq0 = predict_quantiles(model, val_feats, prompt_ids_table, prompt_mask_table, prompt_idx[in_val], device)
            best_mae = float(np.mean(np.abs(vq0[:, :, Q_MEDIAN_IDX] - val_y)))
        init_mae = best_mae

        for ep in range(1, n_epochs + 1):
            model.train()
            perm = rng.permutation(train_idx)
            for off in range(0, len(perm), bs):
                bi = perm[off : off + bs]
                pi = prompt_idx[bi]
                pids = prompt_ids_table[pi].to(device)
                pmask = prompt_mask_table[pi].to(device)
                fine = torch.from_numpy(pref_feats['fine'][bi]).to(device)
                coarse = torch.from_numpy(pref_feats['coarse'][bi]).to(device)
                recent = torch.from_numpy(pref_feats['recent'][bi]).to(device)
                stats = torch.from_numpy(pref_feats['stats'][bi]).to(device)
                qf = torch.from_numpy(pref_feats['q_feat'][bi]).to(device)
                basis = torch.from_numpy(pref_feats['basis'][bi]).to(device)
                z_last = torch.from_numpy(pref_feats['z_last'][bi]).to(device)
                y_norm = torch.from_numpy(pref_ynorm[bi]).to(device)
                negs = (
                    [
                        torch.from_numpy(pref_feats['neg_pers'][bi]).to(device),
                        torch.from_numpy(pref_feats['neg_ema'][bi]).to(device),
                        torch.from_numpy(pref_feats['neg_seas24'][bi]).to(device),
                    ]
                    if pref_weight > 0.0
                    else None
                )

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                    q_out = model(pids, pmask, fine, coarse, recent, stats, qf, basis)
                loss = quantile_trajectory_loss(
                    q_out.float(), y_norm, z_last, delta_weight=0.25, pref_negatives=negs, pref_weight=pref_weight
                )
                l2_anchor = sum(
                    ((p - anchor_ref[name]) ** 2).mean()
                    for name, p in model.named_parameters()
                    if p.requires_grad and name in anchor_ref
                )
                (loss + anchor_weight * l2_anchor).backward()
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                opt.step()

            if monitor_val:
                vq = predict_quantiles(model, val_feats, prompt_ids_table, prompt_mask_table, prompt_idx[in_val], device)
                mae = float(np.mean(np.abs(vq[:, :, Q_MEDIAN_IDX] - val_y)))
                if mae < best_mae - 1e-6:
                    best_mae = mae
                    best_ep = ep

        del opt
        return best_ep, init_mae, best_mae

    best_ep, init_mae, best_mae = _fit(in_trn, max_epochs, monitor_val=True)
    if best_ep > 0:
        _fit(np.array(ordered, dtype=np.int64), best_ep, monitor_val=False)
    else:
        load_trainable_state(model, shared_state)
    return best_ep, init_mae, best_mae
