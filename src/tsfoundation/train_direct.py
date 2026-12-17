"""Stage-1 (SBG-LLM + CPSC) and Stage-2 (IG-ATPA) training and evaluation entry point."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict
import numpy as np
import torch

from .adaptation import adapt_domain_ig_atpa, load_trainable_state, predict_quantiles, save_trainable_state
from .features import BASIS_NAMES, DOMAINS, apply_cpsc_shifts, extract_causal_features, format_prompt
from .losses import Q_MEDIAN_IDX, quantile_trajectory_loss
from .sbg_llm import MatchedTransformerForecaster, SpectralBasisGatedLLM

# Fixed validation-only per-domain scale constants (pooled Chronos-2 validation MAE;
# zero test-set information) used to balance physical units across heterogeneous domains
# when selecting the best Stage-1 checkpoint on the validation split.
VAL_PROXY_REF = {
    3: {'electricity': 20.586, 'environment': 18.271, 'finance': 0.115, 'industrial': 0.838, 'mobility': 47.290, 'retail': 3.738},
    24: {'electricity': 27.695, 'environment': 45.198, 'finance': 0.273, 'industrial': 1.097, 'mobility': 62.563, 'retail': 2.959},
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_llama_4bit(base_model_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    local_only = Path(base_model_path).is_dir()
    tok = AutoTokenizer.from_pretrained(base_model_path, local_files_only=local_only)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    backbone = AutoModelForCausalLM.from_pretrained(
        base_model_path, quantization_config=qcfg, device_map={'': 0}, local_files_only=local_only
    )
    # Non-reentrant checkpointing avoids hook conflicts under 4-bit LoRA.
    backbone = prepare_model_for_kbit_training(
        backbone,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
    )
    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias='none',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    )
    backbone = get_peft_model(backbone, lcfg)
    backbone.config.use_cache = False
    return backbone, tok


def precompute_prompts(sids, doms, horizon: int, metadata: Dict, tok, blank: bool = False):
    uniq_keys = sorted(set(zip(sids.tolist(), doms.tolist())))
    texts = [format_prompt(s, d, horizon, metadata, blank=blank) for s, d in uniq_keys]
    enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=True)
    key_to_i = {k: i for i, k in enumerate(uniq_keys)}
    idx = np.array([key_to_i[(s, d)] for s, d in zip(sids.tolist(), doms.tolist())], dtype=np.int64)
    return enc['input_ids'], enc['attention_mask'], idx


def score_split(y_true: np.ndarray, y_q: np.ndarray, sids: np.ndarray, doms: np.ndarray) -> Dict[str, Dict[str, float]]:
    med = y_q[:, :, Q_MEDIAN_IDX]
    q10, q90 = y_q[:, :, 0], y_q[:, :, 4]
    out = {}
    for dom in DOMAINS:
        m = doms == dom
        if not m.any():
            continue
        uniq_s = sorted(set(sids[m].tolist()))
        ae = np.abs(med[m] - y_true[m]).mean(axis=1)
        out[dom] = {
            'eq_mae': float(np.mean([ae[sids[m] == s].mean() for s in uniq_s])),
            'cov80': float(np.mean((y_true[m] >= q10[m]) & (y_true[m] <= q90[m]))),
            'flat_rate': float(np.mean(np.ptp(med[m], axis=1) < 1e-8)),
        }
    return out


def load_main_test(joined_dir: Path, horizon: int) -> Dict[str, np.ndarray]:
    xs, ys, ds, sids = [], [], [], []
    for dom in DOMAINS:
        with np.load(joined_dir / f'{dom}_h{horizon}.npz', allow_pickle=True) as z:
            n = len(z['truth'])
            xs.append(z['history'].astype(np.float64))
            ys.append(z['truth'].astype(np.float64))
            ds.append(np.full(n, dom))
            sids.append(z['series'].astype(str))
    return {
        'x': np.concatenate(xs),
        'y': np.concatenate(ys),
        'd': np.concatenate(ds),
        'sid': np.concatenate(sids),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Train and evaluate TS-Foundation-Direct (SBG-LLM + CPSC + IG-ATPA).')
    ap.add_argument('--data_dir', type=Path, required=True, help='Directory containing sft_h{H}.npz, validation_h{H}.npz, preference_train_h{H}.npz, series.json')
    ap.add_argument('--test_dir', type=Path, default=None, help='Directory containing joined/{domain}_h{H}.npz for held-out test evaluation')
    ap.add_argument('--output_dir', type=Path, required=True)
    ap.add_argument('--base_model', type=str, default=None, help='Local path to Meta-Llama-3-8B-Instruct (required when --arch llama)')
    ap.add_argument('--horizon', type=int, required=True, choices=[3, 24])
    ap.add_argument('--arch', default='llama', choices=['llama', 'no_llm'])
    ap.add_argument('--prompt', default='domain', choices=['domain', 'blank'])
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--cpsc', action='store_true', help='Enable causal intra-window phase-shift consistency (s in {0,1,2})')
    ap.add_argument('--skip_stage2', action='store_true')
    args = ap.parse_args()

    seed_all(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    meta_path = args.data_dir / 'series.json'
    metadata = json.loads(meta_path.read_text()) if meta_path.is_file() else {}

    with np.load(args.data_dir / f'sft_h{args.horizon}.npz', allow_pickle=True) as f:
        sft = {k: f[k] for k in f.files}
    with np.load(args.data_dir / f'validation_h{args.horizon}.npz', allow_pickle=True) as f:
        val = {k: f[k] for k in f.files}

    if args.cpsc:
        sft = apply_cpsc_shifts(sft['x'], sft['y'], sft['d'], sft['sid'], sft['w'])

    sft_f = extract_causal_features(sft['x'], args.horizon)
    val_f = extract_causal_features(val['x'], args.horizon)
    sft_ynorm = ((sft['y'].astype(np.float64) - sft_f['win_mean']) / sft_f['scale']).astype(np.float32)

    if args.arch == 'llama':
        if not args.base_model:
            raise ValueError('--base_model is required when --arch llama')
        backbone, tok = load_llama_4bit(args.base_model)
        model = SpectralBasisGatedLLM(backbone, args.horizon)
        for mod in (model.coarse_proj, model.fine_proj, model.recent_proj, model.stats_proj,
                    model.query_proj, model.soft_norm, model.out_norm, model.head):
            mod.to(device=device, dtype=torch.float32)
        model.step_emb.data = model.step_emb.data.to(device=device, dtype=torch.float32)
        sft_pids, sft_pmask, sft_pidx = precompute_prompts(sft['sid'].astype(str), sft['d'].astype(str), args.horizon, metadata, tok, blank=(args.prompt == 'blank'))
        val_pids, val_pmask, val_pidx = precompute_prompts(val['sid'].astype(str), val['d'].astype(str), args.horizon, metadata, tok, blank=(args.prompt == 'blank'))
    else:
        tok = None
        model = MatchedTransformerForecaster(args.horizon).to(device)
        sft_pids = torch.zeros((1, 1), dtype=torch.long)
        sft_pmask = torch.ones((1, 1), dtype=torch.long)
        sft_pidx = np.zeros(len(sft['w']), dtype=np.int64)
        val_pids, val_pmask = sft_pids, sft_pmask
        val_pidx = np.zeros(len(val['w']), dtype=np.int64)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and 'backbone.' in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and 'backbone.' not in n]
    groups = [{'params': head_params, 'lr': 1e-3, 'weight_decay': 1e-2}]
    if lora_params:
        groups.append({'params': lora_params, 'lr': 1.5e-4, 'weight_decay': 1e-2})
    opt = torch.optim.AdamW(groups)

    dom_indices = {d: np.flatnonzero(sft['d'].astype(str) == d) for d in DOMAINS}
    cap = 4500 if args.cpsc else 2400
    dom_counts = {d: min(len(dom_indices[d]), cap) for d in DOMAINS}
    steps_per_ep = math.ceil(sum(dom_counts.values()) / args.batch_size)
    total_steps = steps_per_ep * args.epochs
    warm_steps = max(1, int(0.08 * total_steps))

    best_proxy = float('inf')
    best_ckpt = args.output_dir / 'stage1_best.pt'
    step = 0
    rng = np.random.default_rng(args.seed)
    use_amp = device.type == 'cuda'

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_idx = np.concatenate([rng.choice(dom_indices[d], size=dom_counts[d], replace=False) for d in DOMAINS])
        rng.shuffle(ep_idx)
        for off in range(0, len(ep_idx), args.batch_size):
            bi = ep_idx[off : off + args.batch_size]
            step += 1
            if step <= warm_steps:
                fac = step / warm_steps
            else:
                fac = 0.5 * (1.0 + math.cos(math.pi * (step - warm_steps) / max(1, total_steps - warm_steps)))
            for pg, base_lr in zip(opt.param_groups, (1e-3, 1.5e-4)):
                pg['lr'] = base_lr * max(0.05, fac)

            pi = sft_pidx[bi]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                q_out = model(
                    sft_pids[pi].to(device), sft_pmask[pi].to(device),
                    torch.from_numpy(sft_f['fine'][bi]).to(device),
                    torch.from_numpy(sft_f['coarse'][bi]).to(device),
                    torch.from_numpy(sft_f['recent'][bi]).to(device),
                    torch.from_numpy(sft_f['stats'][bi]).to(device),
                    torch.from_numpy(sft_f['q_feat'][bi]).to(device),
                    torch.from_numpy(sft_f['basis'][bi]).to(device),
                )
            loss = quantile_trajectory_loss(
                q_out.float(),
                torch.from_numpy(sft_ynorm[bi]).to(device),
                torch.from_numpy(sft_f['z_last'][bi]).to(device),
                delta_weight=0.25,
            ) + 5e-4 * model.last_q_res.float().pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            opt.step()

        vq = predict_quantiles(model, val_f, val_pids, val_pmask, val_pidx, device)
        vsc = score_split(val['y'].astype(np.float64), vq, val['sid'].astype(str), val['d'].astype(str))
        proxy = float(np.mean([vsc[d]['eq_mae'] / VAL_PROXY_REF[args.horizon][d] for d in DOMAINS if d in vsc]))
        print(f'epoch {ep:02d}/{args.epochs} val_ratio={proxy:.4f}', flush=True)
        if proxy < best_proxy:
            best_proxy = proxy
            save_trainable_state(model, best_ckpt)

    load_trainable_state(model, best_ckpt)
    shared_state = torch.load(best_ckpt, map_location='cpu', weights_only=True)

    if args.test_dir is not None:
        tst = load_main_test(args.test_dir, args.horizon)
        tst_f = extract_causal_features(tst['x'], args.horizon)
        if tok is not None:
            tst_pids, tst_pmask, tst_pidx = precompute_prompts(tst['sid'], tst['d'], args.horizon, metadata, tok, blank=(args.prompt == 'blank'))
        else:
            tst_pids, tst_pmask, tst_pidx = val_pids, val_pmask, np.zeros(len(tst['x']), dtype=np.int64)
        tq, tg = predict_quantiles(model, tst_f, tst_pids, tst_pmask, tst_pidx, device, return_gates=True)
        np.savez_compressed(args.output_dir / 'test_stage1.npz', y_q=tq, d=tst['d'], sid=tst['sid'])
        gates = {d: {bn: float(tg[tst['d'] == d, :, bi].mean()) for bi, bn in enumerate(BASIS_NAMES)} for d in DOMAINS}
        (args.output_dir / 'test_stage1_gates.json').write_text(json.dumps(gates, indent=2))

    if not args.skip_stage2 and args.test_dir is not None:
        with np.load(args.data_dir / f'preference_train_h{args.horizon}.npz', allow_pickle=True) as f:
            pref = {k: f[k] for k in f.files}
        pref_f = extract_causal_features(pref['x'], args.horizon)
        pref_ynorm = ((pref['y'].astype(np.float64) - pref_f['win_mean']) / pref_f['scale']).astype(np.float32)
        if tok is not None:
            pref_pids, pref_pmask, pref_pidx = precompute_prompts(pref['sid'].astype(str), pref['d'].astype(str), args.horizon, metadata, tok, blank=(args.prompt == 'blank'))
        else:
            pref_pids, pref_pmask, pref_pidx = val_pids, val_pmask, np.zeros(len(pref['w']), dtype=np.int64)
        anchor_ref = {k: v.to(device) for k, v in shared_state.items()}

        for cap_k, n_ep, lr_h, lr_l, anc_w in ((50, 10, 8e-5, 2.5e-5, 0.20), (512, 10, 1e-4, 3e-5, 0.12)):
            for mode, pref_w in (('sft', 0.0), ('pref', 0.15)):
                tst_comb = np.zeros((len(tst['y']), args.horizon, 5), dtype=np.float32)
                for dom in DOMAINS:
                    dm_all = np.flatnonzero(pref['d'].astype(str) == dom)
                    order = sorted(dm_all.tolist(), key=lambda i: hashlib.sha256(f'{args.seed}/{pref["w"][i]}'.encode()).hexdigest())
                    sel = np.array(order[: min(cap_k, len(order))], dtype=np.int64)
                    adapt_domain_ig_atpa(
                        model, shared_state, anchor_ref, head_params, lora_params,
                        pref, pref_f, pref_ynorm, pref_pids, pref_pmask, pref_pidx,
                        sel, n_ep, lr_h, lr_l, anc_w, pref_w, args.seed + cap_k, device,
                    )
                    tm = tst['d'] == dom
                    tst_comb[tm] = predict_quantiles(model, {k: v[tm] for k, v in tst_f.items()}, tst_pids, tst_pmask, tst_pidx[tm], device)
                np.savez_compressed(args.output_dir / f'test_stage2_k{cap_k}_{mode}.npz', y_q=tst_comb, d=tst['d'], sid=tst['sid'])


if __name__ == '__main__':
    main()
